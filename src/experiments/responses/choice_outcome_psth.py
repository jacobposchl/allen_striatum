"""Choice × outcome cue responses using the original population normalization."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm, LinearSegmentedColormap, PowerNorm, to_rgba
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.responses.population_psth import read_units

TAG_COLORS = {"D1": "#2563EB", "D2": "#D97706", "Unlabeled": "#D4D9E1"}
REGION_COLORS = {"CP": "#9467BD", "ACB": "#8C564B"}


def run(cfg):
    dt = float(cfg.bin_size_s)
    start, stop = map(float, cfg.reference_window_s)
    display_start, display_stop = map(float, cfg.display_window_s)
    bin_start, bin_stop = min(start, display_start), max(stop, display_stop)
    edges = bin_start + np.arange(round((bin_stop - bin_start) / dt) + 1) * dt
    lo = np.flatnonzero(np.isclose(edges, cfg.display_window_s[0])).item()
    hi = np.flatnonzero(np.isclose(edges, cfg.display_window_s[1])).item()
    centers = (edges[:-1] + edges[1:]) / 2
    baseline_bins = (centers >= cfg.baseline_s[0]) & (centers < cfg.baseline_s[1])
    reference_bins = (centers >= start) & (centers < stop)
    if not baseline_bins.any() or hi <= lo or not np.isclose(edges[-1], bin_stop):
        raise ValueError("Invalid time windows or bin size.")

    with Recording(cfg.recording) as recording:
        trials, info = audit_trials(recording)
        cue = trials.goCue_start_time
        eligible = (trials.usable.eq(True) & np.isfinite(cue)
                    & (cue + start >= trials.start_time) & (cue + stop <= trials.stop_time)
                    & (cue + start >= 0) & (cue + stop <= info["opto_start_s"]))
        trials = trials.loc[eligible].sort_values("goCue_start_time").reset_index(drop=True)
        if ((trials.goCue_start_time + display_start < 0).any()
                or (trials.goCue_start_time + display_stop > info["opto_start_s"]).any()):
            raise ValueError("Extended display would leave the pre-optotagging recording.")
        trials["display_before_trial_start"] = trials.goCue_start_time + display_start < trials.start_time
        trials["display_after_trial_end"] = trials.goCue_start_time + display_stop > trials.stop_time
        _, all_units = read_units(recording, cfg)
        masks = {f"{side}_{outcome}": (trials.animal_response.eq(code)
                 & trials.rewarded.eq(reward)).to_numpy()
                 for outcome, reward in [("reward", 1), ("omission", 0)]
                 for side, code in [("left", 0), ("right", 1)]}
        membership = np.stack(list(masks.values())).sum(axis=0)
        if not np.array_equal(membership, trials.animal_response.isin([0, 1]).astype(int)):
            raise ValueError("Choice/outcome groups do not partition responding trials.")
        if not all(mask.any() for mask in masks.values()) or not trials.id.is_unique:
            raise ValueError("Empty condition or duplicate trial IDs.")
        selected = all_units.region.isin(["CP", "ACB"]).to_numpy()
        units = all_units.loc[selected].copy().reset_index(drop=True)
        units["source_plot_row"] = units.plot_row
        units["plot_row"] = np.arange(len(units))
        if units.region.value_counts().to_dict() != {"CP": 202, "ACB": 116}:
            raise ValueError("Unit selection differs from the reference figure.")
        if len(trials) != 526 or sum(m.sum() for k, m in masks.items() if k.endswith('_reward')) != 248:
            raise ValueError("Trial selection differs from the reference figure.")
        if not units.label.isin(TAG_COLORS).all():
            raise ValueError("Unexpected cell-type label.")
        print(f"Binning {len(all_units)} units and {len(trials)} original trials", flush=True)
        absolute_edges = (trials.goCue_start_time.to_numpy()[:, None]
                          + float(info["clock"]["origin_s"]) + edges)
        lick_counts = {}
        for side in ["left", "right"]:
            licks = recording.events(f"{side}_lick")
            if not np.isfinite(licks).all() or np.any(np.diff(licks) < 0):
                raise ValueError(f"Invalid {side} lick timestamps.")
            lick_counts[side] = np.diff(np.searchsorted(licks, absolute_edges[:, lo:hi + 1], side="left"), axis=1)
        lick_counts = np.stack([lick_counts["left"], lick_counts["left"] + lick_counts["right"],
                                lick_counts["right"]], axis=1)
        lick_rates = {name: lick_counts[mask].mean(axis=0) / dt for name, mask in masks.items()}
        pooled = np.empty((len(all_units), len(edges) - 1))
        rates = {name: np.empty((len(all_units), hi - lo)) for name in masks}
        for row, source_row in enumerate(all_units.source_unit_row):
            spikes = recording.spikes(int(source_row))
            if not np.isfinite(spikes).all() or np.any(np.diff(spikes) < 0):
                raise ValueError("Invalid spike timestamps.")
            counts = np.diff(np.searchsorted(spikes, absolute_edges, side="left"), axis=1)
            pooled[row] = counts.mean(axis=0) / dt
            for name, mask in masks.items():
                rates[name][row] = counts[mask, lo:hi].mean(axis=0) / dt
            if (row + 1) % 100 == 0:
                print(f"  {row + 1}/{len(all_units)} units", flush=True)

    baseline = pooled[:, baseline_bins].mean(axis=1)
    mean = pooled[:, reference_bins].mean(axis=1)
    normalized = np.divide(pooled - baseline[:, None], mean[:, None],
                           out=np.full_like(pooled, np.nan), where=mean[:, None] > 0)
    # The original scale was computed over all 366 units, before CP/ACB filtering.
    limit = max(float(np.nanquantile(abs(normalized[:, reference_bins]), cfg.color_quantile)), 1e-8)
    relative = {name: np.divide(rate - baseline[:, None], mean[:, None],
                out=np.full_like(rate, np.nan), where=mean[:, None] > 0)[selected]
                for name, rate in rates.items()}
    units["baseline_rate_hz"] = baseline[selected]
    units["normalization_rate_hz"] = mean[selected]
    trials["condition"] = "excluded_no_response"
    for name, mask in masks.items():
        trials.loc[mask, "condition"] = name
    out = resolve(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    units.to_csv(out / "units.csv", index=False)
    trials.to_csv(out / "trial_groups.csv", index=False)
    np.savez_compressed(out / "responses.npz", bin_edges_s=edges[lo:hi + 1],
        global_unit_id=units.global_unit_id.to_numpy(str), color_limit=limit,
        baseline_rate_hz=baseline[selected], normalization_rate_hz=mean[selected],
        reference_window_s=np.array(cfg.reference_window_s), baseline_s=np.array(cfg.baseline_s),
        recording_path=str(recording.path),
        lick_row_labels=np.array(["left", "both", "right"]),
        licking_method="Rows: left, both (left + right), right. Includes choice licks; same trials and exact bins as neural responses; mean count per trial divided by bin duration; no smoothing. Shared green square-root color scale across all lick rows and panels; colorbar labels in licks/s.",
        **{f"{name}_lick_rate_hz": values for name, values in lick_rates.items()},
        **{f"{name}_relative_change": values for name, values in relative.items()},
        **{f"{name}_firing_rate_hz": values[selected] for name, values in rates.items()},
        **{f"{name}_trial_id": trials.loc[mask, "id"].to_numpy() for name, mask in masks.items()})
    trial_counts = {name: int(mask.sum()) for name, mask in masks.items()}
    path = out / "choice_outcome_within_neuron.png"
    draw(units, edges[lo:hi + 1], relative, trial_counts, limit, info, path, lick_rates)
    print(f"Trials: {trial_counts}; excluded no response: {(membership == 0).sum()}")
    print(f"Display extends before trial start: {trials.display_before_trial_start.sum()}; "
          f"after trial end: {trials.display_after_trial_end.sum()}. Original trial cohort retained.")
    print(f"Shared color limits: ±{limit:.6f}\nSaved: {path}", flush=True)


def plot_cached_zscores(cfg):
    """Standardize each neuron's concatenated condition means, equally weighting panels."""
    out = resolve(cfg.output)
    units = pd.read_csv(out / "units.csv")
    names = [f"{side}_{outcome}" for outcome in ["reward", "omission"]
             for side in ["left", "right"]]
    with np.load(out / "responses.npz", allow_pickle=False) as cached:
        if not np.array_equal(cached["global_unit_id"], units.global_unit_id.to_numpy(str)):
            raise ValueError("Cached response rows do not match unit identities.")
        edges = cached["bin_edges_s"]
        rates = np.stack([cached[f"{name}_firing_rate_hz"] for name in names], axis=1)
        trial_counts = {name: len(cached[f"{name}_trial_id"]) for name in names}
        lick_rates = {name: cached[f"{name}_lick_rate_hz"] for name in names}
        if cached["lick_row_labels"].tolist() != ["left", "both", "right"]:
            raise ValueError("Unexpected licking row order.")
    if rates.shape != (len(units), 4, len(edges) - 1) or not np.isfinite(rates).all():
        raise ValueError("Invalid cached condition-averaged firing rates.")
    mean = rates.mean(axis=(1, 2), keepdims=True)
    std = rates.std(axis=(1, 2), ddof=0, keepdims=True)
    valid = std[:, 0, 0] > 0
    zscores = np.divide(rates - mean, std, out=np.full_like(rates, np.nan), where=std > 0)
    if not valid.any():
        raise ValueError("No neurons with nonzero variance.")
    if not (np.allclose(zscores[valid].mean(axis=(1, 2)), 0, atol=1e-12)
            and np.allclose(zscores[valid].std(axis=(1, 2)), 1, atol=1e-12)):
        raise ValueError("Row standardization failed.")
    limit = float(np.nanquantile(abs(zscores), cfg.color_quantile))
    values = {name: zscores[:, index] for index, name in enumerate(names)}
    animal, session, _ = str(cfg.recording).split("/")
    info = {"animal": animal, "session": session}
    method = ("Row mean and population SD (ddof=0) across condition-averaged firing rates "
              "in all four panels and all displayed time bins, equally weighted. "
              "Zero-variance rows are undefined and gray. Signed log color mapping is "
              "sign(z)*ln(1+abs(z)); colorbar labels retain z units. Both scales clip at "
              f"the {100 * float(cfg.color_quantile):g}th percentile of absolute z-score.")
    np.savez_compressed(out / "row_zscores.npz", global_unit_id=units.global_unit_id.to_numpy(str),
                        bin_edges_s=edges, row_mean_rate_hz=mean[:, 0, 0],
                        row_std_rate_hz=std[:, 0, 0], color_limit_z=limit, method=method,
                        **{f"{name}_zscore": value for name, value in values.items()})
    for signed_log in [False, True]:
        suffix = "row_zscore_signed_log" if signed_log else "row_zscore"
        label = "Row z-score · signed log color scale" if signed_log else "Row z-score"
        path = out / f"choice_outcome_{suffix}.png"
        draw(units, edges, values, trial_counts, limit, info, path, lick_rates,
             color_label=label, signed_log=signed_log)
        print(f"Saved: {path}", flush=True)
    print(f"Validated {valid.sum()} standardized rows; {(~valid).sum()} constant rows shown gray. "
          f"Shared clipping: ±{limit:.4f} z; each row uses {rates.shape[1] * rates.shape[2]} values.")


def draw(units, edges, relative, trial_counts, limit, info, path, lick_rates,
         color_label="Δ firing / unit mean", signed_log=False):
    ink = "#334155"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    n = len(units)
    fig = plt.figure(figsize=(15, 13.8), facecolor="white")
    grid = fig.add_gridspec(2, 1, left=.025, right=.98, bottom=.15, top=.92, hspace=.22)
    strips = np.array([to_rgba(TAG_COLORS[label]) for label in units.label])[:, None, :]
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(TAG_COLORS["Unlabeled"])
    if signed_log:
        norm = FuncNorm((lambda z: np.sign(z) * np.log1p(abs(z)),
                         lambda y: np.sign(y) * np.expm1(abs(y))), vmin=-limit, vmax=limit)
    else:
        norm = matplotlib.colors.Normalize(vmin=-limit, vmax=limit)
    if any(values.shape != (3, len(edges) - 1) or not np.isfinite(values).all()
           or (values < 0).any() for values in lick_rates.values()):
        raise ValueError("Invalid licking-rate heatmap values.")
    lick_limit = max(max(values.max() for values in lick_rates.values()), 1e-8)
    # Square-root color scaling makes low rates readable without clipping peaks.
    lick_norm = PowerNorm(gamma=.5, vmin=0, vmax=lick_limit)
    lick_cmap = LinearSegmentedColormap.from_list("lick_green",
        ["#f7fcf5", "#80cb7d", "#24a148", "#08752e", "#00441b"])
    for row, outcome in enumerate(["reward", "omission"]):
        row_grid = grid[row, 0].subgridspec(2, 5, height_ratios=[1, .12],
            width_ratios=[.95, .11, 4.8, .12, 4.8], wspace=.07, hspace=.025)
        region_ax = fig.add_subplot(row_grid[0, 0])
        region_ax.set(xlim=(0, 1), ylim=(n, 0))
        region_ax.axis("off")
        boundaries = []
        for region, group in units.groupby("region", sort=False):
            first, last = int(group.plot_row.min()), int(group.plot_row.max()) + 1
            center = (first + last) / 2
            region_ax.plot([.96, .96], [first, last], color=REGION_COLORS[region], lw=4,
                           solid_capstyle="butt")
            region_ax.plot([.76, .90], [center, center], color="#9AA7B8", lw=.7)
            region_ax.text(.70, center, f"{region} · {len(group)}", ha="right", va="center")
            if last < n:
                boundaries.append(last)
        tag_ax = fig.add_subplot(row_grid[0, 1])
        tag_ax.imshow(strips, aspect="auto", interpolation="nearest", extent=(0, 1, n, 0))
        tag_ax.axis("off")
        tag_ax.set_title("Tag", fontsize=9, pad=10)
        for side, column in [("left", 2), ("right", 4)]:
            name = f"{side}_{outcome}"
            ax = fig.add_subplot(row_grid[0, column])
            im = ax.imshow(relative[name], aspect="auto", interpolation="nearest",
                           extent=(edges[0], edges[-1], n, 0), cmap=cmap, norm=norm)
            ax.axvline(0, color="#8D9BAE", lw=.8, ls="--")
            for boundary in boundaries:
                ax.axhline(boundary, color="white", lw=.8)
            ax.set(xlim=(edges[0], edges[-1]), ylim=(n, 0), yticks=[])
            ax.tick_params(axis="x", bottom=False, labelbottom=False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            label = "rewarded" if outcome == "reward" else "omission"
            ax.set_title(f"{side.capitalize()} · {label} · {trial_counts[name]} trials", fontsize=12, pad=11)
            lick_ax = fig.add_subplot(row_grid[1, column], sharex=ax)
            lick_im = lick_ax.imshow(lick_rates[name], aspect="auto", interpolation="nearest",
                extent=(edges[0], edges[-1], 3, 0), cmap=lick_cmap, norm=lick_norm)
            lick_ax.axvline(0, color="#8D9BAE", lw=.8, ls="--")
            lick_ax.set(yticks=[.5, 1.5, 2.5], yticklabels=["Left", "Both", "Right"],
                        xticks=np.arange(edges[0], edges[-1] + .5, 1))
            lick_ax.tick_params(axis="y", length=0, labelsize=9, pad=8)
            for boundary in [1, 2]:
                lick_ax.axhline(boundary, color="white", lw=.7)
            if row == 1:
                lick_ax.set_xlabel("Time from go cue (s)")
            for spine in lick_ax.spines.values():
                spine.set_visible(False)
    bin_ms = 1000 * float(np.diff(edges).mean())
    fig.suptitle(f"{info['animal']} · {str(info['session'])[:10]} · {n} units · {bin_ms:g} ms bins", y=.974, fontsize=15)
    if color_label != "Δ firing / unit mean":
        fig.text(.55, .949, color_label, ha="center", fontsize=11)
    color_ax = fig.add_axes([.20, .075, .42, .018])
    bar = fig.colorbar(im, cax=color_ax, orientation="horizontal", ticks=np.arange(-3, 4))
    bar.set_label(color_label, labelpad=5)
    bar.outline.set_edgecolor("#D7DEE6")
    lick_color_ax = fig.add_axes([.72, .075, .22, .018])
    lick_ticks = [value for value in [0, 1, 2, 5, 10, 20, 40] if value <= lick_limit]
    lick_bar = fig.colorbar(lick_im, cax=lick_color_ax, orientation="horizontal", ticks=lick_ticks)
    lick_bar.set_label("Licks/s · square-root color scale", labelpad=5)
    lick_bar.outline.set_edgecolor("#D7DEE6")
    fig.legend(handles=[Patch(color=color, label=label) for label, color in TAG_COLORS.items()],
               loc="lower center", bbox_to_anchor=(.55, .012), frameon=False, ncol=3)
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)
