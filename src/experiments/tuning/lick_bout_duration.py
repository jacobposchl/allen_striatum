"""One globally detected choice-associated licking bout per heatmap trial."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording

CONDITIONS = ["left_reward", "right_reward", "left_omission", "right_omission"]


def run(cfg):
    gap, width = float(cfg.bout_gap_s), float(cfg.histogram_bin_s)
    if gap <= 0 or width <= 0:
        raise ValueError("Bout gap and histogram bin width must be positive.")
    trials = pd.read_csv(resolve(cfg.source_trials))
    trials = trials.loc[trials.condition.isin(CONDITIONS)].copy()
    if not trials.id.is_unique or not np.isfinite(trials.choice_time).all():
        raise ValueError("Expected unique responding trials with recorded choice licks.")
    records = []
    with Recording(cfg.recording) as recording:
        origin = float(recording.info["clock"]["origin_s"])
        bounds = recording.intervals("behavior") - origin
        sides = {side: recording.events(side + "_lick") - origin for side in ["left", "right"]}
        contacts = np.sort(np.concatenate(list(sides.values())))
        if not len(contacts) or not np.isfinite(contacts).all():
            raise ValueError("No valid lick timestamps.")
        starts = np.flatnonzero(np.r_[True, np.diff(contacts) > gap])
        ends = np.r_[starts[1:] - 1, len(contacts) - 1]
        all_trials = recording.trials.set_index("id")
        all_cues = np.sort(all_trials.goCue_start_time.dropna().to_numpy() - origin)
        for trial in trials.itertuples():
            source = all_trials.loc[trial.id]
            if not np.isclose(source.goCue_start_time - origin, trial.goCue_start_time, rtol=0, atol=1e-6):
                raise ValueError("Source trial clock does not match heatmap trial table.")
            expected = ("left" if source.animal_response == 0 else "right") + (
                "_reward" if source.rewarded_historyL == 1 or source.rewarded_historyR == 1 else "_omission")
            if expected != trial.condition:
                raise ValueError("Source outcome does not match heatmap condition.")
            # CSV round trips can move an event by a small fraction of a microsecond.
            pos = np.searchsorted(contacts, trial.choice_time)
            candidates = np.array([max(0, pos - 1), min(pos, len(contacts) - 1)])
            index = candidates[np.argmin(abs(contacts[candidates] - trial.choice_time))]
            if abs(contacts[index] - trial.choice_time) > 1e-6:
                raise ValueError(f"Trial {trial.id} has no matching choice lick.")
            bout = int(np.searchsorted(starts, index, side="right") - 1)
            first, last = int(starts[bout]), int(ends[bout])
            onset, offset = contacts[first], contacts[last]
            next_index = np.searchsorted(all_cues, trial.goCue_start_time + 1e-6, side="right")
            next_cue = all_cues[next_index] if next_index < len(all_cues) else np.inf
            complete = any(onset - gap >= low and offset + gap <= high for low, high in bounds)
            status = "included" if complete and offset < next_cue else (
                "incomplete_behavior_coverage" if not complete else "crosses_next_cue")
            row = dict(trial_id=trial.id, condition=trial.condition, status=status, bout_id=bout,
                       cue_time_s=trial.goCue_start_time, choice_time_s=trial.choice_time,
                       bout_onset_s=onset, bout_offset_s=offset, duration_s=offset - onset,
                       onset_from_cue_s=onset - trial.goCue_start_time,
                       offset_from_cue_s=offset - trial.goCue_start_time,
                       lick_count=last - first + 1, starts_before_cue=onset < trial.goCue_start_time)
            for side, times in sides.items():
                row[side + "_lick_count"] = int(((times >= onset) & (times <= offset)).sum())
            if row["left_lick_count"] + row["right_lick_count"] != row["lick_count"]:
                raise ValueError("Side-specific lick counts do not sum to the bout total.")
            if not (first <= index <= last and np.all(np.diff(contacts[first:last + 1]) <= gap)):
                raise ValueError("Invalid choice-bout membership.")
            records.append(row)
        info = recording.info
    audit = pd.DataFrame(records)
    included = audit.loc[audit.status.eq("included")]
    if included.bout_id.duplicated().any():
        raise ValueError("A bout was assigned to more than one trial.")
    summaries = []
    for condition in CONDITIONS:
        group = audit.loc[audit.condition.eq(condition)]
        good = group.loc[group.status.eq("included")]
        if good.empty:
            raise ValueError(f"No complete choice bouts for {condition}.")
        q = good.duration_s.quantile([.25, .5, .75])
        summaries.append(dict(condition=condition, source_trials=len(group), included_trials=len(good),
            excluded_trials=len(group) - len(good), single_lick_trials=int(good.lick_count.eq(1).sum()),
            median_duration_s=q.loc[.5], q25_duration_s=q.loc[.25], q75_duration_s=q.loc[.75],
            mean_duration_s=good.duration_s.mean(), max_duration_s=good.duration_s.max()))
    summary = pd.DataFrame(summaries)
    out = resolve(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    audit.to_csv(out / "trial_bout_durations.csv", index=False)
    summary.to_csv(out / "duration_summary.csv", index=False)
    OmegaConf.save(cfg, out / "config.yaml")
    draw(included, summary, info, gap, width, out / "lick_bout_duration_distributions.png")
    print(summary.to_string(index=False))
    print("Selection:", audit.status.value_counts().to_dict())
    print(f"Saved: {out / 'lick_bout_duration_distributions.png'}")


def draw(bouts, summary, info, gap, width, path):
    ink = "#334155"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    maximum = max(width, np.ceil((bouts.duration_s.max() + 1e-9) / width) * width)
    edges = np.arange(round(maximum / width) + 1) * width
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.975, bottom=.18, top=.85, hspace=.30, wspace=.15)
    for ax, condition in zip(axes.flat, CONDITIONS):
        values = bouts.loc[bouts.condition.eq(condition), "duration_s"].to_numpy()
        row = summary.set_index("condition").loc[condition]
        ax.hist(values, bins=edges, weights=np.full(len(values), 100 / len(values)),
                color="#279451", edgecolor="white", linewidth=.7)
        ax.axvline(row.median_duration_s, color="#174D2C", ls="--", lw=1.8)
        side, outcome = condition.split("_")
        label = "rewarded" if outcome == "reward" else "omission"
        ax.set_title(f"{side.capitalize()} · {label} · {len(values)} trials", fontsize=13, pad=10)
        ax.text(.97, .96, f"Median {row.median_duration_s:.2f} s\n"
                f"IQR {row.q25_duration_s:.2f}–{row.q75_duration_s:.2f} s\n"
                f"Single-lick bouts: {int(row.single_lick_trials)}", transform=ax.transAxes,
                ha="right", va="top", fontsize=10,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=4))
        ax.set_xlim(0, maximum)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E8F0", lw=.7)
        for name in ["top", "right"]:
            ax.spines[name].set_visible(False)
        for name in ["bottom", "left"]:
            ax.spines[name].set_color("#CBD5E1")
    for ax in axes[:, 0]:
        ax.set_ylabel("Trials (%)")
    for ax in axes[1]:
        ax.set_xlabel("Licking bout duration (s)")
    fig.suptitle(f"{info['animal']} · {str(info['session'])[:10]} · Choice-bout duration", y=.96, fontsize=17)
    fig.text(.5, .91, "Same trial groups as the cue heatmaps · one bout per trial · left + right licks combined",
             ha="center", fontsize=11)
    fig.text(.5, .09, f"Bout containing the choice lick; gaps >{gap:g} s separate bouts. Duration = last − first lick.\n"
             f"Isolated lick = 0 s; no clipping at trial end or +4 s. Shared {width:g} s histogram bins; dashed line = median.",
             ha="center", va="center", fontsize=10, linespacing=1.6)
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)
