"""Common cue-window selection and one frozen encoder across recordings."""
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from umap import UMAP

from src.common.checkpoints import checkpoint_identity, load_model
from src.data.recording import Recording
from src.data.task import audit_trials, selected_units
from src.experiments.tuning.nuclr_cue_trial_umap import cue_window_counts, encode_trials


def extract_session(cfg, session, model, training):
    output = Path(cfg.output) / session.name
    output.mkdir(parents=True, exist_ok=True)
    with Recording(session.recording) as recording:
        audited, _ = audit_trials(recording)
        _, units = selected_units(recording, cfg.regions, cfg.sorting)
        origin = float(recording.info['clock']['origin_s'])
        cues = audited.goCue_start_time.to_numpy() + origin
        supported = np.zeros(len(audited), dtype=bool)
        for low, high in recording.intervals('pre_opto', float(cfg.opto_buffer_s)):
            supported |= (cues - cfg.before_s >= low) & (cues + cfg.after_s <= high)
        keep = (audited.usable & audited.animal_response.isin([0, 1])
                & audited.rewarded.isin([0, 1]) & supported)
        trials = audited.loc[keep].sort_values('goCue_start_time').reset_index(drop=True)
        if not len(trials) or not len(units):
            raise ValueError(f'No eligible data for {session.name}')
        counts, pre_bins = cue_window_counts(recording, units, trials, cfg.before_s,
                                             cfg.after_s, training['sampling']['bin_size'])
        source_identity = recording.identity
        animal = str(recording.info['animal'])
        session_offset = recording.info.get('session_offset_s')
        if session_offset is None or not np.isfinite(session_offset):
            raise ValueError('Session offset is required for session-time coloring')
    phase_counts = np.stack([counts[..., :pre_bins].sum(-1), counts[..., pre_bins:].sum(-1)], axis=-1)
    counts_hash = hashlib.sha256(counts.tobytes()).hexdigest()
    provenance = OmegaConf.create(dict(recording=session.recording, source_identity=source_identity,
        checkpoint_identity=OmegaConf.to_container(cfg.checkpoint_identity),
        input_counts_sha256=counts_hash, before_s=float(cfg.before_s), after_s=float(cfg.after_s),
        regions=list(cfg.regions), sorting=list(cfg.sorting), opto_buffer_s=float(cfg.opto_buffer_s)))
    embeddings = None
    candidates = [output]
    if session.get('existing_source'):
        candidates.append(Path(session.existing_source))
    for candidate in candidates:
        cache_path, config_path = candidate / 'cache/cue_embeddings.npz', candidate / 'cache/config.yaml'
        if not cache_path.exists() or not config_path.exists():
            continue
        previous = OmegaConf.load(config_path)
        if any(previous.get(key) != provenance[key] for key in
               ('checkpoint_identity', 'source_identity', 'input_counts_sha256', 'before_s', 'after_s')):
            continue
        with np.load(cache_path) as cache:
            np.testing.assert_array_equal(cache['unit_id'], units.id)
            np.testing.assert_array_equal(cache['stored_trial_index'], trials.stored_trial_index)
            np.testing.assert_array_equal(cache['phase_counts'], phase_counts)
            embeddings = cache['embedding']
        print(f'{session.name}: reused verified cue embeddings from {candidate}.', flush=True)
        break
    if embeddings is None:
        print(f'{session.name}: encoding {len(trials)} trials × {len(units)} CP/ACB neurons.', flush=True)
        embeddings = encode_trials(model, counts, int(cfg.batch_size), cfg.device)
    cache_dir = output / 'cache'
    cache_dir.mkdir(exist_ok=True)
    np.savez_compressed(cache_dir / 'cue_embeddings.npz', embedding=embeddings, phase_counts=phase_counts,
                        unit_id=units.id.to_numpy(), stored_trial_index=trials.stored_trial_index.to_numpy())
    OmegaConf.save(provenance, cache_dir / 'config.yaml')
    units.to_csv(output / 'units.csv', index=False)
    trials.to_csv(output / 'trials.csv', index=False)
    total = phase_counts.sum(-1)
    window_rate = total / (cfg.before_s + cfg.after_s)
    retained = window_rate >= cfg.minimum_window_rate_hz
    ti, ui = np.where(retained)
    if not len(ti):
        raise ValueError(f'No windows meet the firing-rate threshold for {session.name}')
    selected_trials = trials.iloc[ti]
    choice = np.where(selected_trials.animal_response.eq(0), 'Left', 'Right')
    outcome = np.where(selected_trials.rewarded.eq(1), 'Reward', 'Omission')
    frame = pd.DataFrame(dict(session_key=session.name, session=session.label, animal=animal,
        unit_id=units.id.to_numpy()[ui], global_unit_id=units.global_unit_id.to_numpy()[ui],
        stored_trial_index=trials.stored_trial_index.to_numpy()[ti],
        cue_time_s=trials.goCue_start_time.to_numpy()[ti],
        session_minute=(trials.goCue_start_time.to_numpy()[ti] + float(session_offset)) / 60,
        choice=choice, outcome=outcome,
        condition=np.char.add(np.char.add(np.char.lower(choice), '_'), np.char.lower(outcome)),
        cell_type=units.label.to_numpy()[ui], region=units.ccf_acronym.to_numpy()[ui],
        total_spikes=total[ti, ui], window_rate_hz=total[ti, ui] / (cfg.before_s + cfg.after_s)))
    vectors = embeddings[ti, ui].astype(np.float32)
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(vectors).all() or (lengths == 0).any():
        raise ValueError('Invalid trial embeddings')
    vectors /= lengths
    assert frame.window_rate_hz.ge(cfg.minimum_window_rate_hz).all()
    assert not frame.duplicated(['global_unit_id', 'stored_trial_index']).any()
    support = dict(session_key=session.name, session=session.label, animal=animal,
        audited_trials=len(audited), valid_trials=len(trials), context_neurons=len(units),
        plotted_neurons=frame.unit_id.nunique(), plotted_trials=frame.stored_trial_index.nunique(),
        candidate_points=int(total.size), zero_spike_points=int((total == 0).sum()),
        minimum_window_rate_hz=float(cfg.minimum_window_rate_hz),
        below_rate_threshold_points=int((~retained).sum()),
        nonzero_below_threshold_points=int(((total > 0) & ~retained).sum()), plotted_points=len(frame))
    print(f'{session.name}: {len(frame):,} neuron–trial points at ≥{cfg.minimum_window_rate_hz:g} Hz; '
          f'{(~retained).sum():,} windows removed, including {((total > 0) & ~retained).sum():,} nonzero windows.', flush=True)
    return frame, vectors, support


def fit_coordinates(vectors, cfg, directory):
    """Cache costly fits against their exact ordered inputs and UMAP settings."""
    directory.mkdir(parents=True, exist_ok=True)
    cache_path = directory / 'umap_coordinates.npz'
    signature = hashlib.sha256(vectors.tobytes() +
        f'cosine,{cfg.neighbors},{cfg.min_dist},{cfg.seed}'.encode()).hexdigest()
    if cache_path.exists():
        with np.load(cache_path) as cache:
            if str(cache['signature']) == signature:
                return cache['coordinates']
    coordinates = UMAP(n_neighbors=int(cfg.neighbors), min_dist=float(cfg.min_dist),
                       metric='cosine', random_state=int(cfg.seed), n_jobs=1).fit_transform(vectors)
    if coordinates.shape != (len(vectors), 2) or not np.isfinite(coordinates).all():
        raise ValueError('Invalid UMAP coordinates')
    np.savez_compressed(cache_path, coordinates=coordinates, signature=signature)
    return coordinates


def plot_session(frame, cfg, output, rate_max, time_max):
    palettes = {
        'choice': {'Left': '#0072b2', 'Right': '#d55e00'},
        'outcome': {'Reward': '#009e73', 'Omission': '#7b3294'},
        'condition': {'left_reward': '#0072b2', 'left_omission': '#56b4e9',
                      'right_reward': '#d55e00', 'right_omission': '#e8b15d'},
        'cell_type': {'D1': '#7b3294', 'D2': '#008837', 'Unlabeled': '#bdbdbd'},
        'region': {'CP': '#c99419', 'ACB': '#334b62'},
    }
    columns = [('choice', 'Choice'), ('outcome', 'Reward versus omission'),
               ('condition', 'Choice × outcome'), ('cell_type', 'Recorded cell type'),
               ('region', 'Anatomical region'), ('window_rate_hz', 'Cue-window firing rate (Hz)'),
               ('session_minute', 'Time in session (min)')]
    norms = {'window_rate_hz': LogNorm(cfg.minimum_window_rate_hz, rate_max),
             'session_minute': Normalize(0, time_max)}
    part = frame.iloc[np.random.default_rng(cfg.seed).permutation(len(frame))]
    fig = plt.figure(figsize=tuple(cfg.session_figure_size))
    grid = fig.add_gridspec(2, 8, left=.035, right=.985, bottom=.12, top=.86, hspace=.38, wspace=.48)
    locations = [(0, 0), (0, 2), (0, 4), (0, 6), (1, 1), (1, 3), (1, 5)]
    limits = frame[['umap_1', 'umap_2']].agg(['min', 'max']).to_numpy()
    padding = np.diff(limits, axis=0)[0] * .05
    for (field, title), (row, col) in zip(columns, locations):
        cell = grid[row, col:col + 2].subgridspec(2, 1, height_ratios=[.14, 1], hspace=.16)
        header, ax = fig.add_subplot(cell[0]), fig.add_subplot(cell[1])
        header.set_title(title, fontsize=17, pad=13)
        if field in palettes:
            palette = palettes[field]
            if not part[field].isin(palette).all():
                raise ValueError(f'Unrecognized {field} labels')
            header.axis('off')
            header.legend(handles=[Line2D([], [], marker='o', linestyle='', color=color,
                label=name.replace('_', ' ').capitalize() if field == 'condition' else name)
                for name, color in palette.items()], loc='center', frameon=False,
                fontsize=12, ncol=2 if field == 'condition' else len(palette))
            ax.scatter(part.umap_1, part.umap_2, c=part[field].map(palette), s=cfg.point_size, alpha=.8, linewidths=0)
        else:
            bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norms[field], cmap='viridis'),
                               cax=header, orientation='horizontal')
            bar.ax.tick_params(labelsize=12, length=3)
            if field == 'window_rate_hz':
                ticks = [v for v in [.5, 1, 3, 10, 30, 100, 300] if norms[field].vmin <= v <= rate_max]
                bar.set_ticks(ticks, labels=[f'{v:g}' for v in ticks])
                bar.minorticks_off()
            else:
                bar.set_ticks(np.arange(0, time_max + 1, 15))
            ax.scatter(part.umap_1, part.umap_2, c=part[field], cmap='viridis', norm=norms[field],
                       s=cfg.point_size, linewidths=0)
        ax.set(xticks=[], yticks=[], xlim=(limits[0, 0] - padding[0], limits[1, 0] + padding[0]),
               ylim=(limits[0, 1] - padding[1], limits[1, 1] + padding[1]))
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'{frame.session.iloc[0]} · Animal {frame.animal.iloc[0]} · Regular NuCLR\n'
                 f'{len(frame):,} individual neuron–trial points · One shared UMAP · No averaging', fontsize=24, y=.97)
    fig.text(.04, .045,
        f'One point = one CP/ACB neuron on one valid choice–outcome trial; −{cfg.before_s:g} to +{cfg.after_s:g} s around cue. Window firing rate ≥{cfg.minimum_window_rate_hz:g} Hz required.\n'
        f'Firing rate = spikes in the {cfg.before_s + cfg.after_s:g}-s window / {cfg.before_s + cfg.after_s:g} s; logarithmic color scale. Time = cue time from session start.\n'
        'Identical coordinates and drawing order in all panels. Firing-rate and session-time color scales shared across session figures.',
        fontsize=13, linespacing=1.5)
    fig.savefig(output / 'trial_umap_seven_colors.png', dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)


def plot_joint(frame, cfg, output):
    animals, sessions = frame.animal.unique(), frame.session.unique()
    colors = ['#0072b2', '#d55e00', '#009e73', '#cc79a7']
    palettes = {'animal': dict(zip(animals, colors)), 'session': dict(zip(sessions, colors))}
    part = frame.iloc[np.random.default_rng(cfg.seed).permutation(len(frame))]
    fig, axes = plt.subplots(1, 2, figsize=tuple(cfg.joint_figure_size), sharex=True, sharey=True)
    for ax, field in zip(axes, ['animal', 'session']):
        ax.scatter(part.umap_1, part.umap_2, c=part[field].map(palettes[field]), s=cfg.point_size, alpha=.8, linewidths=0)
        ax.legend(handles=[Line2D([], [], marker='o', linestyle='', color=color, label=name)
                           for name, color in palettes[field].items()], frameon=False, fontsize=12)
        ax.set(title=f'Colored by {field}', xlabel='UMAP 1', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('UMAP 2')
    fig.suptitle(f'Regular NuCLR · {len(sessions)} sessions in one joint UMAP\n'
                 f'{len(frame):,} individual neuron–trial embeddings · No averaging', fontsize=21)
    fig.tight_layout(rect=(0, .15, 1, .90))
    fig.text(.05, .04,
        f'Same frozen encoder, cue window, and CP/ACB selection for every session; window firing rate ≥{cfg.minimum_window_rate_hz:g} Hz required.\n'
        'UMAP fitted jointly to original 128D embeddings. Both panels use identical coordinates and drawing order.\n'
        f'{len(sessions)} sessions from {len(animals)} animals; each point represents one neuron on one trial.', fontsize=11, linespacing=1.5)
    fig.savefig(output / 'joint_trial_umap_animal_session.png', dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)


def run(cfg):
    if not np.isfinite(cfg.minimum_window_rate_hz) or cfg.minimum_window_rate_hz <= 0:
        raise ValueError('minimum_window_rate_hz must be finite and positive')
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    model, training, checkpoint = load_model(cfg.checkpoint, cfg.device)
    if checkpoint['epoch'] != cfg.expected_epoch or not np.isclose(training['sampling']['duration'], cfg.before_s + cfg.after_s):
        raise ValueError('Wrong encoder epoch or cue-window duration')
    cfg.checkpoint_identity = checkpoint_identity(cfg.checkpoint)
    frames, vectors, support = [], [], []
    for session in cfg.sessions:
        frame, values, counts = extract_session(cfg, session, model, training)
        frames.append(frame)
        vectors.append(values)
        support.append(counts)
    del model, checkpoint
    if str(cfg.device).startswith('cuda'):
        torch.cuda.empty_cache()
    rate_max = max(frame.window_rate_hz.max() for frame in frames)
    time_max = max(15, np.ceil(max(frame.session_minute.max() for frame in frames) / 15) * 15)
    for frame, values, session in zip(frames, vectors, cfg.sessions):
        directory = output / session.name
        print(f'{session.name}: fitting {len(frame):,} individual points.', flush=True)
        coordinates = fit_coordinates(values, cfg, directory / 'cache')
        frame['umap_1'], frame['umap_2'] = coordinates.T
        frame.to_csv(directory / 'trial_umap_coordinates.csv', index=False)
        plot_session(frame, cfg, directory, rate_max, time_max)
    joint = pd.concat(frames, ignore_index=True)
    assert not joint.duplicated(['global_unit_id', 'stored_trial_index']).any()
    print(f'Joint fit: {len(joint):,} individual points across {len(frames)} sessions.', flush=True)
    coordinates = fit_coordinates(np.concatenate(vectors), cfg, output / 'joint/cache')
    joint['umap_1'], joint['umap_2'] = coordinates.T
    joint.to_csv(output / 'joint/trial_umap_coordinates.csv', index=False)
    plot_joint(joint, cfg, output / 'joint')
    pd.DataFrame(support).to_csv(output / 'session_support.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    print(pd.DataFrame(support).to_string(index=False), flush=True)
    print(f'Saved session and joint figures under {output}', flush=True)
