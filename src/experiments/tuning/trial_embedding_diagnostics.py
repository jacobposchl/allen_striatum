"""Explain saved UMAP geometry using spike activity and recorded metadata."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def plot_rate_slope(cfg):
    """Fit within-trial rate slopes and recolor existing UMAP coordinates."""
    from omegaconf import OmegaConf
    from src.data.recording import Recording
    from src.experiments.forecasting.cue_trial import cue_counts

    source = Path(cfg.source)
    output = Path(cfg.output) / 'trial_level'
    frame = pd.read_csv(output/'trial_neuron_umap_coordinates.csv')
    units, trials = pd.read_csv(source/'units.csv'), pd.read_csv(source/'trials.csv')
    saved = OmegaConf.load(source.parent/'config.yaml')
    dt = float(cfg.slope_bin_s)
    if not np.isclose(1 / dt, round(1 / dt)):
        raise ValueError('Slope bin width must divide one second')
    n = round(1 / dt)
    with Recording(saved.recording) as recording:
        if recording.identity != saved.source_identity:
            raise ValueError('Recording identity differs from cached embeddings')
        counts = cue_counts(recording, units, trials.goCue_start_time.to_numpy(), n, dt)
    with np.load(source/'cache/behavior_controls.npz') as cache:
        np.testing.assert_array_equal(counts[:,:,:n].sum(-1), cache['rates'][:,0,:])
        np.testing.assert_array_equal(counts[:,:,n:].sum(-1), cache['rates'][:,1,:])
    times = (np.arange(2*n)+.5)*dt-1
    centered = times-times.mean()
    slopes = np.einsum('tub,b->tu', counts.astype(float)/dt, centered)/np.sum(centered**2)
    ui = pd.Series(np.arange(len(units)),index=units.id).loc[frame.unit_id].to_numpy()
    ti = pd.Series(np.arange(len(trials)),index=trials.stored_trial_index).loc[frame.stored_trial_index].to_numpy()
    frame['firing_rate_slope_hz_per_s'] = slopes[ti,ui]
    assert np.isfinite(frame.firing_rate_slope_hz_per_s).all()
    # Verify the closed-form slopes against direct line fits on representative points.
    for row in np.linspace(0,len(frame)-1,20,dtype=int):
        expected = np.polyfit(times, counts[ti[row],ui[row]]/dt,1)[0]
        np.testing.assert_allclose(frame.firing_rate_slope_hz_per_s.iloc[row],expected,atol=1e-10)
    limit = float(np.max(np.abs(frame.firing_rate_slope_hz_per_s)))
    norm = SymLogNorm(linthresh=1, vmin=-limit, vmax=limit, base=10)
    fig,axes=plt.subplots(2,2,figsize=(12,10))
    rng=np.random.default_rng(cfg.seed)
    for condition,ax in zip(CONDITIONS,axes.ravel()):
        part=frame.loc[frame.condition.eq(condition)]
        part=part.iloc[rng.permutation(len(part))]
        ax.scatter(part.umap_1,part.umap_2,c=part.firing_rate_slope_hz_per_s,
                   cmap='RdBu_r',norm=norm,s=3,linewidths=0)
        ax.set(title=condition.replace('_',' · ').upper(),xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[])
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Learned neuron embeddings · firing-rate slope across the cue window',fontsize=16)
    fig.tight_layout(rect=(0,.10,.88,.94))
    cax=fig.add_axes([.9,.25,.018,.5])
    ticks=[v for v in [-1000,-100,-10,-1,0,1,10,100,1000] if abs(v)<=limit]
    bar=fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm,cmap='RdBu_r'),cax=cax,ticks=ticks,
                    label='Firing-rate slope (Hz/s) · symmetric log colors')
    bar.ax.set_yticklabels([str(v) for v in ticks])
    fig.text(.07,.025,f'Fixed UMAP coordinates. Each point = neuron × trial; linear fit to {dt*1000:g}-ms spike-count rates from −1 to +1 s around cue.\n'
             'Red = rising activity toward post-cue; blue = falling activity. Shared signed-log scale, linear within ±1 Hz/s.\n'
             'Zero-total-spike windows excluded. A slope summarizes a trend; it does not measure peak timing or all transient responses.',fontsize=9)
    fig.savefig(output/'trial_neuron_umap_by_firing_rate_slope.png',dpi=180)
    plt.close(fig)
    frame.to_csv(output/'trial_neuron_umap_firing_rate_slope.csv',index=False)
    print(f'Verified phase spike counts against embedding inputs and slopes against direct fits; {len(frame)} points; color range ±{limit:.2f} Hz/s.')


def run(cfg):
    source = Path(cfg.source)
    output = Path(cfg.output) / 'trial_level'
    frame = pd.read_csv(output / 'trial_neuron_umap_coordinates.csv')
    units, trials = pd.read_csv(source/'units.csv'), pd.read_csv(source/'trials.csv')
    ui = pd.Series(np.arange(len(units)), index=units.id).loc[frame.unit_id].to_numpy()
    ti = pd.Series(np.arange(len(trials)), index=trials.stored_trial_index).loc[frame.stored_trial_index].to_numpy()
    with np.load(source/'cache/behavior_controls.npz') as cache:
        counts = cache['rates']
    frame['pre_spikes'], frame['post_spikes'] = counts[ti, 0, ui], counts[ti, 1, ui]
    total = frame.pre_spikes + frame.post_spikes
    np.testing.assert_allclose(total, frame.cue_window_spike_count)
    assert (total > 0).all()
    frame['post_fraction'] = frame.post_spikes / total
    frame['activity'] = np.where(frame.pre_spikes.eq(0), 'Post only', np.where(frame.post_spikes.eq(0), 'Pre only', 'Both'))
    frame['count_bin'] = pd.cut(total, [0,1,2,5,10,20,np.inf], labels=['1','2','3–5','6–10','11–20','>20']).astype(str)
    frame['region'] = units.ccf_acronym.to_numpy()[ui]
    frame['cell_label'] = units.label.to_numpy()[ui]
    frame['minute'] = frame.cue_time_s / 60
    with np.load(source/'cache/trained_full.npz') as cache:
        raw = cache['embedding']
    vectors = raw[ti, :, ui].astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    vectors = vectors.mean(axis=1)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    palettes = {'activity': {'Pre only':'#cc79a7','Post only':'#009e73','Both':'#4c78a8'},
                'region': {'CP':'#c99419','ACB':'#334b62'},
                'cell_label': {'D1':'#7b3294','D2':'#008837','Unlabeled':'#bdbdbd'}}
    rng = np.random.default_rng(cfg.seed)
    for filename, fields, titles in [
        ('umap_activity_diagnostics.png', ['cue_window_spike_count','post_fraction','activity'],
         ['Total spikes in cue window','Fraction of spikes after cue','Which cue phases contain spikes?']),
        ('umap_metadata_diagnostics.png', ['region','cell_label','minute'],
         ['Anatomical region','Recorded cell label','Recording time (min)'])]:
        fig, axes = plt.subplots(4,3,figsize=(15,15))
        for c, condition in enumerate(CONDITIONS):
            part = frame.loc[frame.condition.eq(condition)]
            order = rng.permutation(len(part))
            part = part.iloc[order]
            for j, field in enumerate(fields):
                ax = axes[c,j]
                if field in palettes:
                    colors = part[field].map(palettes[field])
                    ax.scatter(part.umap_1,part.umap_2,c=colors,s=3,alpha=.7,linewidths=0)
                    if c==0:
                        ax.legend(handles=[Patch(color=v,label=k) for k,v in palettes[field].items()],fontsize=9,frameon=False)
                else:
                    options = dict(cmap='viridis')
                    if field=='cue_window_spike_count':
                        options['norm']=LogNorm(vmin=1,vmax=frame.cue_window_spike_count.max())
                    else:
                        options.update(vmin=0,vmax=1 if field=='post_fraction' else 75)
                    im=ax.scatter(part.umap_1,part.umap_2,c=part[field],s=3,linewidths=0,**options)
                    if c==0:
                        fig.colorbar(im,ax=ax,fraction=.035,pad=.02)
                ax.set(xticks=[],yticks=[])
                if c==0: ax.set_title(titles[j],fontsize=12)
                if j==0: ax.set_ylabel(condition.replace('_',' · ').upper(),fontsize=12)
                ax.spines[['top','right']].set_visible(False)
        fig.suptitle('What separates the trial-level learned-embedding UMAP groups?',fontsize=17)
        fig.tight_layout(rect=(0,.035,1,.97))
        fig.text(.07,.015,'Coordinates unchanged. One point = unit × trial; −1 to +1 s around cue. Zero-total-spike points excluded.',fontsize=11)
        fig.savefig(output/filename,dpi=180)
        plt.close(fig)
    # Descriptive neighbor agreement in the original space as well as the drawing.
    records=[]
    for condition in CONDITIONS:
        indices=np.flatnonzero(frame.condition.eq(condition))
        part=frame.iloc[indices].reset_index(drop=True)
        queries=rng.choice(len(part),min(1000,len(part)),replace=False)
        for space, x, metric in [('UMAP',part[['umap_1','umap_2']].to_numpy(),'euclidean'),
                                  ('128D',vectors[indices],'cosine')]:
            neighbors=NearestNeighbors(n_neighbors=64,metric=metric,n_jobs=4).fit(x).kneighbors(x[queries],return_distance=False)
            qrows=[]; nrows=[]
            for q, ns in zip(queries,neighbors):
                # Remove same-neuron repeats to assess structure shared across units.
                chosen=ns[part.unit_id.to_numpy()[ns] != part.unit_id.iloc[q]][:10]
                qrows.extend([q]*len(chosen)); nrows.extend(chosen)
            qrows,nrows=np.asarray(qrows),np.asarray(nrows)
            random_rows=rng.integers(len(part),size=(len(qrows),20))
            allowed=part.unit_id.to_numpy()[random_rows] != part.unit_id.to_numpy()[qrows,None]
            for field in ['activity','count_bin','region','cell_label']:
                values=part[field].to_numpy()
                observed=np.mean(values[qrows]==values[nrows])
                baseline=((values[qrows,None]==values[random_rows])&allowed).sum()/allowed.sum()
                records.append(dict(condition=condition,space=space,feature=field,neighbor_agreement=observed,
                                    random_agreement=baseline,enrichment=observed/baseline,neighbor_pairs=len(qrows)))
            for field in ['minute','peak_lag_s']:
                values=part[field].to_numpy()
                observed=np.mean(abs(values[qrows]-values[nrows]))
                baseline=(abs(values[qrows,None]-values[random_rows])*allowed).sum()/allowed.sum()
                records.append(dict(condition=condition,space=space,feature=field,neighbor_mean_abs_difference=observed,
                                    random_mean_abs_difference=baseline,difference_ratio=observed/baseline,neighbor_pairs=len(qrows)))
        print(f'{condition}: original-space and UMAP neighborhoods checked',flush=True)
    summary=pd.DataFrame(records)
    summary.to_csv(output/'neighborhood_diagnostics.csv',index=False)
    frame.to_csv(output/'point_diagnostics.csv',index=False)
    print(summary.loc[summary.space.eq('128D')].to_string(index=False),flush=True)


def plot_summary(cfg):
    """Recolor fixed trial UMAPs using exact cue-window counts and metadata."""
    from omegaconf import OmegaConf
    from src.data.recording import Recording

    source = Path(cfg.source)
    frame = pd.read_csv(cfg.coordinates)
    units, trials = pd.read_csv(source / 'units.csv'), pd.read_csv(source / 'trials.csv')
    saved = OmegaConf.load(source.parent / 'config.yaml')
    before, after = float(cfg.before_s), float(cfg.after_s)
    if not np.isfinite([before, after]).all() or min(before, after) <= 0:
        raise ValueError('Cue-window durations must be finite and positive')
    if units.id.duplicated().any() or trials.stored_trial_index.duplicated().any():
        raise ValueError('Source neuron and trial identifiers must be unique')
    ui = pd.Series(np.arange(len(units)), index=units.id).loc[frame.unit_id].to_numpy()
    ti = pd.Series(np.arange(len(trials)), index=trials.stored_trial_index).loc[frame.stored_trial_index].to_numpy()
    np.testing.assert_allclose(frame.cue_time_s, trials.goCue_start_time.to_numpy()[ti])
    if set(frame.condition) != set(CONDITIONS):
        raise ValueError('Expected all four choice/outcome conditions')
    expected = np.char.add(np.where(trials.animal_response.to_numpy()[ti] == 0, 'left', 'right'),
                           np.where(trials.rewarded.to_numpy()[ti] == 1, '_reward', '_omission'))
    np.testing.assert_array_equal(frame.condition.to_numpy(), expected)
    counts = np.empty((len(trials), len(units), 2), dtype=np.int64)
    with np.load(source / 'cache/behavior_controls.npz') as cache:
        original_counts = cache['rates']
    with Recording(saved.recording) as recording:
        if recording.identity != saved.source_identity:
            raise ValueError('Recording identity differs from cached embeddings')
        np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].global_unit_id, units.global_unit_id)
        cues = trials.goCue_start_time.to_numpy() + float(recording.info['clock']['origin_s'])
        edges = cues[:, None] + np.array([-before, 0, after])
        supported = np.zeros(len(cues), dtype=bool)
        for start, stop in recording.intervals('pre_opto'):
            supported |= (edges[:, 0] >= start) & (edges[:, -1] <= stop)
        if not supported.all():
            raise ValueError(f'{(~supported).sum()} cue windows lack complete pre-opto support')
        original_edges = cues[:, None] + np.array([-1., 0., 1.])
        for column, source_row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(source_row))
            counts[:, column] = np.diff(np.searchsorted(spikes, edges, side='left'), axis=1)
            original = np.diff(np.searchsorted(spikes, original_edges, side='left'), axis=1)
            np.testing.assert_array_equal(original, original_counts[:, :, column])
            if column in {0, len(units) // 2, len(units) - 1}:
                for trial in [0, len(trials) // 2, len(trials) - 1]:
                    for phase in range(2):
                        direct = np.count_nonzero((spikes >= edges[trial, phase]) & (spikes < edges[trial, phase + 1]))
                        assert counts[trial, column, phase] == direct
    frame['pre_spikes'], frame['post_spikes'] = counts[ti, ui].T
    frame['total_spikes'] = frame.pre_spikes + frame.post_spikes
    frame['post_fraction'] = np.divide(frame.post_spikes.to_numpy(), frame.total_spikes.to_numpy(),
                                      out=np.full(len(frame), np.nan), where=frame.total_spikes.to_numpy() > 0)
    frame['activity'] = np.select([frame.total_spikes.eq(0), frame.pre_spikes.eq(0), frame.post_spikes.eq(0)],
                                  ['Neither', 'Post only', 'Pre only'], default='Both')
    frame['region'], frame['cell_label'] = units.ccf_acronym.to_numpy()[ui], units.label.to_numpy()[ui]
    frame['minute'] = frame.cue_time_s / 60
    palettes = {
        'activity': {'Pre only': '#cc79a7', 'Post only': '#009e73', 'Both': '#4c78a8', 'Neither': '#c8c8c8'},
        'region': {'CP': '#c99419', 'ACB': '#334b62'},
        'cell_label': {'D1': '#7b3294', 'D2': '#008837', 'Unlabeled': '#bdbdbd'},
    }
    if not frame.total_spikes.eq(0).any():
        palettes['activity'].pop('Neither')
    for field, palette in palettes.items():
        if not frame[field].isin(palette).all():
            raise ValueError(f'Unrecognized {field} labels: {set(frame[field]) - set(palette)}')
    maximum = max(1, int(frame.total_spikes.max()))
    time_maximum = max(15, np.ceil(frame.minute.max() / 15) * 15)
    norms = {
        'total_spikes': SymLogNorm(linthresh=1, vmin=0, vmax=maximum, base=10),
        'post_fraction': matplotlib.colors.Normalize(0, 1),
        'minute': matplotlib.colors.Normalize(0, time_maximum),
    }
    columns = [('total_spikes', 'Total spikes in cue window'), ('post_fraction', 'Fraction of spikes after cue'),
               ('activity', 'Which cue phases contain spikes?'), ('region', 'Anatomical region'),
               ('cell_label', 'Recorded cell type'), ('minute', 'Recording time (min)')]
    cmap = matplotlib.colormaps['viridis'].copy()
    cmap.set_bad('#c8c8c8')
    fig = plt.figure(figsize=tuple(cfg.figure_size))
    grid = fig.add_gridspec(5, len(columns), height_ratios=[.14, 1, 1, 1, 1],
                           left=.04, right=.99, bottom=.10, top=.89, wspace=.10, hspace=.12)
    for column, (field, title) in enumerate(columns):
        header = fig.add_subplot(grid[0, column])
        header.set_title(title, fontsize=16, pad=16)
        if field in palettes:
            header.axis('off')
            handles = [Patch(color=color, label=label) for label, color in palettes[field].items()]
            header.legend(handles=handles, loc='center', ncol=2 if field == 'activity' else 3,
                          frameon=False, fontsize=13, handlelength=1.1, columnspacing=.8)
        else:
            bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norms[field], cmap=cmap),
                               cax=header, orientation='horizontal')
            if field == 'total_spikes':
                bar.set_ticks([v for v in [0, 1, 10, 100, 1000, 10000] if v <= maximum])
            elif field == 'minute':
                bar.set_ticks(np.arange(0, time_maximum + 1, 15))
            bar.ax.tick_params(labelsize=12, length=3, pad=3)
    rng = np.random.default_rng(cfg.seed)
    for row, condition in enumerate(CONDITIONS):
        part = frame.loc[frame.condition.eq(condition)]
        part = part.iloc[rng.permutation(len(part))]
        for column, (field, _) in enumerate(columns):
            ax = fig.add_subplot(grid[row + 1, column])
            if field in palettes:
                ax.scatter(part.umap_1, part.umap_2, c=part[field].map(palettes[field]),
                           s=cfg.point_size, alpha=.8, linewidths=0)
            else:
                ax.scatter(part.umap_1, part.umap_2, c=part[field], cmap=cmap, norm=norms[field],
                           s=cfg.point_size, linewidths=0, plotnonfinite=True)
            ax.set(xticks=[], yticks=[])
            ax.spines[['top', 'right']].set_visible(False)
            if column == 0:
                ax.set_ylabel(condition.replace('_', ' · ').upper(), fontsize=17, labelpad=16)
    fig.suptitle(cfg.get('title', 'December 10 · Trial-level learned neuron embeddings'), fontsize=26, y=.98)
    fig.text(.5, .945, f'Cue-window coloring: −{before:g} to +{after:g} s · Same UMAP coordinates in every column',
             ha='center', fontsize=18)
    zero_count = int(frame.total_spikes.eq(0).sum())
    activity_note = (f'{zero_count:,} points have no spikes in the window: phase = Neither; '
                     'fraction = undefined (gray).' if zero_count else
                     'Every plotted neuron–trial window contains at least one spike.')
    embedding_note = cfg.get('embedding_note',
        'UMAPs retain the original −1 to +1 s embeddings and point selection; only coloring uses the new window.')
    fig.text(.04, .064,
             f'One point = neuron × trial. Pre: [−{before:g}, 0) s; post: [0, +{after:g}) s. '
             'Post fraction = post spikes / total spikes.\n'
             f'{embedding_note} Each condition has its own UMAP fit.\n'
             f'Color scales are shared across rows. Spike counts use log colors, linear near zero. '
             f'{activity_note}',
             fontsize=13, va='top', linespacing=1.6)
    output = Path(cfg.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
    print(f'Saved {output}; {len(frame):,} UMAP points; {zero_count:,} zero-spike windows.')
    print('Validated source identity, unit/trial mapping, original cached spike counts, and direct count checks.')
