"""Trial annotations on unchanged DUNL shape-space coordinates."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.data.io import resolve, require_compute
from src.data.recording import Recording
from src.data.task import read_trials, selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.dunl_shape_biology import behavioral_labels
from src.experiments.responses.dunl_shape_umap import map_axes

OUTCOMES = {'Reward':'#368c72','Omission':'#b05d8c','No response':'#555555'}
HISTORY_COLUMNS = {'Reward':'past_reward_fraction','Omission':'past_omission_fraction','No response':'past_no_response_fraction'}


def recent_outcome_fractions(trials, count):
    """Exactly the preceding source trials, with no current-trial or missing-label leakage."""
    if count < 1 or trials.source_trial_row.duplicated().any():
        raise ValueError('History needs a positive length and unique source-trial rows')
    indexed = trials.set_index('source_trial_row').condition
    rows = trials.source_trial_row.to_numpy()
    prior = np.stack([indexed.reindex(rows-lag).to_numpy() for lag in range(1,count+1)],axis=1)
    valid = np.isin(prior,list(OUTCOMES)).all(axis=1)
    result = pd.DataFrame({'source_trial_row':rows,'history_complete':valid})
    for outcome,column in HISTORY_COLUMNS.items():
        result[column] = np.where(valid,(prior==outcome).mean(axis=1),np.nan)
    return result


def run(cfg):
    require_compute()
    source, output = resolve(cfg.source),resolve(cfg.output)
    saved_cfg = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(saved_cfg.unit_filters) != OmegaConf.to_container(cfg.unit_filters):
        raise ValueError('Saved UMAP uses different unit eligibility')
    table = pd.read_csv(source/'trial_coordinates.csv')
    table['plot_row'] = np.arange(len(table))
    cached = np.load(resolve(cfg.reconstructions))
    if str(cached['fingerprint']) != saved_cfg.resolved.source_fingerprint:
        raise ValueError('Reconstruction cache fingerprint differs from UMAP')
    times = cached['times']
    bin_size = float(np.median(np.diff(times)))
    duration = len(times)*bin_size
    counts = cached['counts'][table.cache_row.to_numpy()]
    np.testing.assert_array_equal(counts.sum(axis=1),table.spike_count.to_numpy())
    table['trial_mean_rate_hz'] = counts.sum(axis=1)/duration
    annotations,recordings = [],[]
    for recording,group in table.groupby('recording_file'):
        with Recording(resolve(cfg.recording_root)/(recording+'.h5')) as rec:
            _,current = selected_units(rec,unit_filters=cfg.unit_filters)
            if set(current.global_unit_id) != set(group.global_unit_id):
                raise ValueError(f'Current unit cohort differs from cached UMAP: {recording}')
            trials = behavioral_labels(read_trials(rec,0.))
            clock = rec.info['clock']
        history = recent_outcome_fractions(trials,int(cfg.history_trials))
        trial = trials[['source_trial_row','goCue_start_time','condition']].merge(history,on='source_trial_row',validate='one_to_one')
        trial['recording_file'] = recording
        trial['recording_time_min'] = (trial.goCue_start_time-float(clock['origin_s']))/60.
        trial['recording_fraction'] = (trial.goCue_start_time-float(clock['origin_s']))/float(clock['duration_s'])
        trial = trial.rename(columns={'goCue_start_time':'source_go_cue','condition':'source_condition'})
        annotations.append(trial)
        recordings.append(dict(recording_file=recording,origin_s=float(clock['origin_s']),duration_s=float(clock['duration_s'])))
    table = table.merge(pd.concat(annotations,ignore_index=True),on=['recording_file','source_trial_row'],validate='many_to_one',how='left').sort_values('plot_row').reset_index(drop=True)
    np.testing.assert_array_equal(table.plot_row,np.arange(len(counts)))
    np.testing.assert_allclose(table.source_go_cue,table.goCue_start_time)
    if not table.source_condition.eq(table.condition).all():
        raise ValueError('Current outcomes disagree with saved UMAP annotations')
    if not np.isfinite(table.recording_time_min).all() or (table.recording_time_min<0).any():
        raise ValueError('Invalid recording-relative time')
    complete = table.history_complete.eq(True)
    np.testing.assert_allclose(table.loc[complete,list(HISTORY_COLUMNS.values())].sum(axis=1),1.)
    output.mkdir(parents=True,exist_ok=True)
    columns = ['cache_row','unit_index','global_unit_id','recording_file','source_trial_row','umap_1','umap_2',
               'trial_mean_rate_hz','recording_time_min','recording_fraction','condition','history_complete',*HISTORY_COLUMNS.values()]
    table[columns].to_csv(output/'trial_overlays.csv',index=False)
    pd.DataFrame(recordings).to_csv(output/'recording_times.csv',index=False)
    cfg.resolved = dict(source_fingerprint=saved_cfg.resolved.source_fingerprint,
        coordinates='Original saved UMAP; each dot is one sampled held-out neuron-trial; no neighborhood averaging or refitting',
        firing_rate='Observed spike count divided by response-window duration; per trial, not reconstructed rate or per-neuron lifetime mean; logarithmic color scale in Hz',
        window_s=[float(times[0]-bin_size/2),float(times[-1]+bin_size/2)],bin_size_s=bin_size,
        recording_time='Go cue minus canonical recording clock origin, in minutes',
        history='Exactly the previous three source trials from the complete recording, excluding current trial; missing or excluded outcomes make all three fractions missing'.replace('three',str(cfg.history_trials)),
        outcome='Same reward/omission/no-response classification as prior DUNL biology analysis; no response remains separate from omission',
        trials=len(table),units=int(table.unit_index.nunique()),history_missing_dots=int((~complete).sum()),
        missing_color='Gray',plot_order='Single reproducible random order shared across panels to avoid category overpainting')
    OmegaConf.save(cfg,output/'config.yaml')
    draw(table,cfg,output)
    print(f'Saved {output}/trial_overlays.png; {len(table):,} dots, {(~complete).sum()} with unavailable history.',flush=True)
    print(table[['trial_mean_rate_hz','recording_time_min','recording_fraction']].agg(['min','median','max']).to_string(),flush=True)


def draw(table,cfg,output,coordinate_columns=('umap_1','umap_2'),axis_labels=('UMAP 1','UMAP 2'),filename='trial_overlays.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize, LinearSegmentedColormap, ListedColormap, BoundaryNorm
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    order = np.random.default_rng(cfg.seed).permutation(len(table))
    xy = table[list(coordinate_columns)].to_numpy()[order]
    fig,axes = plt.subplots(2,3,figsize=(15,8.7),layout='constrained',sharex=True,sharey=True)
    mean_rate = table.trial_mean_rate_hz.to_numpy()
    rate_cmap = plt.get_cmap('magma').copy()
    rate_cmap.set_bad('#aaaaaa')
    points = axes[0,0].scatter(*xy.T,c=mean_rate[order],norm=LogNorm(mean_rate[mean_rate>0].min(),mean_rate.max()),cmap=rate_cmap,s=4,linewidths=0)
    map_axes(axes[0,0],'Mean firing rate · current trial')
    bar = fig.colorbar(points,ax=axes[0,0],shrink=.85,pad=.015,label='Hz · log scale')
    ticks = [v for v in [.1,.2,.5,1,2,5,10,20,50,100,200,500] if mean_rate.min()<=v<=mean_rate.max()]
    bar.ax.yaxis.set_major_locator(FixedLocator(ticks));bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    bar.ax.yaxis.set_minor_locator(NullLocator())
    points = axes[0,1].scatter(*xy.T,c=table.recording_time_min.to_numpy()[order],cmap='viridis',s=4,linewidths=0)
    map_axes(axes[0,1],'Time within recording')
    fig.colorbar(points,ax=axes[0,1],shrink=.85,pad=.015,label='Minutes from recording start')
    names = list(OUTCOMES)
    if not table.condition.isin(names).all():
        names.append('Excluded')
    colors = [OUTCOMES.get(name,'#aaaaaa') for name in names]
    code = table.condition.map({name:i for i,name in enumerate(names)}).to_numpy()
    points = axes[0,2].scatter(*xy.T,c=code[order],cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(len(names)+1)-.5,len(names)),s=4,linewidths=0)
    map_axes(axes[0,2],'Current trial outcome')
    bar = fig.colorbar(points,ax=axes[0,2],shrink=.85,pad=.015,ticks=np.arange(len(names)))
    bar.ax.set_yticklabels(names)
    for ax,(name,column) in zip(axes[1],HISTORY_COLUMNS.items()):
        cmap = LinearSegmentedColormap.from_list(name,['#f1f1f1',OUTCOMES[name]])
        cmap.set_bad('#aaa')
        points = ax.scatter(*xy.T,c=table[column].to_numpy()[order],cmap=cmap,norm=Normalize(0,1),s=4,linewidths=0,plotnonfinite=True)
        map_axes(ax,f'Previous {cfg.history_trials} trials · {name.lower()} fraction')
        bar = fig.colorbar(points,ax=ax,shrink=.85,pad=.015)
        ticks = np.arange(cfg.history_trials+1)/cfg.history_trials
        bar.set_ticks(ticks,labels=[f'{100*v:.0f}%' for v in ticks])
    for ax in axes.flat:
        ax.set_aspect('equal',adjustable='box')
        ax.set(xlabel=axis_labels[0],ylabel=axis_labels[1])
    fig.savefig(output/filename,dpi=200);plt.close(fig)
