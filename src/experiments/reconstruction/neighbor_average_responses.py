"""Compare neighbor-averaged observed activity with joint-latent reconstructions."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import torch
from omegaconf import OmegaConf

from src.experiments.reconstruction.residual_neighbor_responses import (
    correlations, load_responses, selections, standardized_shape)


def plot_examples(examples, frame, anchors, neighbors, observed, predicted, times, cfg, output):
    traces = []
    for shape_only in [True, False]:
        fig, axes = plt.subplots(3, 2, figsize=(15, 11), layout='constrained')
        for row, example in enumerate(examples.itertuples()):
            anchor = int(example.point_index)
            anchor_row = int(np.flatnonzero(anchors == anchor)[0])
            for col, scope in enumerate(['Unrestricted','Cross-session']):
                selected = neighbors[scope][anchor_row, :cfg.example_neighbors]
                curves = np.stack([observed[anchor], observed[selected].mean(0), predicted[anchor], predicted[selected].mean(0)])
                r = correlations(standardized_shape(curves[1]), standardized_shape(curves[2]))
                plot_curves = standardized_shape(curves) if shape_only else curves
                ax = axes[row, col]
                for curve, color, width, style, label in zip(plot_curves,
                        ['#b8bec7','#2378b5','#e58225','#228d74'], [1,2.2,2.2,1.5], ['-','-','-','--'],
                        ['Anchor observed','Mean neighbor observed','Anchor reconstruction','Mean neighbor reconstruction']):
                    ax.plot(times, curve, color=color, lw=width, linestyle=style, label=label)
                ax.axvline(0, color='.6', lw=.8)
                item = frame.iloc[anchor]
                ax.set(title=f'{example.example.capitalize()}-rate anchor · {scope}\n{item.session} U{item.unit_id} · mean raw vs anchor reconstruction r={r:.2f}',
                       xlabel='Time from bout onset (s)', ylabel='Within-curve z-score' if shape_only else 'Firing rate (Hz)')
                ax.spines[['top','right']].set_visible(False)
                if shape_only:
                    traces.append(pd.DataFrame(dict(example=example.example,scope=scope,anchor_index=anchor,time_s=times,
                        anchor_observed_hz=curves[0],mean_neighbor_observed_hz=curves[1],anchor_reconstructed_hz=curves[2],
                        mean_neighbor_reconstructed_hz=curves[3])))
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
        fig.suptitle(f'Average of {cfg.example_neighbors} nearest neighbors: observed versus reconstructed\n'
                     'Same three anchors as before; anchor excluded from neighbors; Gaussian σ = 100 ms', fontsize=16)
        fig.savefig(output/('neighbor_average_shapes.png' if shape_only else 'neighbor_average_hz.png'),dpi=170)
        plt.close(fig)
    pd.concat(traces,ignore_index=True).to_csv(output/'example_average_curves.csv',index=False)


def plot_summary(metrics, baseline, output):
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
    for ax,scope in zip(axes,['Unrestricted','Cross-session']):
        for stage,color in [('Residual neighbors','#2378b5'),('Random neighbors','#a4aab4')]:
            table=metrics.query('scope == @scope and stage == @stage').groupby('neighbors').anchor_reconstruction_r.median()
            ax.plot(table.index,table.values,marker='o',lw=2,color=color,label=stage)
        ax.axhline(baseline,color='#e58225',linestyle='--',label='Anchor raw vs its reconstruction')
        ax.set(title=scope,xlabel='Number of observed responses averaged',ylabel='Median shape correlation with anchor reconstruction',
               xticks=sorted(metrics.neighbors.unique()),ylim=(-.1,1))
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,fontsize=9)
    fig.suptitle('Does averaging observed neighbors recover the reconstructed shape?\n220 fixed anchors · exact cosine neighbors in residual 256D latents',fontsize=15)
    fig.savefig(output/'neighbor_average_summary.png',dpi=180);plt.close(fig)


def run(cfg):
    source,output=Path(cfg.source),Path(cfg.output)
    output.mkdir(parents=True,exist_ok=False)
    OmegaConf.save(cfg,output/'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    folder=source/'latent_residualization'; previous=folder/'neighbor_responses'
    frame=pd.read_csv(folder/'joint_coordinates.csv')
    with np.load(folder/'cache/joint_residuals.npz') as cache:
        original,residual=cache['original'],cache['residual']
    saved=torch.load(source/'checkpoint.pt',map_location='cpu',weights_only=False)
    raw,predicted,times,dt=load_responses(source,frame,original,saved)
    observed=gaussian_filter1d(raw,cfg.smoothing_ms/1000/dt,axis=-1,mode='reflect')
    reconstructed=gaussian_filter1d(predicted,cfg.smoothing_ms/1000/dt,axis=-1,mode='reflect')
    anchors=pd.read_csv(previous/'anchor_metrics.csv').anchor_index.unique()
    if len(anchors)!=220:raise ValueError('Expected the same 220 prior anchors')
    examples=pd.read_csv(previous/'example_neighbors.csv').query('scope == "Cross-session" and rank == 0')
    examples=examples.set_index('example').loc[['low','middle','high']].reset_index()
    rng=np.random.default_rng(cfg.seed)
    max_k=max(cfg.neighbor_counts)
    rows,neighbor_sets,stored=[],{},dict(anchors=anchors)
    anchor_shape=standardized_shape(reconstructed[anchors])
    baseline=correlations(standardized_shape(observed[anchors]),anchor_shape)
    previous_pairs=pd.read_csv(previous/'neighbor_pairs.csv')
    for scope in ['Unrestricted','Cross-session']:
        cross=scope=='Cross-session'
        nearest,_=selections(frame,residual,anchors,max_k,cross)
        # Reuse and verify the exact original 10-NN choices for every anchor.
        expected=previous_pairs.query('stage == "Residual" and scope == @scope').pivot(index='anchor_index',columns='rank',values='neighbor_index').loc[anchors].to_numpy()
        np.testing.assert_array_equal(nearest[:,:10],expected)
        random=np.stack([rng.choice(np.flatnonzero(frame.session.to_numpy()!=frame.session.iloc[a]) if cross
                        else np.flatnonzero(np.arange(len(frame))!=a),max_k,replace=False) for a in anchors])
        neighbor_sets[scope]=nearest
        for stage,indices in [('Residual neighbors',nearest),('Random neighbors',random)]:
            stored[f'{scope}_{stage}']=indices
            for k in cfg.neighbor_counts:
                selected=indices[:,:k]
                # Equal-weight arithmetic mean in Hz; shape normalization is applied only afterwards.
                average=observed[selected].mean(1)
                mean_reconstruction=reconstructed[selected].mean(1)
                shape=standardized_shape(average)
                # Smoothing and averaging must commute; verify raw averaging explicitly.
                np.testing.assert_allclose(average,gaussian_filter1d(raw[selected].mean(1),cfg.smoothing_ms/1000/dt,
                    axis=-1,mode='reflect'),rtol=2e-6,atol=2e-5)
                rows.append(pd.DataFrame(dict(scope=scope,stage=stage,neighbors=k,anchor_index=anchors,
                    anchor_reconstruction_r=correlations(shape,anchor_shape),
                    mean_reconstruction_r=correlations(shape,standardized_shape(mean_reconstruction)),
                    anchor_own_observed_r=baseline,
                    unsmoothed_anchor_reconstruction_r=correlations(standardized_shape(raw[selected].mean(1)),standardized_shape(predicted[anchors])),
                    unique_neurons=[len(frame.iloc[n][['session','unit_id']].drop_duplicates()) for n in selected],
                    unique_trials=[len(frame.iloc[n][['session','trial_row']].drop_duplicates()) for n in selected])))
    metrics=pd.concat(rows,ignore_index=True)
    metrics.to_csv(output/'anchor_average_metrics.csv',index=False)
    summary=metrics.groupby(['scope','stage','neighbors'])[['anchor_reconstruction_r','mean_reconstruction_r',
        'anchor_own_observed_r','unsmoothed_anchor_reconstruction_r','unique_neurons','unique_trials']].median()
    summary.to_csv(output/'average_summary.csv')
    (output/'cache').mkdir()
    np.savez_compressed(output/'cache/neighbor_indices.npz',**stored)
    plot_examples(examples,frame,anchors,neighbor_sets,observed,reconstructed,times,cfg,output)
    plot_summary(metrics,float(np.nanmedian(baseline)),output)
    (output/'methods.txt').write_text(
        f'Source: {source.resolve()}\nSame 220 anchors (20 per session), same three examples, and exact first 10 residual neighbors as prior analysis.\n'
        'Exact cosine search across the 96,373 retained 256D residual joint latents; no UMAP distances. Self always excluded.\n'
        'Cross-session excludes the entire anchor session; repeated donor neurons/trials remain possible and are counted in metrics.\n'
        f'Neighbor counts: {list(cfg.neighbor_counts)}. Nested neighbor sets; random controls use the same eligible pool without replacement.\n'
        'Average observed raw 100ms firing-rate bins in Hz with equal weight per neighbor, then Gaussian smooth sigma100ms.\n'
        'Compare averaged observations to anchor reconstruction (primary), and mean neighbor reconstructions (secondary).\n'
        'Reconstruct from original joint features using the trained final linear layer, restoring each pair baseline and neuron scale.\n'
        'Pearson correlation standardizes each final curve; individual neighbors are NOT standardized before averaging.\n'
        'Hz curves may differ in baseline/amplitude because neighbors can come from different neurons. Shape scores ignore offset and amplitude.\n'
        'Median over anchors; random control uses one fixed seeded set per anchor. These are descriptive cohort measurements, not independent trials.\n'
        'Latents were inferred from these same activity windows with original fixed masks. This is not an independent held-out denoising test.\n')
    print(summary.to_string(),flush=True)
    print(f'Saved: {output}',flush=True)
