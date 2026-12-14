"""Within-neuron axes, direction-count validation, and original-space variation modes."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize


def draw(cfg,table,units,points,valid,axes,cv,null_scores,mode_results,vectors,times,output):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,panels=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    ax=panels[0,0]
    ax.scatter(table.umap_1,table.umap_2,color='.85',s=2,linewidths=0,alpha=.3)
    rng=np.random.default_rng(cfg.seed)
    chosen=np.sort(rng.choice(len(units),120,replace=False))
    centers=units[['x','y']].to_numpy()[chosen]
    directions=units[['axis_x','axis_y']].to_numpy()[chosen]
    lengths=units.axis_sd.to_numpy()[chosen]*.8
    segments=np.stack([centers-directions*lengths[:,None],centers+directions*lengths[:,None]],axis=1)
    lines=LineCollection(segments,cmap='twilight',norm=Normalize(0,180),linewidths=1.2,alpha=.8)
    lines.set_array(units.axis_angle_deg.to_numpy()[chosen])
    ax.add_collection(lines)
    ax.set(title='Within-neuron axes · 120 sampled units',xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[])
    ax.set_aspect('equal',adjustable='datalim')
    fig.colorbar(lines,ax=ax,label='Axis angle (degrees)',shrink=.75)
    ax=panels[0,1]
    edges=np.linspace(0,180,19)
    n,_,bars=ax.hist(units.axis_angle_deg,bins=edges)
    for bar,angle in zip(bars,(edges[1:]+edges[:-1])/2):
        bar.set_color(plt.get_cmap('twilight')(angle/180))
    for i,direction in enumerate(axes):
        angle=np.degrees(np.arctan2(direction[1],direction[0]))%180
        ax.axvline(angle,color='.15',ls='--',lw=1.5,label=f'Shared axis {i+1}: {angle:.0f}°')
    ax.set(title='Direction distribution across all units',xlabel='Axis angle (degrees; 180° = 0°)',ylabel='Number of units',xticks=[0,45,90,135,180])
    ax.legend(frameon=False,fontsize=8)
    ax.grid(axis='y',alpha=.15)
    ax=panels[1,0]
    means=cv.groupby('axes').captured_fraction.mean()*100
    ax.plot(means.index,means,'o-',color='#347e76',label='Shared axes')
    ax.axhline(100*units.heldout_axis_capture.mean(),color='#9063a7',ls='--',label='Separate axis for every unit')
    ax.axhline(100*null_scores.individual_axis_capture.mean(),color='.55',ls=':',label='Shuffled unit identities')
    ax.set(title='Do extra directions explain other trials?',xlabel='Number of shared axes',ylabel='Held-out within-unit variance captured (%)',
           xticks=cfg.axis_counts,ylim=(45,75))
    ax.legend(frameon=False,fontsize=8,loc='upper right')
    ax.grid(alpha=.15)
    ax=panels[1,1]
    means=mode_results.groupby('modes').captured_fraction.mean()*100
    ax.plot(means.index,means,'o-',color='#347e76')
    ax.set(title='Original response curves: shared PCA modes',xlabel='Number of temporal variation modes',
           ylabel='Held-out within-unit variance captured (%)',xticks=[1,2,4,8,12,20],ylim=(0,100))
    ax.grid(alpha=.15)
    fig.savefig(output/'within_neuron_directions.png',dpi=190)
    plt.close(fig)

    # Show the strongest examples from each tagged class plus a typical unit.
    chosen=[]
    for label in ['D1','D2','Unlabeled']:
        group=units[units.label==label]
        chosen.append(int(group.heldout_axis_capture.idxmax()))
    chosen.append(int((units.heldout_axis_capture-units.heldout_axis_capture.median()).abs().idxmin()))
    fig,panels=plt.subplots(1,4,figsize=(12,3),layout='constrained')
    for ax,index in zip(panels,chosen):
        row=units.iloc[index]
        cloud=points[index,valid[index]]
        origin=cloud.mean(axis=0)
        cloud=cloud-origin
        scale=np.sqrt((cloud**2).sum(axis=1).mean())
        cloud/=scale
        direction=np.array([row.axis_x,row.axis_y])
        ax.scatter(*cloud.T,color='#507f92',s=25,alpha=.8)
        ax.plot([-2*direction[0],2*direction[0]],[-2*direction[1],2*direction[1]],color='#9063a7',lw=1.5)
        ax.axhline(0,color='.85',lw=.7); ax.axvline(0,color='.85',lw=.7)
        ax.set(title=f'{row.label.replace("Unlabeled","Untagged")} · unit {int(row.unit_index)}\nHeld-out capture {row.heldout_axis_capture:.0%}',
               xlabel='Centered UMAP 1',ylabel='Centered UMAP 2',xlim=(-2.7,2.7),ylim=(-2.7,2.7))
        ax.set_aspect('equal')
        ax.grid(alpha=.12)
    fig.savefig(output/'example_neuron_directions.png',dpi=180)
    plt.close(fig)

    fig,panels=plt.subplots(2,3,figsize=(10,5),layout='constrained',sharex=True,sharey=True)
    for i,ax in enumerate(panels.ravel()):
        mode=vectors[:,i]*np.sqrt(len(times))
        if mode[np.argmax(np.abs(mode))]<0:
            mode=-mode
        ax.plot(times,mode,color='#507f92',lw=1.5)
        ax.axhline(0,color='.5',lw=.7); ax.axvline(0,color='.5',lw=.7,ls=':')
        ax.set(title=f'Variation mode {i+1}')
        if i>=3: ax.set_xlabel('Time from go cue (s)')
        if i%3==0: ax.set_ylabel('Signed shape change')
        ax.grid(alpha=.15)
    fig.savefig(output/'shared_temporal_variation_modes.png',dpi=180)
    plt.close(fig)
