"""Port-specific lick counts within saved bout boundaries, on fixed UMAP positions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.recording import Recording


def run(source):
    trials=pd.read_csv(source.parent/'recordings/2024-12-10/trials.csv')
    inventory=pd.read_csv(source.parent/'recordings.csv').set_index('session').loc['2024-12-10']
    onset,offset=trials.onset_s.to_numpy(),trials.offset_s.to_numpy()
    tolerance=1e-7  # Include boundary contacts despite CSV floating-point round-tripping.
    with Recording(inventory.source_path) as recording:
        if recording.identity!=inventory.source_identity:
            raise ValueError('Raw recording identity differs from the model source.')
        origin=float(recording.info['origin_s'])
        for side in ['left','right']:
            contacts=np.sort(recording.events(side+'_lick')-origin)
            trials[side+'_lick_count']=np.searchsorted(contacts,offset+tolerance,side='right')-np.searchsorted(contacts,onset-tolerance)
    total=trials.left_lick_count+trials.right_lick_count
    if (total<=0).any():
        raise ValueError('A saved bout contains no lick contacts.')
    previous=pd.read_csv(source/'cp_bout_counts/neuron_trial_counts.csv',usecols=['stored_trial_index','licks_during_bout'])
    previous=previous.drop_duplicates().set_index('stored_trial_index').loc[trials.stored_trial_index]
    np.testing.assert_array_equal(total,previous.licks_during_bout)
    trials['left_lick_fraction']=trials.left_lick_count/total
    trials['right_lick_fraction']=trials.right_lick_count/total
    np.testing.assert_allclose(trials.left_lick_fraction+trials.right_lick_fraction,1)
    points=pd.read_csv(source/'joint_coordinates.csv')
    points=points[points.region.eq('CP')].copy()
    columns=['stored_trial_index','condition','left_lick_count','right_lick_count','left_lick_fraction','right_lick_fraction']
    metadata=trials[columns].copy()
    np.testing.assert_array_equal(points.condition,points.stored_trial_index.map(metadata.set_index('stored_trial_index').condition))
    points=points.merge(metadata.drop(columns='condition'),on='stored_trial_index',validate='many_to_one')
    if points.left_lick_fraction.isna().any() or points.duplicated(['stored_trial_index','unit_id']).any():
        raise ValueError('Invalid UMAP/trial alignment.')
    output=source/'cp_lick_port_fraction'
    output.mkdir(exist_ok=True)
    metadata.to_csv(output/'trial_lick_port_fractions.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(14,7.5),sharex=True,sharey=True)
    for ax,choice in zip(axes,['Left','Right']):
        selected=points[points.choice.eq(choice)].sample(frac=1,random_state=42)
        artist=ax.scatter(selected.umap_1,selected.umap_2,c=selected.left_lick_fraction,
            cmap='coolwarm',vmin=0,vmax=1,s=1.6,linewidths=0,rasterized=True)
        ax.set(title=f'{choice} choice',xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[])
        ax.title.set_fontsize(16)
        ax.spines[['top','right']].set_visible(False)
    for coordinate,setter in [('umap_1','set_xlim'),('umap_2','set_ylim')]:
        low,high=points[coordinate].min(),points[coordinate].max()
        padding=.04*(high-low)
        getattr(axes[0],setter)(low-padding,high+padding)
    fig.subplots_adjust(left=.045,right=.99,bottom=.22,top=.78,wspace=.12)
    color_axis=fig.add_axes([.25,.10,.50,.025])
    bar=fig.colorbar(artist,cax=color_axis,orientation='horizontal',ticks=[0,.25,.5,.75,1])
    bar.ax.set_xticklabels(['0 · All right','0.25','0.5 · Equal','0.75','1 · All left'])
    bar.set_label('Left-port licks / total bout licks',fontsize=12)
    fig.suptitle('December 10 · CP joint representation\nLick-port fraction within the bout',fontsize=18,y=.97)
    fig.text(.5,.855,'1 dot = 1 neuron in 1 trial · Includes the first and last lick',ha='center',fontsize=12)
    path=output/'left_right_lick_port_fraction_umap.png'
    fig.savefig(path,dpi=220);plt.close(fig)
    metadata['choice']=np.where(metadata.condition.str.startswith('left'),'Left','Right')
    metadata['mixed_ports']=(metadata.left_lick_count>0)&(metadata.right_lick_count>0)
    print(metadata.groupby('choice').agg(trials=('condition','size'),mixed_bouts=('mixed_ports','sum'),
        mean_left_fraction=('left_lick_fraction','mean'),min_left_fraction=('left_lick_fraction','min'),
        max_left_fraction=('left_lick_fraction','max')).to_string())
    print(path.resolve())
