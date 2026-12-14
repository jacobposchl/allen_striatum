"""Probe-local site geometry and unit-derived anatomical annotations."""
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording,table


def collect(cfg):
    site_tables=[];unit_tables=[];recordings=[]
    for path in sorted(Path(cfg.recording_root).glob('*.h5')):
        with Recording(path) as rec:
            if not len(rec.units):
                continue
            units=rec.units
            units=units[units.decoder_label.isin(['sua','mua'])].copy()
            group=rec.file['electrodes']
            sites=table(group,len(group['source_id']))
            sites['channel']=pd.to_numeric(sites.channel_name.str.extract(r'^(?:AP|CH)(\d+)$',expand=False),errors='coerce')
            sites=sites[sites.channel.notna()].copy()
            sites=sites.sort_values(['device_name','rel_y','channel']).reset_index(drop=True)
            if not np.isfinite(sites[['rel_x','rel_y']]).all().all() or sites.duplicated(['device_name','channel']).any():
                raise ValueError(f'Invalid site geometry: {path.name}')
            sites['tip_site_rank']=sites.groupby('device_name').cumcount()+1
            sites['selected_150']=sites.tip_site_rank<=cfg.tip_sites
            mapping=units.merge(sites[['device_name','channel','tip_site_rank','rel_y']],
                                left_on=['device_name','resolved_peak_channel'],right_on=['device_name','channel'],
                                suffixes=('','_site'),validate='many_to_one',how='left')
            assert mapping.channel.notna().all()
            np.testing.assert_array_equal(mapping.tip_site_rank,mapping.tip_site_rank_site)
            mapping['region_class']=np.where(mapping.ccf_acronym.isin(['CP','ACB']),mapping.ccf_acronym,
                                      np.where(mapping.ccf_acronym.notna() & ~mapping.ccf_acronym.astype(str).str.lower().isin(['','unknown','unassigned','none','nan']), 'Other','Unknown'))
            for device,part in sites.groupby('device_name',sort=False):
                part=part.copy()
                key=path.stem+'::'+device
                local=mapping[mapping.device_name.eq(device)].copy()
                annotations=local.groupby('channel')
                part['region_class']='Unknown';part['region_labels']='';part['mapped_units']=0
                part['CP_units']=0;part['ACB_units']=0;part['Other_units']=0
                for i,site in part.iterrows():
                    if site.channel not in annotations.groups:
                        continue
                    members=annotations.get_group(site.channel)
                    known=members[members.region_class.ne('Unknown')]
                    labels=sorted(known.region_class.unique())
                    part.loc[i,'region_class']=labels[0] if len(labels)==1 else ('Mixed' if len(labels)>1 else 'Unknown')
                    part.loc[i,'region_labels']=';'.join(sorted(known.ccf_acronym.unique()))
                    part.loc[i,'mapped_units']=len(members)
                    for name in ['CP','ACB','Other']:
                        part.loc[i,name+'_units']=int(members.region_class.eq(name).sum())
                for frame in [part,local]:
                    frame['probe_recording_key']=key
                    frame['session_date']=rec.info['session'][:10]
                    frame['recording']=rec.info['recording']
                    frame['animal']=str(rec.info['animal'])
                selected=part[part.selected_150]
                local['selected_150']=local.tip_site_rank<=cfg.tip_sites
                tip=local[local.selected_150]
                recordings.append(dict(probe_recording_key=key,animal=str(rec.info['animal']),
                    session_date=rec.info['session'][:10],recording=rec.info['recording'],device=device,
                    sites=len(part),selected_sites=len(selected),min_y_um=part.rel_y.min(),max_y_um=part.rel_y.max(),
                    selected_min_y_um=selected.rel_y.min(),selected_max_y_um=selected.rel_y.max(),
                    nonnoise_units=len(local),selected_units=len(tip),
                    has_ccf=local.region_class.ne('Unknown').any(),
                    selected_CP_units=int(tip.region_class.eq('CP').sum()),
                    selected_ACB_units=int(tip.region_class.eq('ACB').sum()),
                    selected_other_units=int(tip.region_class.eq('Other').sum()),
                    selected_unknown_units=int(tip.region_class.eq('Unknown').sum()),
                    selected_other_regions=';'.join(sorted(tip.loc[tip.region_class.eq('Other'),'ccf_acronym'].unique()))))
                site_tables.append(part);unit_tables.append(local)
    return pd.concat(site_tables,ignore_index=True),pd.concat(unit_tables,ignore_index=True),pd.DataFrame(recordings)


def plot(cfg,sites,units,records,annotated_only=False):
    records=records[records.has_ccf].copy() if annotated_only else records.copy()
    records=records.sort_values(['animal','session_date','recording','device']).reset_index(drop=True)
    palette={'CP':'#d39a16','ACB':'#276eac','Other':'#4d565e','Mixed':'#a6509c','Unknown':'#cbd0d5'}
    fig,ax=plt.subplots(figsize=(11,8) if annotated_only else (20,10))
    for col,row in enumerate(records.itertuples()):
        part=sites[sites.probe_recording_key.eq(row.probe_recording_key)]
        width=.34 if annotated_only else .28
        x=col+(part.rel_x-part.rel_x.mean())/max(float(part.rel_x.max()-part.rel_x.min()),1)*width
        # Shading denotes the proposed positional selection, never a region label.
        bottom=row.selected_min_y_um/1000-.01
        height=(row.selected_max_y_um-row.selected_min_y_um)/1000+.02
        ax.add_patch(Rectangle((col-.37,bottom),.74,height,facecolor='#f3dba2',edgecolor='#b78a33',alpha=.35,lw=.7,zorder=0))
        ax.plot([col,col],[row.min_y_um/1000,row.max_y_um/1000],color='#e0e3e6',lw=1,zorder=0)
        for label in ['Unknown','Other','CP','ACB','Mixed']:
            mask=part.region_class.eq(label)
            ax.scatter(x[mask],part.loc[mask,'rel_y']/1000,c=palette[label],s=11 if annotated_only else 4,
                       marker='s',linewidths=0,zorder=2 if label=='Unknown' else 3)
        ax.hlines(row.selected_max_y_um/1000+.01,col-.37,col+.37,color='#a17422',lw=1.2)
        if annotated_only:
            for category in ['CP','ACB']:
                labeled=part[part.region_class.eq(category)]
                if len(labeled):
                    ax.text(col+.23,labeled.rel_y.median()/1000,category,color=palette[category],fontsize=10,va='center')
            ax.text(col,4.07,f'{row.selected_CP_units+row.selected_ACB_units}/{row.selected_units}\nCP/ACB units in selection',ha='center',fontsize=8)
    labels=[]
    for row in records.itertuples():
        short=re.sub(r'experiment(\d+)_recording(\d+)',r'E\1R\2',row.recording)
        labels.append(row.session_date+'\n'+short+(' · CCF' if row.has_ccf and not annotated_only else ''))
    ax.set(xticks=np.arange(len(records)),xticklabels=labels,xlim=(-.65,len(records)-.35),
           ylim=(-.16,4.45 if annotated_only else 8.18),
           ylabel='Stored position along probe (mm; 0 is the probe-local origin)')
    ax.tick_params(axis='x',labelrotation=0 if annotated_only else 90,labelsize=9 if annotated_only else 8)
    ax.yaxis.grid(True,alpha=.18);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    if not annotated_only:
        for animal,part in records.groupby('animal',sort=False):
            lo,hi=part.index.min(),part.index.max()
            ax.plot([lo-.4,hi+.4],[8.04,8.04],lw=2,color='#526271')
            ax.text((lo+hi)/2,8.09,f'Animal {animal}',ha='center',va='bottom',fontsize=10)
            if lo: ax.axvline(lo-.5,color='#e1e4e8',lw=1)
        ax.text(.01,.93,'Toward probe base ↑',transform=ax.transAxes,fontsize=9,color='#536273')
        ax.text(.01,.015,'↓ Toward probe tip',transform=ax.transAxes,fontsize=9,color='#536273')
    handles=[Line2D([],[],marker='s',linestyle='None',color=palette[k],label=v,markersize=6)
             for k,v in [('CP','CP'),('ACB','ACB'),('Other','Other annotated region'),('Mixed','Conflicting region categories'),('Unknown','No site-level region evidence')]]
    handles.append(Patch(facecolor='#f3dba2',edgecolor='#b78a33',alpha=.6,label=f'Lowest {cfg.tip_sites} recorded sites'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.91),ncol=3 if annotated_only else 6,frameon=False,fontsize=9)
    fig.suptitle('CCF check of the lowest 150 recorded sites' if annotated_only else 'Probe sites across all 23 sessions · 30 recordings with units',fontsize=18,y=.98)
    fig.subplots_adjust(left=.08 if annotated_only else .055,right=.97,top=.80 if annotated_only else .84,bottom=.23 if annotated_only else .27)
    note=('Each square is a recorded AP/CH site; LFP duplicates excluded. Region color comes from single/multi-units mapped to that site.\n'
          'Unobserved site labels are left unknown; no anatomical interpolation. Shading is a positional hypothesis, not confirmed striatum.\n')
    note+=('Numerators count CP + ACB units; denominators count all single/multi-units on the selected sites.' if annotated_only else
           'Two recordings sample an upper bank starting at 3.84 mm; April 10 has different geometry. Rank is per recorded probe, not a universal physical tip range.\n'
           'The usual 150-site range is 0–1.48 mm. Same-session recording segments are shown separately; columns do not imply separate insertions.')
    fig.text(.07 if annotated_only else .055,.045,note,fontsize=9)
    filename='annotated_probe_sites.png' if annotated_only else 'all_session_probe_sites.png'
    fig.savefig(Path(cfg.output)/filename,dpi=220);plt.close(fig)


def run(cfg):
    output=Path(cfg.output);output.mkdir(parents=True,exist_ok=True)
    sites,units,records=collect(cfg)
    sites.to_csv(output/'probe_sites.csv',index=False)
    units[['global_unit_id','probe_recording_key','animal','session_date','recording','device_name','id',
           'depth','resolved_peak_channel','tip_site_rank','rel_y','ccf_acronym','region_class','selected_150']].to_csv(output/'unit_site_annotations.csv',index=False)
    records.to_csv(output/'recording_site_summary.csv',index=False)
    plot(cfg,sites,units,records);plot(cfg,sites,units,records,annotated_only=True)
    OmegaConf.save(cfg,output/'config.yaml')
    print(f'{len(records)} probe-recording columns; {records[["animal","session_date"]].drop_duplicates().shape[0]} sessions; {len(sites)} AP/CH sites',flush=True)
    print(records[records.has_ccf][['session_date','selected_units','selected_CP_units','selected_ACB_units','selected_other_units','selected_other_regions']].to_string(index=False),flush=True)
