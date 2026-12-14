"""Atlas context for recorded locations; no inferred or extrapolated probe tracks."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters


REGIONS = {'CP': (672, '#9467bd'), 'ACB': (56, '#8c564b'), 'Brain outline': (997, '#b5bac4')}
COORDINATES = ['ccf_ap', 'ccf_dv', 'ccf_ml']


def read_mesh(path):
    """Allen OBJ vertices are AP, DV, ML in micrometers; return millimeters."""
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == 'v':
            vertices.append(list(map(float, fields[1:4])))
        elif fields and fields[0] == 'f':
            indices = [int(value.split('/')[0])-1 for value in fields[1:]]
            for index in range(1, len(indices)-1):
                faces.append([indices[0], indices[index], indices[index+1]])
    vertices, faces = np.asarray(vertices)/1000, np.asarray(faces, dtype=int)
    if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError(f'Invalid atlas mesh: {path}')
    return vertices, faces


def collect(cfg):
    tables, summary = [], []
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            _, units = selected_units(recording, regions=cfg.regions, allow_missing_anatomy=True,
                                      unit_filters=cfg.unit_filters)
            finite = np.isfinite(units[COORDINATES].to_numpy(float)).all(axis=1)
            summary.append(dict(recording=path.stem, eligible=len(units),
                                plotted=int(finite.sum()), missing_ccf=int((~finite).sum())))
            units = units.loc[finite].copy()
            units['recording_file'] = path.stem
            units['session_date'] = recording.info['session'][:10]
            units['animal'] = str(recording.info['animal'])
            units['probe_recording'] = path.stem+'::'+units.device_name
            fields = ['global_unit_id', 'recording_file', 'animal', 'session_date', 'probe_recording',
                      'device_name', 'id', 'label', 'decoder_label', 'ccf_acronym',
                      *COORDINATES, 'default_qc_behavior', 'drift_ptp']
            tables.append(units[fields])
    units = pd.concat(tables, ignore_index=True)
    if units.empty or units.global_unit_id.duplicated().any():
        raise ValueError('Missing or duplicate unit coordinates')
    return units, pd.DataFrame(summary)


def plot_projections(units, meshes, colors, path):
    plt.rcParams.update({'font.size': 12})
    xlimits = []
    for dimension in [2, 0]:
        values = np.concatenate([units[COORDINATES[dimension]].to_numpy()/1000,
                                 meshes['CP'][0][:, dimension], meshes['ACB'][0][:, dimension]])
        xlimits.append((values.min()-.3, values.max()+.3))
    fig, axes = plt.subplots(1, 2, figsize=(15, 8), sharey=True,
                             gridspec_kw={'width_ratios': [high-low for low, high in xlimits]})
    rng = np.random.default_rng(0)
    draw = units.iloc[rng.permutation(len(units))]
    for ax, xlim, dimension, title, xlabel in zip(axes, xlimits, [2, 0], ['Coronal projection', 'Sagittal projection'],
                                          ['Medial–lateral CCF (mm)', 'Anterior–posterior CCF (mm)']):
        for region, fill in [('Brain outline', '#f5f6f8'), ('CP', '#e3d9ee'), ('ACB', '#dcc9bf')]:
            vertices, faces = meshes[region]
            # Opaque triangles form a projected silhouette, without repeated alpha blending.
            polygons = vertices[faces][:, :, [dimension, 1]]
            ax.add_collection(PolyCollection(polygons, facecolors=fill, edgecolors='none',
                                              antialiaseds=False, zorder=0))
        ax.scatter(draw[COORDINATES[dimension]]/1000, draw.ccf_dv/1000,
                   c=draw.recording_file.map(colors), s=10, alpha=.85, linewidths=0, zorder=2)
        ax.set(xlabel=xlabel, title=title, xlim=xlim,
               ylim=(max(units.ccf_dv.max()/1000, meshes['ACB'][0][:, 1].max())+.25,
                     max(0, units.ccf_dv.min()/1000-.25)))
        ax.set_aspect('equal')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Dorsal–ventral CCF (mm)')
    axes[0].legend(handles=[Patch(facecolor=fill, label=region) for region, fill in
                           [('CP', '#e3d9ee'), ('ACB', '#dcc9bf')]], loc='lower center',
                   ncol=2, frameon=False)
    handles = []
    for recording, group in units.groupby('recording_file', sort=True):
        row = group.iloc[0]
        handles.append(Line2D([], [], marker='o', ls='none', color=colors[recording],
                              label=f'{row.animal} · {row.session_date}'))
    fig.suptitle(f'Recorded locations within Allen CCFv3 · {len(units):,} units', fontsize=19, y=.98)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .925),
               ncol=4, frameon=False, fontsize=10)
    fig.subplots_adjust(left=.075, right=.98, bottom=.10, top=.76, wspace=.15)
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def interactive_view(units, meshes, colors, cfg, path):
    traces = []
    for name, (_, color) in REGIONS.items():
        vertices, faces = meshes[name]
        traces.append(dict(type='mesh3d', name=name, x=vertices[:, 2].tolist(),
                           y=vertices[:, 0].tolist(), z=vertices[:, 1].tolist(),
                           i=faces[:, 0].tolist(), j=faces[:, 1].tolist(), k=faces[:, 2].tolist(),
                           color=color, opacity=.14 if name != 'Brain outline' else .04,
                           visible=True if name != 'Brain outline' else 'legendonly',
                           showlegend=True, hoverinfo='skip', flatshading=False))
    for recording, group in units.groupby('recording_file', sort=True):
        row = group.iloc[0]
        name = f'{row.animal} · {row.session_date}'
        metadata = group[['id', 'ccf_acronym', 'label', 'decoder_label']].fillna('Unknown').astype(str)
        traces.append(dict(type='scatter3d', mode='markers', name=f'{name} (n={len(group)})',
                           x=(group.ccf_ml/1000).tolist(), y=(group.ccf_ap/1000).tolist(),
                           z=(group.ccf_dv/1000).tolist(), customdata=metadata.values.tolist(),
                           marker=dict(size=3, color=colors[recording], opacity=.95),
                           hovertemplate=(name+'<br>Unit %{customdata[0]} · %{customdata[3]}'
                                          '<br>%{customdata[1]} · %{customdata[2]}'
                                          '<br>ML %{x:.3f} · AP %{y:.3f} · DV %{z:.3f} mm<extra></extra>')))
    cameras = {
        'Oblique': dict(eye=dict(x=1.4, y=-1.7, z=.9), up=dict(x=0, y=0, z=1)),
        'Coronal': dict(eye=dict(x=0, y=-2.5, z=0), up=dict(x=0, y=0, z=1)),
        'Sagittal': dict(eye=dict(x=2.5, y=0, z=0), up=dict(x=0, y=0, z=1)),
        'Dorsal': dict(eye=dict(x=0, y=0, z=2.5), up=dict(x=0, y=-1, z=0)),
    }
    for camera in cameras.values():
        camera['projection'] = dict(type='orthographic')
    ranges = {}
    for dimension, axis in enumerate(['yaxis', 'zaxis', 'xaxis']):
        values = np.concatenate([units[COORDINATES[dimension]].to_numpy()/1000,
                                 meshes['CP'][0][:, dimension], meshes['ACB'][0][:, dimension]])
        ranges[axis] = [float(values.min()-.3), float(values.max()+.3)]
    ranges['zaxis'].reverse()
    scene = dict(aspectmode='data', camera=cameras['Oblique'])
    for axis, title in [('xaxis', 'ML (mm)'), ('yaxis', 'AP (mm)'), ('zaxis', 'DV (mm)')]:
        scene[axis] = dict(title=dict(text=title), range=ranges[axis],
                           backgroundcolor='white', gridcolor='#e5e7eb', zeroline=False)
    layout = dict(title=dict(text=f'Recorded locations within Allen CCFv3 · {len(units):,} units', x=.03),
                  font=dict(family='Arial, sans-serif', size=13, color='#222'),
                  margin=dict(l=20, r=20, b=20, t=110), scene=scene,
                  legend=dict(x=1.01, y=1, title=dict(text='Regions and recording sessions')),
                  updatemenus=[dict(type='buttons', direction='right', x=0, y=1.10,
                      buttons=[dict(label=name, method='relayout', args=[{'scene.camera': camera}])
                               for name, camera in cameras.items()])])
    library = resolve(cfg.plotly_cache)
    if not library.exists():
        library.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(cfg.plotly_source, timeout=45) as response:
            content = response.read()
        if b'plotly.js' not in content[:1000]:
            raise ValueError('Unexpected Plotly download')
        library.write_bytes(content)
    template = Path(__file__).with_suffix('.html').read_text()
    document = (template.replace('__PLOTLY_LIBRARY__', library.read_text())
                .replace('__TRACES__', json.dumps(traces, allow_nan=False, separators=(',', ':')))
                .replace('__LAYOUT__', json.dumps(layout, allow_nan=False)))
    path.write_text(document)


def run(cfg):
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.get('unit_filters'))})
    if cfg.atlas_version != 'annotation/ccf_2017':
        raise ValueError('This mesh cache is Allen CCF 2017')
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    units, summary = collect(cfg)
    meshes, sources = {}, []
    for name, (structure, _) in REGIONS.items():
        path = resolve(cfg.mesh_cache)/f'{structure}.obj'
        meshes[name] = read_mesh(path)
        sources.append(dict(region=name, structure_id=structure, file=str(path),
                            sha256=sha256(path.read_bytes()).hexdigest(),
                            url=('https://download.alleninstitute.org/informatics-archive/current-release/'
                                 f'mouse_ccf/{cfg.atlas_version}/structure_meshes/{structure}.obj')))
    recordings = sorted(units.recording_file.unique())
    palette = list(plt.get_cmap('tab20').colors)
    order = list(range(0, 20, 2))+list(range(1, 20, 2))
    colors = {recording: to_hex(palette[order[index % 20]]) for index, recording in enumerate(recordings)}
    plot_projections(units, meshes, colors, output/'ccf_recorded_locations.png')
    print(f'Saved atlas projections: {len(units)} units across {len(recordings)} recordings.', flush=True)
    interactive_view(units, meshes, colors, cfg, output/'ccf_recorded_locations_3d.html')
    units.to_csv(output/'unit_coordinates.csv', index=False)
    summary.to_csv(output/'session_summary.csv', index=False)
    cfg['mesh_sources'] = sources
    cfg['coordinate_order'] = 'AP, DV, ML; micrometers in source, millimeters in views'
    cfg['geometry'] = 'recorded_unit_locations_only; no fitted or extrapolated tracks'
    OmegaConf.save(cfg, output/'config.yaml')
    print(f'Saved interactive 3D view; {int(summary.missing_ccf.sum())} eligible units missing CCF.', flush=True)
