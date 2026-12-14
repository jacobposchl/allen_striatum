"""Build a compact, offline explorer of the existing DUNL shape embedding."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.neighbors import NearestNeighbors

from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.responses.dunl_shape_umap import landmarks


def build(source, reconstructions, output):
    source, output = Path(source), Path(output)
    cfg = OmegaConf.load(source/'config.yaml')
    filters = OmegaConf.to_container(OmegaConf.create(load_unit_filters()), resolve=True)
    if OmegaConf.to_container(cfg.unit_filters) != filters:
        raise ValueError('Saved model and current unit filters differ')
    units = pd.read_csv(source/'units.csv')
    if not unit_filter_mask(units, filters).all():
        raise ValueError('Saved units fail current eligibility')
    table = pd.read_csv(source/'trial_shape_coordinates.csv')
    model_hash = hashlib.sha256((source/'model.pt').read_bytes()).hexdigest()
    with np.load(reconstructions) as cache:
        if str(cache['model_sha256']) != model_hash:
            raise ValueError('Reconstruction cache and selected model differ')
        rows = table.cache_row.to_numpy()
        np.testing.assert_array_equal(cache['unit_index'][rows], table.unit_index)
        np.testing.assert_array_equal(cache['source_trial_row'][rows], table.source_trial_row)
        rates, times = cache['rates'][rows], cache['times']
    centered = rates-rates.mean(axis=1, keepdims=True)
    curves = centered/np.sqrt(np.square(centered).mean(axis=1, keepdims=True))
    assert np.isfinite(curves).all()
    contrast = curves[:, (times >= 0) & (times < 1)].mean(1)-curves[:, (times >= 2) & (times < 5)].mean(1)
    np.testing.assert_allclose(contrast, table.early_minus_late, atol=2e-5)
    xy = table[['umap_1', 'umap_2']].to_numpy()
    anchors = landmarks(xy, 320)
    distances, neighbors = NearestNeighbors(n_neighbors=100).fit(xy).kneighbors(xy[anchors])
    means = curves[neighbors].mean(axis=1)
    lower, upper = np.quantile(curves[neighbors], [.1, .9], axis=1)
    limit = float(np.quantile(abs(contrast), .98))
    color = np.rint((np.clip(contrast/limit, -1, 1)+1)*16).astype(int)
    payload = dict(
        points=np.column_stack([np.rint(xy*1000).astype(int), color]).tolist(),
        times=np.round(times, 4).tolist(),
        locations=[dict(xy=np.round(xy[index], 4).tolist(), radius=round(float(distances[i, -1]), 4),
            neurons=int(table.unit_index.iloc[neighbors[i]].nunique()),
            mean=np.rint(means[i]*1000).astype(int).tolist(),
            low=np.rint(lower[i]*1000).astype(int).tolist(),
            high=np.rint(upper[i]*1000).astype(int).tolist()) for i, index in enumerate(anchors)],
        bounds=[xy.min(0).tolist(), xy.max(0).tolist()],
        y_domain=[float(np.floor(lower.min()*2)/2), float(np.ceil(upper.max()))],
        units=int(table.unit_index.nunique()),
        provenance=dict(model_sha256=model_hash, unit_filters=filters,
            source=str(source.resolve()), neighbors=100, locations=len(anchors),
            normalization='Within-trial temporal centering and unit RMS; same geometry as unit L2 normalization',
            selection='Existing selected-eight-kernel UMAP; all 17119 plotted trials retained',
            profiles='100 nearest projected trials per sampled location; mean and 10th–90th percentiles; A–H match the static atlas'))
    template = Path(__file__).with_suffix('.html').read_text()
    fragment = template.replace('__SHAPE_DATA__', json.dumps(payload, separators=(',', ':'), allow_nan=False))
    if len(fragment.encode()) >= 1_000_000:
        raise ValueError('Explorer exceeds the inline visualization size limit')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(fragment)
    # Quantization is for display only, and must not visibly alter the curves.
    np.testing.assert_allclose(np.rint(means*1000)/1000, means, atol=.000501)
    print(f'{output}: {len(table):,} points, {len(anchors)} neighborhoods, {len(fragment.encode()):,} bytes')
