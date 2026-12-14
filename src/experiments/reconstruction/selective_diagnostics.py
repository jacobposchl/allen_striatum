"""Original-space neuron diagnostics for the isolated reconstruction experiment."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import pairwise_distances


def neuron_metrics(output, epoch, records):
    output = Path(output)
    arrays, frames = [], []
    for session, record in records.items():
        with np.load(output/'epochs'/f'epoch_{epoch:02d}'/f'{session}_embeddings.npz') as saved:
            arrays.append(saved['static_embeddings'])
        units = record['units']
        frames.append(pd.DataFrame(dict(session=session, animal=units.animal.astype(str),
            unit_id=units.id, firing_rate_hz=units.firing_rate, region=units.ccf_acronym)))
    values, frame = np.concatenate(arrays), pd.concat(frames, ignore_index=True)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite neuron embeddings')
    distance = pairwise_distances(values.astype(np.float64), metric='cosine')
    np.fill_diagonal(distance, np.inf)
    nearest = np.argsort(distance, axis=1)[:, :15]
    frame['knn10_distance'] = np.take_along_axis(distance, nearest[:, :10], axis=1).mean(1)
    center = values-values.mean(0)
    variance = np.linalg.svd(center, compute_uv=False)**2
    proportions = variance/variance.sum()
    row = dict(epoch=epoch, rate_knn10_spearman=spearmanr(frame.firing_rate_hz, frame.knn10_distance).statistic,
        mean_knn10_distance=frame.knn10_distance.mean(), pc1_variance=proportions[0],
        effective_rank=np.exp(-(proportions*np.log(np.maximum(proportions, 1e-30))).sum()))
    for field in ['session', 'animal']:
        labels = frame[field].to_numpy()
        row['neuron_same_'+field] = (labels[nearest] == labels[:, None]).mean()
    path = output/'neuron_geometry_history.csv'
    history = pd.read_csv(path).to_dict('records') if path.exists() else []
    pd.DataFrame(history+[row]).to_csv(path, index=False)
    frame.to_csv(output/'epochs'/f'epoch_{epoch:02d}'/'neuron_geometry.csv', index=False)
    print(f"Epoch {epoch} neuron neighbors: session={row['neuron_same_session']:.2%}, "
          f"rate-distance rho={row['rate_knn10_spearman']:.3f}, effective rank={row['effective_rank']:.2f}", flush=True)
    return row
