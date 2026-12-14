"""Read-only local exploration of cached joint features and exact cosine neighbors."""
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import torch

from src.experiments.reconstruction.residual_neighbor_responses import load_responses


def normalize(values, center=False):
    values = np.asarray(values, dtype=np.float32)
    if center:
        values = values - values.mean(-1, keepdims=True)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > 1e-8)


def nearest(features, anchor, eligible, k, unit_keys=None):
    """Exact cosine neighbors; exclude self, optionally retain one point per unit."""
    valid = np.asarray(eligible, dtype=bool).copy()
    valid[anchor] = False
    valid &= np.linalg.norm(features, axis=1) > 1e-8
    if np.linalg.norm(features[anchor]) <= 1e-8:
        return np.array([], dtype=int), np.array([], dtype=float)
    indices = np.flatnonzero(valid)
    scores = features[indices] @ features[anchor]
    if unit_keys is None and len(indices) > k:
        selected = np.argpartition(-scores, k - 1)[:k]
    else:
        selected = np.arange(len(indices))
    selected = selected[np.argsort(-scores[selected], kind='stable')]
    if unit_keys is not None:
        seen, chosen = set(), []
        for row in selected:
            key = unit_keys[indices[row]]
            if key not in seen:
                chosen.append(row)
                seen.add(key)
                if len(chosen) == k:
                    break
        selected = np.asarray(chosen, dtype=int)
    else:
        selected = selected[:k]
    return indices[selected], np.clip(scores[selected], -1, 1)


def response_curve(values, indices, smoothing_ms, shape, dt):
    """Average in Hz first, then optionally smooth and standardize the mean."""
    if len(indices) == 0:
        return None
    curve = values[indices].mean(0)
    if smoothing_ms:
        curve = gaussian_filter1d(curve, smoothing_ms / 1000 / dt, mode='reflect')
    if shape:
        scale = curve.std()
        if scale <= 1e-8:
            return None
        curve = (curve - curve.mean()) / scale
    return curve.astype(float).tolist()


class Explorer:
    def __init__(self, cfg):
        source = Path(cfg.source)
        folder = source / 'latent_residualization'
        self.frame = pd.read_csv(folder / 'joint_coordinates.csv', dtype={'animal': str})
        with np.load(folder / 'cache/joint_residuals.npz') as cache:
            original, residual = cache['original'], cache['residual']
        if original.shape != residual.shape or len(original) != len(self.frame):
            raise ValueError('Coordinate and latent rows disagree')
        saved = torch.load(source / 'checkpoint.pt', map_location='cpu', weights_only=False)
        self.raw, self.predicted, self.times, self.dt = load_responses(source, self.frame, original, saved)
        self.features = {'original': normalize(original), 'residual': normalize(residual),
                         'shape': normalize(self.predicted, center=True)}
        if not all(np.isfinite(x).all() for x in [original, residual, self.raw, self.predicted]):
            raise ValueError('Nonfinite response or latent values')
        self.max_neighbors = int(cfg.max_neighbors)
        self.sessions = self.frame.session.to_numpy()
        self.unit_keys = self.frame.session + ':' + self.frame.unit_id.astype(str)
        self.unit_keys = self.unit_keys.to_numpy()
        for session, rows in self.frame.groupby('session', sort=False).indices.items():
            trials = pd.read_csv(source / 'recordings' / session / 'trials.csv')
            trial = self.frame.iloc[rows].trial_row.to_numpy()
            self.frame.loc[rows, 'recording_time_min'] = trials.onset_s.to_numpy()[trial] / 60
            self.frame.loc[rows, 'bout_duration_s'] = trials.bout_duration_s.to_numpy()[trial]
            with np.load(source / 'cache' / f'{session}.npz') as data:
                active = (data['counts'].sum(-1) > 0)
                population_hz = data['counts'].sum((1, 2)) / active.shape[1] / (self.dt * self.raw.shape[1])
                np.testing.assert_allclose(population_hz[trial], self.frame.iloc[rows].population_rate_hz, rtol=1e-6)
                self.frame.loc[rows, 'active_neurons'] = active.sum(1)[trial]
                self.frame.loc[rows, 'active_fraction'] = active.mean(1)[trial]
                self.frame.loc[rows, 'population_size'] = active.shape[1]
        columns = ['session', 'animal', 'unit_id', 'cell_type', 'region', 'trial_row',
                   'stored_trial_index', 'firing_rate_hz', 'neuron_mean_rate_hz', 'outcome',
                   'choice', 'interaction', 'population_rate_hz', 'recording_time_min',
                   'bout_duration_s', 'active_neurons', 'active_fraction', 'population_size',
                   'original_umap_1', 'original_umap_2', 'umap_1', 'umap_2']
        # Column-oriented metadata keeps the initial transfer small; no latent arrays leave Python.
        payload = {'columns': self.frame[columns].round(6).to_dict(orient='list'),
                   'count': len(self.frame), 'max_neighbors': self.max_neighbors,
                   'neurons': len(np.unique(self.unit_keys)), 'sessions': len(np.unique(self.sessions)),
                   'animals': self.frame.animal.nunique()}
        self.metadata = gzip.compress(json.dumps(payload, allow_nan=False).encode())
        self.html = Path(__file__).with_suffix('.html').read_bytes()
        output = Path(cfg.output)
        output.mkdir(parents=True, exist_ok=True)
        (output / 'index.html').write_bytes(self.html)
        (output / 'README.txt').write_text(
            'Open http://127.0.0.1:8061 while the local explorer is running.\n'
            'Restart from the project: venv/bin/python scripts/serve_joint_latent_explorer.py\n'
            'The HTML uses the local read-only API; opening index.html directly is insufficient.\n'
            'Existing sampled joint UMAP: up to 100 trials per neuron; at least 2 spikes/window.\n'
            'Original 50-epoch checkpoint; no retraining. Neighbors searched in original or residual\n'
            '256D space, or centered reconstructed response space, never 2D UMAP.\n'
            'Residuals affect search/display only; reconstruction always uses original features.\n'
            'These are fitted training trials, not an independent denoising validation.\n')

    def query(self, options):
        anchor, k = int(options.get('anchor', 0)), int(options.get('k', 10))
        space, scope = options.get('space', 'residual'), options.get('scope', 'all')
        mode = options.get('mode', 'neighbors')
        smoothing = float(options.get('smoothing', 100))
        shape = options.get('units', 'hz') == 'shape'
        if not 0 <= anchor < len(self.frame) or not 1 <= k <= self.max_neighbors:
            raise ValueError('Point or neighbor count is out of range')
        if space not in self.features or scope not in ['all', 'cross', 'same', 'other']:
            raise ValueError('Unknown neighbor space or scope')
        if mode not in ['single', 'neighbors', 'anchor_prediction'] or not 0 <= smoothing <= 500:
            raise ValueError('Invalid response mode or smoothing')
        eligible = np.ones(len(self.frame), dtype=bool)
        if scope == 'cross':
            eligible &= self.sessions != self.sessions[anchor]
        if scope == 'same':
            eligible &= self.unit_keys == self.unit_keys[anchor]
        if scope == 'other':
            eligible &= self.unit_keys != self.unit_keys[anchor]
        if options.get('condition') == 'same':
            eligible &= self.frame.interaction.to_numpy() == self.frame.interaction.iloc[anchor]
        distinct = options.get('distinct') == 'true'
        # Distinct-donor mode removes the anchor cell as well as repeated donor cells.
        if distinct:
            eligible &= self.unit_keys != self.unit_keys[anchor]
        if mode == 'single':
            neighbors, scores = np.array([], dtype=int), np.array([], dtype=float)
        else:
            neighbors, scores = nearest(self.features[space], anchor, eligible, k,
                                        self.unit_keys if distinct else None)
        observed_rows = [anchor] if mode == 'single' else neighbors
        predicted_rows = neighbors if mode == 'neighbors' else [anchor]
        raw = response_curve(self.raw, observed_rows, smoothing, shape, self.dt)
        predicted = response_curve(self.predicted, predicted_rows, smoothing, shape, self.dt)
        correlation = None
        if raw is not None and predicted is not None and np.std(raw) > 1e-8 and np.std(predicted) > 1e-8:
            correlation = float(np.corrcoef(raw, predicted)[0, 1])
        members = self.frame.iloc[neighbors][['session', 'animal', 'unit_id', 'stored_trial_index',
                                             'cell_type', 'outcome', 'choice']].copy()
        members.insert(0, 'point', neighbors)
        members['cosine_distance'] = 1 - scores
        return {'anchor': anchor, 'neighbors': neighbors.tolist(), 'times': self.times.tolist(),
                'observed': raw, 'reconstructed': predicted, 'correlation': correlation,
                'actual_k': len(neighbors), 'requested_k': k,
                'sessions': self.frame.iloc[neighbors].session.value_counts().to_dict(),
                'animals': self.frame.iloc[neighbors].animal.value_counts().to_dict(),
                'cells': len(np.unique(self.unit_keys[neighbors])),
                'members': json.loads(members.to_json(orient='records'))}


def serve(cfg, port):
    print('Loading existing joint features, responses and metadata…', flush=True)
    explorer = Explorer(cfg)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            status, compressed = 200, False
            try:
                if parsed.path in ['/', '/index.html']:
                    body, mime = explorer.html, 'text/html; charset=utf-8'
                elif parsed.path == '/api/points':
                    body, mime, compressed = explorer.metadata, 'application/json', True
                elif parsed.path == '/api/response':
                    params = {key: values[-1] for key, values in parse_qs(parsed.query).items()}
                    body = json.dumps(explorer.query(params), allow_nan=False).encode()
                    mime = 'application/json'
                else:
                    status, body, mime = 404, b'Not found', 'text/plain'
            except (ValueError, KeyError) as error:
                status, body, mime = 400, json.dumps({'error': str(error)}).encode(), 'application/json'
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if compressed:
                self.send_header('Content-Encoding', 'gzip')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Ready: http://127.0.0.1:{port} · {len(explorer.frame):,} points', flush=True)
    server.serve_forever()
