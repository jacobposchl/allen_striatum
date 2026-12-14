"""One recording, chronological train/probe/test splits, and earlier-reference pairs."""
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.recording import Recording, resolve_recording
from src.data.task import audit_trials, selected_units, spike_counts
from src.training.sampling import Sample, collate_samples, sample_population


class ForecastRecording:
    def __init__(self, cfg, recording_path=None):
        self.cfg = cfg
        self.bin_size = float(cfg.bin_size_s)
        self.context_bins = int(cfg.model.time_bins)
        self.future_bins = int(cfg.model.forecast_bins)
        if self.bin_size <= 0 or not 0 < cfg.sampling.min_unit_fraction <= 1:
            raise ValueError('Invalid bin size or population fraction')
        train, probe, gap = cfg.split.train_fraction, cfg.split.probe_fraction, cfg.split.gap_s
        if not (0 < train < 1 and 0 < probe < 1 and train + probe < 1 and gap >= 0):
            raise ValueError('Need positive train/probe/test fractions and nonnegative gap')
        path = resolve_recording(recording_path or cfg.recording, cfg.recording_root)
        with Recording(path) as recording:
            self.trials, self.info = audit_trials(recording)
            _, self.units = selected_units(recording, cfg.regions, cfg.sorting)
            if len(self.units) < 2:
                raise ValueError('Need at least two selected units')
            self.source_identity = recording.identity
            # SSL uses the continuous behavioral period; trial labels only enter evaluation.
            low = max(0, float(self.trials.start_time.min()))
            high = min(float(self.trials.stop_time.max()), self.info['opto_start_s'] - 3)
            self.origin = np.ceil(low / self.bin_size) * self.bin_size
            n_bins = int(np.floor((high - self.origin) / self.bin_size))
            edges = self.origin + np.arange(n_bins + 1) * self.bin_size
            self.counts = spike_counts(recording, self.units, edges)
        n_blocks = int(cfg.split.get('blocks', 1))
        if n_blocks < 1:
            raise ValueError('Need at least one temporal block')
        half_gap = int(np.ceil(gap / self.bin_size / 2))
        boundaries = np.linspace(0, n_bins, n_blocks + 1).astype(int)
        rows = []
        for block, (low, high) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            first, second = low + int((high - low) * train), low + int((high - low) * (train + probe))
            # Guard the test-to-train boundary between successive blocks as well.
            bounds = ((low + (half_gap if block else 0), first - half_gap),
                      (first + half_gap, second - half_gap),
                      (second + half_gap, high - (half_gap if block < n_blocks - 1 else 0)))
            for partition, (a, b) in zip(('train', 'probe', 'test'), bounds):
                if b - a < 3 * self.context_bins + self.future_bins:
                    raise ValueError('Recording is too short for the requested temporal blocks')
                rows.append(dict(partition=partition, block=block, start_bin=a, stop_bin=b,
                                 start_s=self.origin + a * self.bin_size, stop_s=self.origin + b * self.bin_size))
        self.partitions = pd.DataFrame(rows)
        self.domains = {name: group[['start_bin', 'stop_bin']].to_numpy(int)
                        for name, group in self.partitions.groupby('partition')}
        train_domains = self.domains['train']
        self.train_mean = (sum(self.counts[:, a:b].sum(1, dtype=np.float64) for a, b in train_domains)
                           / sum(b - a for a, b in train_domains)).astype(np.float32)

    def training_pairs(self, rng):
        pairs = []
        for low, high in self.domains['train']:
            offset = int(rng.integers(self.context_bins))
            starts = np.arange(low + offset, high - self.context_bins - self.future_bins + 1,
                               self.context_bins)
            for current in starts:
                eligible = [(a, min(b - self.context_bins, current - self.context_bins))
                            for a, b in self.domains['train']
                            if a + self.context_bins <= current and b - a >= self.context_bins]
                if not eligible:
                    continue
                a, b = eligible[int(rng.integers(len(eligible)))]
                pairs.append((int(rng.integers(a, b + 1)), int(current)))
        rng.shuffle(pairs)
        return pairs

    def batch(self, pairs, rng, device):
        samples, futures = [], []
        for reference, current in pairs:
            domains = self.domains['train']
            valid_reference = any(a <= reference and reference + self.context_bins <= b for a, b in domains)
            valid_target = any(a <= current and current + self.context_bins + self.future_bins <= b for a, b in domains)
            if not (valid_reference and valid_target and reference + self.context_bins <= current):
                raise ValueError('Training pair crosses a temporal boundary')
            a = sample_population(len(self.units), self.cfg.sampling.min_unit_fraction, rng)
            b = sample_population(len(self.units), self.cfg.sampling.min_unit_fraction, rng)
            if not np.intersect1d(a, b).size:
                b[0] = a[0]
            anchors, rows_a, rows_b = np.intersect1d(a, b, return_indices=True)
            samples.append(Sample(self.counts[a, reference:reference + self.context_bins],
                                  self.counts[b, current:current + self.context_bins],
                                  a, b, anchors, rows_a, rows_b,
                                  np.array([reference, current])))
            end = current + self.context_bins
            futures.append(self.counts[anchors, end:end + self.future_bins])
        batch = {k: torch.as_tensor(v, device=device) for k, v in asdict(collate_samples(samples)).items()
                 if v is not None}
        targets = np.zeros((*batch['anchor_mask'].shape, self.future_bins), dtype=np.float32)
        for i, values in enumerate(futures):
            targets[i, :len(values)] = values
        batch['future'] = torch.as_tensor(targets, device=device)
        return batch

    def windows(self, ends, device):
        return torch.as_tensor(np.stack([self.counts[:, end - self.context_bins:end]
                                         for end in ends]), dtype=torch.float32, device=device)

    def choice_windows(self, offsets):
        """A trial uses one partition for its entire set of context/target windows."""
        rows = []
        for trial in self.trials.loc[self.trials.usable & self.trials.animal_response.isin([0, 1])].itertuples():
            ends = np.floor((trial.choice_time + np.asarray(offsets) - self.origin) / self.bin_size).astype(int)
            for partition in ('probe', 'test'):
                if any(ends.min() - self.context_bins >= low and ends.max() + self.future_bins <= high
                       for low, high in self.domains[partition]):
                    for offset, end in zip(offsets, ends):
                        rows.append(dict(trial_id=trial.id, trial_index=trial.stored_trial_index,
                                         partition=partition, offset_s=offset, end_bin=end,
                                         end_s=self.origin + end * self.bin_size,
                                         choice=int(trial.animal_response), rewarded=int(trial.rewarded),
                                         cue_time=trial.goCue_start_time, choice_time=trial.choice_time,
                                         previous_left=trial.previous_left, previous_right=trial.previous_right,
                                         previous_reward=trial.previous_reward))
        frame = pd.DataFrame(rows)
        if frame.empty or set(frame.partition) != {'probe', 'test'}:
            raise ValueError('No eligible choice windows in both held-out partitions')
        for _, group in frame.groupby(['partition', 'offset_s']):
            if group.choice.nunique() != 2:
                raise ValueError('Both choices are required in each evaluation segment')
        return frame


def load_recordings(cfg):
    """Inventory every source; include only usable, anatomically selected recordings."""
    paths = ([resolve_recording(cfg.recording, cfg.recording_root)] if cfg.get('recording')
             else sorted(Path(cfg.recording_root).expanduser().glob('*.h5')))
    if not paths:
        raise FileNotFoundError(f'No recordings in {cfg.recording_root}')
    records, inventory = {}, []
    for path in paths:
        with Recording(path) as source:
            info = source.info
            _, units = selected_units(source, cfg.regions, cfg.sorting)
            anatomy = source.units.ccf_acronym.notna() & ~source.units.ccf_acronym.isin(['', 'unknown', 'Unassigned'])
            row = dict(recording_id=info['id'], animal=info['animal'], session=info['session'],
                       recording=info['recording'], path=str(path), selected_units=len(units),
                       n_sua=int(units.decoder_label.eq('sua').sum()),
                       n_mua=int(units.decoder_label.eq('mua').sum()),
                       anatomy_available=bool(anatomy.any()), trials_available=source.availability['trials'])
            if info['session'][:10] in cfg.get('exclude_session_dates', []):
                row.update(status='excluded', reason='explicit_session_exclusion')
            elif len(units) < 2:
                row.update(status='excluded', reason='no_selected_units' if anatomy.any() else 'missing_anatomy_or_units')
            elif not source.availability['trials']:
                row.update(status='excluded', reason='trial_labels_unavailable')
            else:
                row.update(status='included', reason='')
        if row['status'] == 'included':
            # Unexpected data errors are fatal; never silently drop an otherwise eligible session.
            data = ForecastRecording(cfg, path)
            records[info['id']] = data
            row['source_identity'] = data.source_identity
        inventory.append(row)
    inventory = pd.DataFrame(inventory)
    if not records:
        raise ValueError('No eligible recordings after session/anatomy/quality selection')
    return records, inventory


def recording_identity(records):
    return {key: dict(source_identity=data.source_identity,
                      source_unit_rows=data.units.source_unit_row.to_list())
            for key, data in records.items()}
