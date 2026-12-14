"""Observed lick-bout boundaries on the recording's original source clock."""
import numpy as np


class LickBoutEvents:
    """Detect both-spout bouts before cropping, with observed silence at boundaries."""

    def __init__(self, recording, gap_s):
        if not np.isfinite(gap_s) or gap_s <= 0:
            raise ValueError('bout_gap_s must be finite and positive')
        missing = [side for side in ('left_lick', 'right_lick') if not recording.has_events(side)]
        if missing:
            raise ValueError(f'Bout inputs require available lick streams: missing {missing}')
        bounds = recording.intervals('behavior')
        self.eligible_intervals = np.asarray(
            [[low + gap_s, high - gap_s] for low, high in bounds if high - low > 2 * gap_s],
            dtype=float,
        ).reshape(-1, 2)
        contacts = np.unique(np.r_[recording.events('left_lick'), recording.events('right_lick')])
        onsets, offsets = [], []
        for low, high in bounds:
            values = contacts[(contacts >= low) & (contacts < high)]
            if not len(values):
                continue
            starts = np.flatnonzero(np.r_[True, np.diff(values) > gap_s])
            ends = np.r_[starts[1:] - 1, len(values) - 1]
            # Unknown activity outside observed behavior must not create a boundary.
            onsets.extend(values[starts][values[starts] >= low + gap_s])
            offsets.extend(values[ends][values[ends] <= high - gap_s])
        self.onsets = np.asarray(onsets, dtype=float)
        self.offsets = np.asarray(offsets, dtype=float)

    def window(self, start, duration, bin_size):
        """Return binary [onset/offset, time] channels over [start, start+duration)."""
        if not np.isfinite([start, duration, bin_size]).all() or min(duration, bin_size) <= 0:
            raise ValueError('Bout input window and bin size must be finite and positive')
        n_bins = round(duration / bin_size)
        if not n_bins or abs(n_bins * bin_size - duration) > 1e-9:
            raise ValueError('Bout window duration must be a multiple of bin_size')
        if not np.any((start >= self.eligible_intervals[:, 0]) &
                      (start + duration <= self.eligible_intervals[:, 1])):
            raise ValueError('Bout window extends beyond observed behavior and its silence margins')
        channels = np.zeros((2, n_bins), dtype=np.float32)
        for row, times in enumerate((self.onsets, self.offsets)):
            lower, upper = np.searchsorted(times, [start, start + duration], side='left')
            bins = np.floor((times[lower:upper] - start) / bin_size).astype(np.int64)
            channels[row, np.clip(bins, 0, n_bins - 1)] = 1
        return channels
