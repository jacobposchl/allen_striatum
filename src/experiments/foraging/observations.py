"""Canonical trial order, movement support, and bounded event-window counts."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.data.intervals import intersect
from src.data.task import audit_trials, selected_units
from src.experiments.tuning.choice_bout_duration import choice_bouts


def covered(bounds, start, stop):
    ok = np.zeros(len(start), dtype=bool)
    for lo, hi in bounds:
        ok |= (start >= lo) & (stop <= hi) & (stop > start)
    return ok


def measure_speed(speed, begin, end):
    """Use measured absolute speed in cm/s. Drop gaps and unsupported edges."""
    out = np.full(len(begin), np.nan)
    if speed is None:
        return out
    times, v = speed
    for i, (a, b) in enumerate(zip(begin, end)):
        if not np.isfinite(a + b) or b <= a:
            continue
        l, r = np.searchsorted(times, [a, b])
        if r > l and np.diff(np.r_[a, times[l:r], b]).max() <= .12:
            out[i] = np.mean(np.abs(v[l:r]))
    return out


def contacts(licks, begin, end):
    return np.searchsorted(licks, end) - np.searchsorted(licks, begin)


class Session:
    def __init__(self, rec, gap):
        self.rec = rec
        self.name = rec.path.stem
        self.mouse = str(rec.info['animal'])
        self.origin = float(rec.info['origin_s'])
        self.bounds = intersect(rec.intervals('behavior'), rec._interval('spikes/domain')) - self.origin
        _, units = selected_units(rec)
        columns = ['global_unit_id', 'source_unit_row', 'id', 'ccf_acronym', 'decoder_label',
                   'ccf_ml', 'ccf_dv', 'ccf_ap', 'label', 'drift_ptp']
        self.units = units[columns].copy().rename(columns={'ccf_acronym': 'region', 'decoder_label': 'sorting'})
        u = self.units
        u['sorting'] = u.sorting.str.lower()
        u['drift_ptp'] = pd.to_numeric(u.drift_ptp)
        if not u.label.isin(['D1', 'D2', 'Unlabeled']).all():
            raise ValueError('Unexpected tag')
        if not np.isfinite(u.ccf_ml).all() or u.ccf_ml.eq(5700).any():
            raise ValueError('Unknown hemisphere')
        u['hemisphere'] = np.where(u.ccf_ml < 5700, 'Left', 'Right')
        if u.hemisphere.nunique() != 1:
            raise ValueError('Expected one recorded hemisphere per session')
        self.ipsi = int(u.hemisphere.iloc[0] == 'Right')
        self.sides = [rec.events(side+'_lick') - self.origin for side in ('left', 'right')]
        self.licks = np.sort(np.concatenate(self.sides))
        self.speed = None
        if rec.has_signal('speed', 'behavior'):
            ts, speed = rec.signal('speed', 'behavior')
            self.speed = ts - self.origin, speed.reshape(len(ts))
        t, info = audit_trials(rec)
        b = choice_bouts(rec, SimpleNamespace(bout_gap_s=gap))
        np.testing.assert_array_equal(b.stored_trial_index, t.stored_trial_index)
        if not t.animal_response.isin([0, 1, 2]).all() or not (np.diff(t.goCue_start_time) > 0).all():
            raise ValueError('Unexpected response or trial order')
        if not t.auto_train_curriculum_name.eq('Uncoupled Baiting').all():
            raise ValueError('Unexpected task')
        self.t = t = t[['stored_trial_index', 'id', 'start_time', 'stop_time', 'goCue_start_time',
                         'animal_response', 'rewarded', 'reward_probabilityL', 'reward_probabilityR',
                         'auto_waterL', 'auto_waterR', 'choice_time', 'choice_lick_status', 'usable',
                         'exclusion_reason', 'response_duration', 'outcome_time']].copy()
        t.rename(columns={'goCue_start_time': 'cue', 'choice_time': 'choice', 'animal_response': 'side',
                          'reward_probabilityL': 'pL', 'reward_probabilityR': 'pR'}, inplace=True)
        t['responded'] = t.side.isin([0, 1])
        t['rt'] = t.choice - t.cue
        t['valid'] = t.usable & (~t.responded | (t.rt.ge(0) & t.rt.le(t.response_duration + .01)))
        t['ipsi'] = t.side.eq(self.ipsi).astype(float).where(t.responded)
        t['condition'] = (2*t.ipsi + t.rewarded).where(t.responded)
        t['next_cue'] = t.cue.shift(-1, fill_value=np.inf)
        t['elapsed'] = (t.cue - self.bounds[0, 0]) / (self.bounds[-1, 1] - self.bounds[0, 0])
        t['late'] = (t.elapsed >= .5).astype(float)
        t['trial_licks'] = contacts(self.licks, t.start_time, t.stop_time)
        t['prior_valid'] = t.valid.shift(1, fill_value=False)
        t['prior_response'] = (t.valid & t.responded).shift(1, fill_value=False)
        t['prior_ipsi'] = t.ipsi.shift(1).fillna(.5).where(t.prior_valid, .5)
        t['prior_reward'] = t.rewarded.shift(1).where(t.prior_response, 0.)
        t['since_choice'] = (t.cue - t.choice.shift(1)).where(t.prior_response)
        # Construct histories before any filtering. No bridging invalid or missing responses.
        t['prior_bout'] = b.duration_s.shift(1).where(t.prior_response)
        t['bout_status'] = b.status
        t['onset'] = b.onset_s
        t['offset'] = b.offset_s
        t['duration'] = b.duration_s
        t['count'] = b.lick_count
        t['isolated'] = (t.valid & b.status.eq('included') & t.choice.sub(t.onset).abs().lt(1e-6)
                         & self.support(t.cue - .5, t.offset + max(.5, gap)))
        t['early_licks'] = contacts(self.licks, t.cue - .2, t.cue + .1)
        t['precue_licks'] = contacts(self.licks, t.cue - .5, t.cue)
        t['choice_speed'] = measure_speed(self.speed, t.choice - .2, t.choice + .2)
        t['precue_speed'] = measure_speed(self.speed, t.cue - .5, t.cue)
        t['cue_speed'] = measure_speed(self.speed, t.cue - .2, t.cue + .1)
        self.spikes = []
        rates = []
        for row in u.itertuples():
            spikes = rec.spikes(int(row.source_unit_row)) - self.origin
            if not np.isfinite(spikes).all() or (np.diff(spikes) < 0).any():
                raise ValueError('Invalid spike clock')
            self.spikes.append(spikes)
            middle = self.bounds[0, 0] + .5*(self.bounds[-1, 1]-self.bounds[0, 0])
            rates.append([sum(contacts(spikes, max(a, x), min(b, y)) for a, b in self.bounds
                              if min(b, y) > max(a, x)) /
                          sum(max(min(b, y) - max(a, x), 0.) for a, b in self.bounds)
                          for x, y in [(self.bounds[0, 0], middle), (middle, self.bounds[-1, 1])]])
        u[['early_hz', 'late_hz']] = rates
        u['rate_change'] = abs(np.log2((u.late_hz + .1) / (u.early_hz + .1)))
        self.meta = dict(file=rec.path.name, identity=rec.identity, bytes=rec.path.stat().st_size,
                         modified_ns=rec.path.stat().st_mtime_ns, bounds=self.bounds.tolist(),
                         signals=list(rec.signal_names('behavior')), opto_boundary=info['opto_boundary_source'],
                         hemisphere=u.hemisphere.iloc[0], trials=len(t), choices=int(t.responded.sum()),
                         rewards=int(t.rewarded.eq(1).sum()), valid=int(t.valid.sum()),
                         nonresponse_with_contacts=int((~t.responded & t.trial_licks.gt(0)).sum()),
                         isolated=int(t.isolated.sum()), cue_speed=int(t.cue_speed.notna().sum()),
                         units=len(u), D1=int(u.label.eq('D1').sum()), D2=int(u.label.eq('D2').sum()))

    def support(self, start, stop):
        return covered(self.bounds, np.asarray(start), np.asarray(stop)) & (stop <= self.t.next_cue)

    def hz(self, event, start, stop):
        anchor = np.asarray(event)
        result = np.stack([contacts(spikes, anchor+start, anchor+stop)
                           for spikes in self.spikes], axis=1).astype(float) / (stop-start)
        result[~covered(self.bounds, anchor+start, anchor+stop)] = np.nan
        return result
