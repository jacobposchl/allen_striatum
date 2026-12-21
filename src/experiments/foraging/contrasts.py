"""Recording-specific linear contrasts, with shared block multipliers for simultaneous units."""
from itertools import product

import numpy as np
import pandas as pd


def score(y, target, nuisance):
    """Restricted residuals times residualized regressor, scaled to sum to the OLS effect."""
    if target is None:  # Within-trial paired contrast, optionally adjusted for a covariate difference.
        x = np.ones(len(y))
        z = nuisance
    else:
        x = target
        z = np.column_stack([np.ones(len(y)), nuisance])
        if min(np.count_nonzero(x == 0), np.count_nonzero(x == 1)) < 5:
            return None
    if len(y) < max(20, 2*z.shape[1] + 4):
        return None
    yz = np.column_stack([x, y])
    if z.shape[1]:
        yz = yz - z @ np.linalg.lstsq(z, yz, rcond=1e-9)[0]
    resid = yz[:, 0]
    norm = resid @ resid
    if norm < 1.5 or (resid**2).max() / norm > .25:
        return None
    return yz[:, 1:] * (resid / norm)[:, None]


def aggregate(a):
    # Each column after the first is a synchronized draw from a conditional null.
    return np.mean(np.stack(a), axis=0)


def evaluate(draws, two_sided):
    observed, null = draws[0], draws[1:]
    if two_sided:
        null, target = abs(null), abs(observed)
    else:
        target = observed
    return (np.count_nonzero(null >= target - 1e-12) + 1) / (len(null) + 1)


def mouse_p(values):
    observed = abs(np.mean(values))
    return np.mean([abs(np.mean(values * signs)) >= observed - 1e-12
                    for signs in product([-1, 1], repeat=len(values))])


def unit_groups(u):
    cp, acb = u.region.eq('CP').to_numpy(), u.region.eq('ACB').to_numpy()
    stable = (u.drift_ptp.le(u.drift_ptp.median()) & u.rate_change.le(.5)).to_numpy()
    sua = u.sorting.eq('sua').to_numpy()
    for region, mask in [('all', cp | acb), ('CP', cp), ('ACB', acb)]:
        for label, subset in [('', mask), ('_SUA', mask & sua), ('_stable', mask & stable)]:
            if subset.sum() >= 3:
                yield region+label, subset.astype(float) / subset.sum()
    if min(cp.sum(), acb.sum()) >= 3:
        yield 'ACB_minus_CP', acb/acb.sum() - cp/cp.sum()


class Contrasts:
    def __init__(self, seed, block, repeats):
        self.rng = np.random.default_rng(seed)
        self.block = block
        self.repeats = repeats
        self.draws = {}
        self.audit, self.units, self.recordings = [], [], []

    def start(self, session):
        self.s = session
        self.b = session.t.stored_trial_index.to_numpy() // self.block
        self.sign = self.rng.choice([-1., 1.], (self.repeats+1, self.b.max()+1))
        self.sign[0] = 1.
        self.groups = list(unit_groups(session.units))

    def test(self, name, y, keep, target=None, adjust=(), purge=0, pair_sides=None):
        """Split by original trial blocks, never renumber after filtering."""
        s = self.s
        z = np.column_stack(adjust).astype(float) if len(adjust) else np.empty((len(y), 0))
        use = np.asarray(keep, bool) & np.isfinite(y).all(axis=1) & np.isfinite(z).all(axis=1)
        if target is not None:
            target = np.asarray(target, float)
            use &= np.isfinite(target)
        blocks = self.b
        s.t['used_'+name] = use
        meta = dict(test=name, mouse=s.mouse, session=s.name, trials=int(use.sum()),
                    blocks=len(np.unique(blocks[use])), covariates=z.shape[1])
        if target is not None:
            meta.update(n0=int((target[use] == 0).sum()), n1=int((target[use] == 1).sum()))
        entry = dict(**meta, status='insufficient')
        self.audit.append(entry)
        if meta['blocks'] < 6:
            return
        if target is not None:
            if min(meta['n0'], meta['n1']) < 10:
                return
            if min(len(np.unique(blocks[use & (target == k)])) for k in (0, 1)) < 3:
                return

        def estimate(mask):
            if len(np.unique(blocks[mask])) < 3:
                return None
            w = score(y[mask], None if target is None else target[mask], z[mask])
            if w is None:
                return None
            grouped = np.zeros((self.sign.shape[1], y.shape[1]))
            np.add.at(grouped, blocks[mask], w)
            return self.sign @ grouped

        full = estimate(use)
        if full is None:
            return
        entry['status'] = 'signed'
        # Leave first history rows of each block out of the split comparison.
        eligible = use & (s.t.stored_trial_index.to_numpy() % self.block >= purge)
        halves = [estimate(eligible & (blocks % 2 == k)) for k in (0, 1)]
        if pair_sides is not None:
            # Both transfer directions use disjoint blocks and different future sides.
            cross = [[estimate(eligible & (blocks % 2 == k) & (pair_sides == side))
                      for k in (0, 1)] for side in (0, 1)]
        frame = s.units[['global_unit_id']].copy()
        frame['test'], frame['effect'] = name, full[0]
        frame['scale'] = 'fraction' if name == 'normalized' else 'Hz'
        stats = {'signed_hz': full}
        if all(h is not None for h in halves):
            entry['status'] = 'split'
            a, b = halves
            frame['even'], frame['odd'] = a[0], b[0]
            stats['product_hz2'] = a*b
            stats['aligned_hz'] = (np.sign(a)*b + np.sign(b)*a)/2
        if pair_sides is not None and all(x is not None for row in cross for x in row):
            stats['transfer_hz2'] = (cross[0][0]*cross[1][1] + cross[0][1]*cross[1][0])/2
        self.units.append(frame)
        if name == 'normalized':
            stats = {key.replace('hz', 'fraction'): val for key, val in stats.items()}
        for group, weights in self.groups:
            row = dict(**meta, group=group, units=int(np.count_nonzero(weights)))
            for metric, values in stats.items():
                v = values @ weights
                row[metric] = v[0]
                key = name, group, metric
                self.draws.setdefault(key, {}).setdefault(s.mouse, []).append(v)
            self.recordings.append(row)

    def summarize(self):
        mice, summary = [], []
        for (name, group, metric), samples in self.draws.items():
            animals = {m: aggregate(vals) for m, vals in samples.items()}
            avg = aggregate(list(animals.values()))
            obs = np.array([x[0] for x in animals.values()])
            two = metric.startswith('signed_') or group == 'ACB_minus_CP'
            for m, v in animals.items():
                mice.append(dict(test=name, group=group, metric=metric, mouse=m, effect=v[0],
                                 sessions=len(samples[m]), block_p=evaluate(v, two)))
            loo = [(obs.sum()-x)/(len(obs)-1) for x in obs] if len(obs)>1 else [np.nan]
            summary.append(dict(test=name, group=group, metric=metric, effect=avg[0], mice=len(obs),
                                sessions=sum(map(len, samples.values())), block_p=evaluate(avg, two),
                                mouse_sign_p=mouse_p(obs), loo_min=min(loo), loo_max=max(loo)))
        return dict(eligibility=pd.DataFrame(self.audit), coefficients=pd.concat(self.units),
                    recordings=pd.DataFrame(self.recordings), mice=pd.DataFrame(mice),
                    summary=pd.DataFrame(summary))
