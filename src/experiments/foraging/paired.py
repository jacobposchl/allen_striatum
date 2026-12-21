"""Within-block comparisons with unique trial pairs and one common set of signs."""
import numpy as np


def choose(edges, blocks):
    """Greedy in increasing behavioral distance, each trial in at most one pair."""
    taken = set()
    chosen = []
    for cost, i, j, event, other in sorted(edges):
        if i in taken or j in taken:
            continue
        assert i != j and blocks[i] == blocks[j] and np.isfinite(cost+event+other)
        taken.update([i, j])
        chosen.append((cost, i, j, event, other))
    return chosen


def paired(s, tests, name, edges):
    pairs = choose(edges, tests.b)
    valid = np.zeros(len(s.t), bool)
    other = np.arange(len(s.t))
    anchors = np.full(len(s.t), np.nan)
    distance = np.full(len(s.t), np.nan)
    for cost, i, j, a, b in pairs:
        anchors[i], anchors[j] = a, b
        valid[i], other[i], distance[i] = True, j, cost
    assert np.isfinite(anchors).sum() == 2*valid.sum()
    s.t[name+'_event'] = anchors
    s.t[name+'_other_trial'] = np.where(valid, s.t.stored_trial_index.to_numpy()[other], -1)
    s.t[name+'_distance'] = distance
    tests.balance.append(dict(session=s.name, comparison=name, pairs=int(valid.sum()),
                              blocks=len(np.unique(tests.b[valid]))))

    def difference(x):
        return x-x[other]

    def hz(a, b):
        return difference(s.hz(anchors, a, b))

    return valid, anchors, difference, hz


def self_test():
    pairs = choose([(2., 0, 1, 0., 1.), (1., 2, 0, 2., 0.), (3., 1, 3, 1., 3.)], [0]*4)
    assert [(i, j) for _, i, j, _, _ in pairs] == [(2, 0), (1, 3)]
