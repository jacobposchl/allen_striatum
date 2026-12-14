"""Check sign, matching, self-exclusion, ties, and discontinuous spike binning."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.embeddings.firing_rank_agreement import anchor_rank_agreement, rank_stability, spike_count_series


def test_anchor_sign_ties_and_invalid_peers():
    distance = np.array([[99., 1., 1., 2., 3.]]*5)
    correlation = -distance
    correlation[0, 0] = 1e6
    scores = anchor_rank_agreement(distance, correlation)
    assert scores.iloc[0].spearman_rho == -1
    assert scores.iloc[0].valid_peers == 4
    correlation[0, 1:] = 1
    assert anchor_rank_agreement(distance, correlation).iloc[0].status == 'constant_peer_values'
    correlation[0, 1:3] = np.nan
    assert anchor_rank_agreement(distance, correlation).iloc[0].status == 'fewer_than_three_peers'


def test_stability_matches_ids_and_handles_reversal():
    records = []
    for epoch, order in [(10, [0, 1, 2, 3]), (20, [3, 0, 2, 1])]:
        for unit in order:
            records.append(dict(recording_id='a', source_unit_row=unit, epoch=epoch,
                                spearman_rho=unit if epoch == 10 else -unit))
    wide, matrix = rank_stability(pd.DataFrame(records), [10, 20])
    assert len(wide) == 4
    assert matrix.loc[10, 20] == -1
    assert matrix.loc[10, 10] == 1


def test_spike_bins_do_not_include_gaps_or_partial_bins():
    units = pd.DataFrame({'id': ['x'], 'source_unit_row': [0]})
    recording = SimpleNamespace(units=units, spikes=lambda _: np.array([0., .5, 1., 1.9, 2., 5., 10., 11., 12.]))
    counts = spike_count_series(recording, units, [[0., 2.5], [10., 12.]], 1.)
    np.testing.assert_array_equal(counts, [[2, 2, 1, 1]])


if __name__ == '__main__':
    test_anchor_sign_ties_and_invalid_peers()
    test_stability_matches_ids_and_handles_reversal()
    test_spike_bins_do_not_include_gaps_or_partial_bins()
    print('Passed anchor ranks, cross-epoch identity alignment, and interval binning checks.')
