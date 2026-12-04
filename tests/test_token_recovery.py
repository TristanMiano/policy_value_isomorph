import numpy as np
import pytest

pytest.importorskip("scipy")
from policy_value_isomorph.sequence_policy import ColorSource
from policy_value_isomorph.token_recovery import law, observations, partition, token_scores


def test_orders_survive_monotone_change_but_probability_gaps_change():
    p = law(ColorSource(17).table())
    squared = law(p**2)
    for channel in ("favorite", "pairs"):
        np.testing.assert_array_equal(
            observations(p, channel, None), observations(squared, channel, None)
        )
    assert abs(p - squared).max() > 0.01
    seed = 51
    test = partition(seed)[2]
    altered = p.copy()
    altered[test] = 0.25
    for mode in ("draws", "native", "pairs", "one_wording"):
        a, _ = token_scores(p, mode, seed, 99)
        b, _ = token_scores(altered, mode, seed, 99)
        np.testing.assert_array_equal(a, b)
