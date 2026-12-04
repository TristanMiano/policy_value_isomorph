import numpy as np
import pytest

pytest.importorskip("scipy")

from policy_value_isomorph.sequence_outcomes import forced_values, greedy_path
from policy_value_isomorph.token_recovery import joint


def test_likelihood_greedy_and_expected_reward_choose_different_paths():
    p = np.array(
        [[0.55, 0.45, 0, 0], [0.51, 0.49, 0, 0], [0.01, 0.99, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]
    )
    assert greedy_path(p) == 0
    assert joint(p).argmax() == 5
    rewards = np.zeros((4, 4))
    rewards[0, 1] = 1
    np.testing.assert_array_equal(forced_values(p, rewards), [0.49, 0, 0, 0])
