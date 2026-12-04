from random import Random

import numpy as np
import pytest

pytest.importorskip("scipy")

from policy_value_isomorph.continuous_adapter import History
from policy_value_isomorph.pendulum import (
    advance,
    controller_adapter,
    play,
    quantile,
    teacher,
    train_source,
)


def test_physics_and_trained_and_scripted_history_interfaces():
    state = np.array([[0.0, 0.0]])
    np.testing.assert_array_equal(
        quantile(np.array([1.9, -1.9]), 0.28, np.array([0.0, 1.0])), [-2.0, 2.0]
    )
    next_state, reward = advance(state, np.array([1.0]))
    np.testing.assert_allclose(next_state, [[0.01, 0.1]])
    np.testing.assert_allclose(reward, [-0.02])
    np.testing.assert_array_equal(play(state, teacher, 40), [0.0])
    h = History(((0.2, 0.5),))
    for stochastic in (False, True):
        source = train_source(np.random.default_rng(101), stochastic)
        for adapter in (
            controller_adapter(source),
            controller_adapter(scripted_sigma=0.35 * stochastic),
        ):
            assert ("constrained" in adapter.capabilities) == (not stochastic)
            a = adapter.sample(h, Random(13))
            assert (a != adapter.action(h)) == stochastic
            assert -2 <= a[0] <= 2
            assert len(adapter.transition(h, a).observations) == 2
    with pytest.raises(ValueError):
        advance(state, np.array([2.1]))
    scripted = controller_adapter()
    assert scripted.constrained(History(((0.0, 0.0),)), ((1.0,), (-1.0,)), Random(2)) == (-1.0,)
