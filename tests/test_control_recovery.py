import numpy as np
import pytest

pytest.importorskip("scipy")

from policy_value_isomorph.control_recovery import (
    distance_scores,
    fit,
    menu_bounds,
    menu_choice,
    physical_scores,
)
from policy_value_isomorph.pendulum import advance, play, starts, train_source


def test_rank_information_and_action_curvature_and_return_reference():
    rng = np.random.default_rng(45)
    centers = rng.uniform(-2, 2, 10)
    menus = rng.uniform(-2, 2, (10, 4, 6))
    lo, hi = menu_bounds(menus, centers)
    assert np.all((lo <= centers) & (centers <= hi))
    assert (
        menu_choice(distance_scores(np.array([0.0]), np.array([-1.0, 1.0])), np.array([-1.0, 1.0]))
        == -1
    )
    source = train_source(rng, False)
    states = starts(rng, 12)
    grid = np.array([-0.25, 0, 0.25])
    scores = fit(source, 121, 122)
    for name in ("query", "local", "menu", "return"):
        z = scores.score(name, states, grid)
        assert z.shape == (12, 3)
        if name != "return":
            np.testing.assert_allclose(np.diff(z, n=2) / 0.25**2, -2)
    direct, reward = advance(states, np.zeros(12))
    np.testing.assert_allclose(
        physical_scores(source, states, grid)[:, 1], reward + play(direct, source.center, 11)
    )
