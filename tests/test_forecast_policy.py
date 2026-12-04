from random import Random

import numpy as np
import pytest

pytest.importorskip("scipy")

from policy_value_isomorph.forecast_policy import (
    ForecastAdapter,
    Tape,
    conditional_mean,
    menu_probabilities,
    series,
    train_forecaster,
)


def test_passive_forecast_interventions_and_history_order():
    tape = Tape((1.0, 2.0, -1.0, 0.0))
    h = tape.initial()
    left, loss = tape.reveal(h, 1.0)
    right, other = tape.reveal(h, -1.0)
    assert left.observations == right.observations and left.actions != right.actions
    assert (loss, other) == (4.0, 0.0)
    assert tape.reveal(left, 2.0)[0].observations[-1] == (-1.0, 0.0)
    history, actual = series(np.random.default_rng(1), 4)
    np.testing.assert_array_equal(history[:, 1:, 1], actual[:, :-1])
    assert conditional_mean(np.array([2.0, 1.0])) == 0.85 - 1.1
    source = train_forecaster(10)
    for stochastic in (False, True):
        adapter = ForecastAdapter(source, stochastic)
        prediction = adapter.sample(h, Random(17))
        offered = (-1.0, 0.0, 1.0)
        assert adapter.constrained(h, offered, Random(17)) == min(
            offered, key=lambda a: abs(a - prediction)
        )
        assert adapter.action(h) == source.center(np.asarray(h.observations[-1]))
    mu = source.center(history)
    options = np.stack((mu - 1, mu + 0.2), axis=-1)
    np.testing.assert_allclose(source.menu(history, options), mu + 0.2)
    probs = menu_probabilities(mu, source.width, options)
    np.testing.assert_allclose(probs.sum(-1), 1.0)
