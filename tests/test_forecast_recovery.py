import numpy as np
import pytest

pytest.importorskip("scipy")

from policy_value_isomorph.forecast_policy import conditional_mean, series, train_forecaster
from policy_value_isomorph.forecast_recovery import fit_models


def test_expected_squared_error_and_twice_fitting_same_seed():
    source = train_forecaster(44)
    histories, _ = series(np.random.default_rng(100), 2)
    mu = conditional_mean(histories)
    candidate = np.zeros_like(mu)
    # Equal two-point noise has the same first and second moments as the normal process.
    exact = ((candidate - (mu - 0.55)) ** 2 + (candidate - (mu + 0.55)) ** 2) / 2
    np.testing.assert_allclose(exact, (candidate - mu) ** 2 + 0.55**2)
    a, b = (fit_models(source, 56, 71) for _ in range(2))
    for name in a:
        np.testing.assert_array_equal(a[name].center(histories), b[name].center(histories))
    assert a["sample_copy"].width > 0 and a["outcome"].width > 0
