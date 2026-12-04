import numpy as np
import pytest

pytest.importorskip("scipy")

from policy_value_isomorph.continuous_sampling import Rule, cell_law, draw_cells, truncated_mean


def test_physical_units_reference_measure_and_quantile_order():
    mu = np.array([-1.8, 0.0, 1.8])
    edges, m, p = cell_law(mu, 0.36, Rule())
    np.testing.assert_allclose(p.sum(-1), 1.0)
    np.testing.assert_allclose(p, cell_law(mu, 0.36, Rule(unit_scale=100))[2], atol=1e-13)
    np.testing.assert_allclose(p[0], p[-1, ::-1], atol=1e-13)
    assert np.all(np.diff(draw_cells(m, p, np.array([0.01, 0.5, 0.99])), axis=1) >= 0)
    assert np.max(abs(p - cell_law(mu, 0.36, Rule(weights=False))[2])) > 0.001
    assert np.all(np.diff(truncated_mean(np.linspace(-2, 2, 51), 0.36)) > 0)
    assert (edges[0], edges[-1]) == (-2.0, 2.0)
