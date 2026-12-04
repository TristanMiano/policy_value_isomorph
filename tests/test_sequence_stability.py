import numpy as np
import pytest

pytest.importorskip("scipy")
from policy_value_isomorph.sequence_stability import variance_parts


def test_crossed_variance_identity_and_pure_menu_effect():
    rng = np.random.default_rng(13)
    arr = rng.normal(size=(2, 2, 7, 16))
    parts = variance_parts(arr)
    assert sum(parts[k] for k in ("menu_main", "fit_main", "interaction")) == pytest.approx(
        parts["total"]
    )
    parts = variance_parts(np.repeat(arr[:, :1], 2, axis=1))
    assert parts["fit_main"] == pytest.approx(0)
    assert parts["menu_main"] == pytest.approx(parts["total"])
