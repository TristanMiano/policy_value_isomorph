import numpy as np
import pytest

pytest.importorskip("scipy")
from policy_value_isomorph.lookup_agent import LookupHistory, available
from policy_value_isomorph.sequence_sampling import agent_panel, decode, trajectory_law


def test_removal_precedes_maximum_and_agent_outcomes_are_normalized():
    scores = np.array([1.0, 3.0, 1.0])
    assert np.array_equal(decode(scores, [7, 5, 2], 0, [0, 2]), [0, 0, 1])
    h = LookupHistory(1, 0)

    def uniform(x):
        return np.ones(len(available(x))) / len(available(x))

    assert sum(trajectory_law(h, uniform).values()) == pytest.approx(1.0)
    rows = agent_panel()["rows"]
    best = next(r for r in rows if r["method"] == "utility" and r["temperature"] == 0)
    assert best["correct"] == pytest.approx(1.0) and best["task_points"] == pytest.approx(0.9)
    assert best["reads"] == pytest.approx(1.0)
