from fractions import Fraction as F
import pytest

from policy_value_isomorph.lookup_agent import (
    ANSWERS,
    READS,
    LookupAgent,
    LookupHistory,
    atlas,
    available,
    best_answer,
    call_values,
    posterior,
    transition,
)


def test_observation_cost_posterior_and_counterfactuals():
    h = LookupHistory(1, 0)
    child, cost = transition(h, READS[0], (1, 0))
    assert child == transition(h, READS[0], (1, 1))[0] and cost == -F(1, 10)
    assert sum(p for w, p in posterior(child).items() if w[1]) == F(3, 4)
    assert call_values(h, best_answer)[READS[1]] == F(9, 10)
    assert call_values(h, LookupAgent().probabilities)[READS[1]] == F(4, 5)
    done, reward = transition(child, ANSWERS[0], (1, 0))
    assert reward == 1 and not available(done)
    with pytest.raises(ValueError):
        transition(child, READS[1], (1, 0))
    assert len(atlas()) == 48
