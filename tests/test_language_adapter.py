from random import Random
import numpy as np
import pytest
from policy_value_isomorph.language_adapter import LanguageAdapter


class Weights:
    def row(self, h):
        return np.array([3.0, 3.0, 0.0])


def test_access_masks_and_ties():
    choices = LanguageAdapter(Weights(), "choices")
    assert choices.action((1,)) == choices.sample((1,), Random(0)) == 0
    assert choices.constrained((1,), (1, 0)) == 0
    with pytest.raises(NotImplementedError):
        choices.probabilities((1,))
    native = LanguageAdapter(Weights(), "scores")
    assert native.probabilities((1,)).sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        native.constrained((1,), (1, 3))
