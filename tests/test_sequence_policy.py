from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from policy_value_isomorph.score_encoding import encode_probabilities, sample_probabilities
from policy_value_isomorph.sequence_policy import ColorSource, Prefix, VOCAB


def test_all_prefix_and_sequence_round_trips():
    source = ColorSource(91)
    base = (1, 2, 3, 4)
    for pair in product(VOCAB, repeat=2):
        for wording in (0, 1):
            root = Prefix(pair, wording)
            for prefix in [root, *(root.append(a) for a in VOCAB)]:
                law = tuple(source.probabilities(prefix).values())
                encoded = encode_probabilities(law, base, 0.75)
                assert encoded.exact_probabilities() == law
                np.testing.assert_allclose(
                    sample_probabilities(encoded.scores, base, 0.75), np.array(law, float)
                )
                assert source.action(prefix) == source.constrained(prefix, tuple(reversed(VOCAB)))
            assert sum(source.sequences(root).values()) == Fraction(1)
            assert all(
                source.sequences(root)[a, b]
                == source.probabilities(root)[a] * source.probabilities(root.append(a))[b]
                for a, b in product(VOCAB, repeat=2)
            )
    with pytest.raises(ValueError):
        source.action(Prefix((0, 2), 0, (0, 2)))
