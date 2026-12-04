"""A two-token, four-symbol generator with exact conditional and complete-output laws."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import log
from random import Random

import numpy as np

TOKENS = ("amber", "blue", "jade", "rose")
VOCAB = tuple(range(len(TOKENS)))


@dataclass(frozen=True)
class Prefix:
    requested: tuple[int, int]
    wording: int = 0
    emitted: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if (
            len(self.requested) != 2
            or self.wording not in (0, 1)
            or len(self.emitted) > 2
            or any(t not in VOCAB for t in (*self.requested, *self.emitted))
        ):
            raise ValueError(
                "expected two requested colors, valid wording and at most two output tokens"
            )

    def append(self, token: int) -> Prefix:
        return Prefix(self.requested, self.wording, (*self.emitted, token))


class ColorSource:
    """A frozen source defined by integer preferences. Equal weights favor the lower token ID."""

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        self.prior = rng.integers(1, 8, 4)
        self.word_bias = rng.integers(0, 8, (2, 4))
        self.after = rng.integers(0, 12, (4, 4))
        self.copy_bonus = rng.integers(3, 11, 2)

    @property
    def capabilities(self) -> frozenset[str]:
        return frozenset({"action", "sample", "constrained", "logits", "probabilities"})

    def encode(self, h: Prefix) -> tuple[int, ...]:
        return (*h.requested, h.wording, *h.emitted)

    def weights(self, h: Prefix) -> tuple[int, ...]:
        depth = len(h.emitted)
        if depth == 2:
            raise ValueError("terminal output")
        weights = 1 + self.prior + self.word_bias[h.wording]
        if depth:
            weights = weights + self.after[h.emitted[0]]
        weights[h.requested[depth]] += self.copy_bonus[depth]
        return tuple(map(int, weights))

    def probabilities(self, h: Prefix) -> dict[int, Fraction]:
        w = self.weights(h)
        return {t: Fraction(w[t], sum(w)) for t in VOCAB}

    def logits(self, h: Prefix) -> dict[int, float]:
        return {t: log(w) for t, w in enumerate(self.weights(h))}

    def constrained(self, h: Prefix, menu: tuple[int, ...], rng: Random | None = None) -> int:
        if not menu or len(set(menu)) != len(menu) or any(t not in VOCAB for t in menu):
            raise ValueError("expected distinct available tokens")
        weights = self.weights(h)
        return max(sorted(menu), key=weights.__getitem__)

    def action(self, h: Prefix) -> int:
        return self.constrained(h, VOCAB)

    def sample(self, h: Prefix, rng: Random) -> int:
        return rng.choices(VOCAB, weights=self.weights(h))[0]

    def sequences(self, h: Prefix) -> dict[tuple[int, int], Fraction]:
        if h.emitted:
            raise ValueError("complete-output law requires an empty output prefix")
        return {
            (a, b): p * q
            for a, p in self.probabilities(h).items()
            for b, q in self.probabilities(h.append(a)).items()
        }

    def table(self) -> np.ndarray:
        """Dimensions are request, wording, prefix (root then four children), and next token."""
        return np.asarray(
            [
                [
                    [self.weights(Prefix(pair, w, e)) for e in ((), (0,), (1,), (2,), (3,))]
                    for w in (0, 1)
                ]
                for pair in product(VOCAB, repeat=2)
            ],
            dtype=float,
        )
