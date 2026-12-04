"""Bounded real actions over an ordered history of observations and decisions."""
from __future__ import annotations

from dataclasses import dataclass
from math import dist, isfinite
from random import Random
from typing import Callable

from .candidate_sets import Candidates, sample_continuous

Vector = tuple[float, ...]


@dataclass(frozen=True)
class History:
    observations: tuple[Vector, ...]
    actions: tuple[Vector, ...] = ()

    def __post_init__(self) -> None:
        if len(self.observations) != len(self.actions) + 1:
            raise ValueError("a history starts and ends with an observation")
        rows = self.observations + self.actions
        if any(not row or not all(map(isfinite, row)) for row in rows):
            raise ValueError("expected finite nonempty vectors")
        for series in (self.observations, self.actions):
            if len({len(row) for row in series}) > 1:
                raise ValueError("changing vector dimension within a trajectory")

    def advance(self, action: Vector, observation: Vector) -> History:
        return History((*self.observations, observation), (*self.actions, action))


@dataclass(frozen=True)
class ContinuousAdapter:
    bounds: tuple[tuple[float, float], ...]
    decide: Callable[[History], Vector]
    step: Callable[[History, Vector], Vector]
    draw: Callable[[History, Random], Vector] | None = None

    def __post_init__(self) -> None:
        if not self.bounds or any(not (isfinite(a) and isfinite(b) and a < b) for a, b in self.bounds):
            raise ValueError("each action coordinate needs finite bounds with positive width")

    def checked(self, action: Vector) -> Vector:
        if len(action) != len(self.bounds) or any(
            not lo <= x <= hi for x, (lo, hi) in zip(action, self.bounds)
        ):
            raise ValueError("action outside the physical bounds")
        return action

    def candidates(self, history: History, *, draws: int, seed: int) -> Candidates[Vector]:
        return sample_continuous(self.bounds, draws=draws, seed=seed)

    def distance(self, first: Vector, second: Vector) -> float:
        return dist(self.checked(first), self.checked(second))

    def action(self, history: History) -> Vector:
        return self.checked(self.decide(history))

    def sample(self, history: History, rng: Random) -> Vector:
        return self.checked(self.draw(history, rng)) if self.draw else self.action(history)

    def transition(self, history: History, action: Vector) -> History:
        return history.advance(self.checked(action), self.step(history, action))
