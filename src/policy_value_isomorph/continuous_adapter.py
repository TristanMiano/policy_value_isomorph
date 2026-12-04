"""Bounded real actions over an ordered history of observations and decisions."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist, isfinite
from random import Random
from typing import Callable, Sequence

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
    choose_menu: Callable[[History, tuple[Vector, ...], Random], Vector] | None = None

    def __post_init__(self) -> None:
        if not self.bounds or any(
            not (isfinite(a) and isfinite(b) and a < b) for a, b in self.bounds
        ):
            raise ValueError("each action coordinate needs finite bounds with positive width")

    def checked(self, action: Vector) -> Vector:
        if len(action) != len(self.bounds) or any(
            not lo <= x <= hi for x, (lo, hi) in zip(action, self.bounds)
        ):
            raise ValueError("action outside the physical bounds")
        return action

    @property
    def capabilities(self) -> frozenset[str]:
        queries = {"action", "sample", "transition", "sample_candidates", "distance"}
        if self.choose_menu is not None:
            queries.add("constrained")
        return frozenset(queries)

    def encode(self, history: History) -> Vector:
        """Keep temporal order, vector dimensions and the distinction between action and state."""
        encoded = [
            float(len(history.observations)),
            float(len(history.observations[0])),
            float(len(self.bounds)),
        ]
        encoded.extend(history.observations[0])
        for action, observation in zip(history.actions, history.observations[1:], strict=True):
            encoded.extend(self.checked(action))
            encoded.extend(observation)
        return tuple(encoded)

    def candidates(self, history: History, *, draws: int, seed: int) -> Candidates[Vector]:
        return sample_continuous(self.bounds, draws=draws, seed=seed)

    def distance(self, first: Vector, second: Vector) -> float:
        return dist(self.checked(first), self.checked(second))

    def action(self, history: History) -> Vector:
        return self.checked(self.decide(history))

    def sample(self, history: History, rng: Random) -> Vector:
        return self.checked(self.draw(history, rng)) if self.draw else self.action(history)

    def constrained(self, history: History, menu: Sequence[Vector], rng: Random) -> Vector:
        """Ask the configured source to choose within the offered physical bounds."""
        if self.choose_menu is None:
            raise NotImplementedError("no restricted-choice rule supplied for this source")
        offered = tuple(self.checked(action) for action in menu)
        if not offered or len(set(offered)) != len(offered):
            raise ValueError("offer one or more distinct actions")
        chosen = self.choose_menu(history, offered, rng)
        if chosen not in offered:
            raise ValueError("source selected an action outside the offered menu")
        return chosen

    def transition(self, history: History, action: Vector) -> History:
        return history.advance(self.checked(action), self.step(history, action))
