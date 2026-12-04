"""A batch of independent, single-joint pendulums. Higher return means less physical cost."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Callable

import numpy as np
from scipy.special import ndtr, ndtri

from .continuous_adapter import ContinuousAdapter, History

Array = np.ndarray
LIMIT = 2.0


def starts(rng: np.random.Generator, size: int) -> Array:
    return rng.uniform([-1.4, -1.5], [1.4, 1.5], size=(size, 2))


def advance(state: Array, torque: Array) -> tuple[Array, Array]:
    angle, speed = np.moveaxis(np.asarray(state), -1, 0)
    torque = np.asarray(torque)
    if np.any(~np.isfinite(torque)) or np.any(np.abs(torque) > LIMIT):
        raise ValueError("torque outside [-2, 2]")
    reward = -(angle**2 + 0.1 * speed**2 + 0.02 * torque**2)
    speed = np.clip(speed + 0.1 * (2 * np.sin(angle) + torque - 0.25 * speed), -5, 5)
    angle = (angle + 0.1 * speed + np.pi) % (2 * np.pi) - np.pi
    return np.stack((angle, speed), axis=-1), reward


def play(state: Array, choose: Callable[[Array], Array], steps: int) -> Array:
    total = np.zeros(state.shape[:-1])
    for _ in range(steps):
        state, reward = advance(state, choose(state))
        total += reward
    return total


def teacher(state: Array) -> Array:
    return np.clip(-3.5 * np.sin(state[..., 0]) - 1.5 * state[..., 1], -1.9, 1.9)


def quantile(center: Array, sigma: float, u: Array) -> Array:
    """Quantile of a normal law restricted to the physical interval."""
    if not np.isfinite(sigma) or sigma <= 0 or not np.all((u >= 0) & (u <= 1)):
        raise ValueError("expected a positive width and probabilities")
    lo, hi = ndtr((-LIMIT - center) / sigma), ndtr((LIMIT - center) / sigma)
    probability = np.clip(lo + u * (hi - lo), np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
    interior = np.clip(center + sigma * ndtri(probability), -LIMIT, LIMIT)
    return np.where(u == 0, -LIMIT, np.where(u == 1, LIMIT, interior))


def features(state: Array) -> Array:
    angle, speed = np.moveaxis(state, -1, 0)
    return np.stack((np.sin(angle), np.cos(angle), speed / 2), axis=-1)


@dataclass(frozen=True)
class Basis:
    weights: Array
    bias: Array

    @classmethod
    def random(cls, rng: np.random.Generator, width: int) -> Basis:
        return cls(rng.normal(0, 1.6, (3, width)), rng.normal(0, 0.8, width))

    def design(self, state: Array) -> Array:
        x = features(state)
        return np.concatenate(
            (np.ones_like(x[..., :1]), x, np.tanh(x @ self.weights + self.bias)), axis=-1
        )


def ridge(x: Array, y: Array, penalty: float) -> Array:
    diagonal = np.eye(x.shape[1]) * penalty
    diagonal[0, 0] = 0
    return np.linalg.solve(x.T @ x + diagonal, x.T @ y)


@dataclass(frozen=True)
class Controller:
    basis: Basis
    weights: Array
    sigma: float

    def center(self, state: Array) -> Array:
        return np.clip(self.basis.design(state) @ self.weights, -1.9, 1.9)

    def sample(self, state: Array, rng: np.random.Generator) -> Array:
        center = self.center(state)
        return quantile(center, self.sigma, rng.random(center.shape)) if self.sigma else center


def train_source(rng: np.random.Generator, stochastic: bool) -> Controller:
    """Fit scripted teaching signals before collecting any reconstruction examples."""
    state = starts(rng, 768)
    target = teacher(state)
    if stochastic:
        target = target + rng.normal(0, 0.35, len(target))
    basis = Basis.random(rng, 32)
    design = basis.design(state)
    weights = ridge(design, target, 0.02)
    sigma = float(np.sqrt(np.mean((target - design @ weights) ** 2))) if stochastic else 0.0
    return Controller(basis, weights, sigma)


def controller_adapter(
    controller: Controller | None = None, *, scripted_sigma: float = 0
) -> ContinuousAdapter:
    """Use the same physical dynamics and source through the single-history interface."""
    center = teacher if controller is None else controller.center
    sigma = scripted_sigma if controller is None else controller.sigma

    def decide(h: History) -> tuple[float]:
        return (float(center(np.array(h.observations[-1]))),)

    def step(h: History, a: tuple[float, ...]) -> tuple[float, ...]:
        state, _ = advance(np.array(h.observations[-1]), a[0])
        return tuple(map(float, state))

    def sample(h, rng):
        return (float(quantile(decide(h)[0], sigma, np.asarray(rng.random()))),)

    def restricted(
        h: History, menu: tuple[tuple[float, ...], ...], rng: Random
    ) -> tuple[float, ...]:
        command = decide(h)[0]
        return min(menu, key=lambda a: (abs(a[0] - command), a[0]))

    return ContinuousAdapter(
        ((-LIMIT, LIMIT),),
        decide,
        step,
        sample if sigma else None,
        choose_menu=restricted if sigma == 0 else None,
    )
