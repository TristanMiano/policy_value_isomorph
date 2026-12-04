"""Passive one-step forecasts. Revealing the next observation never depends on the forecast."""

from dataclasses import dataclass
from random import Random

import numpy as np
from scipy.special import ndtr

from .continuous_adapter import History
from .pendulum import Array, ridge


def conditional_mean(history: Array) -> Array:
    return 0.85 * history[..., 1] - 0.55 * history[..., 0]


def series(rng: np.random.Generator, paths: int, steps: int = 24) -> tuple[Array, Array]:
    """Keep whole independent series together. Discard 32 warm-up transitions."""
    sequence = np.zeros((paths, steps + 34))
    for i in range(2, sequence.shape[1]):
        sequence[:, i] = conditional_mean(sequence[:, i - 2 : i]) + rng.normal(0, 0.55, paths)
    windows = np.lib.stride_tricks.sliding_window_view(sequence[:, 32:], 3, axis=1)
    return windows[:, :, :2].copy(), windows[:, :, 2].copy()


def squared_loss(forecast: Array, actual: Array) -> Array:
    return (forecast - actual) ** 2


@dataclass(frozen=True)
class Tape:
    observations: tuple[float, ...]

    def initial(self) -> History:
        if len(self.observations) < 3:
            raise ValueError("a tape needs a history and a future observation")
        return History((self.observations[:2],))

    def reveal(self, history: History, forecast: float) -> tuple[History, float]:
        idx = len(history.actions)
        if idx + 2 >= len(self.observations):
            raise ValueError("end of forecast tape")
        if self.observations[idx : idx + 2] != history.observations[-1]:
            raise ValueError("history does not match this tape")
        observed = self.observations[idx + 2]
        return history.advance((forecast,), self.observations[idx + 1 : idx + 3]), float(
            (forecast - observed) ** 2
        )


@dataclass(frozen=True)
class ForecastBasis:
    weights: Array
    bias: Array

    @classmethod
    def random(cls, rng: np.random.Generator, inputs: int, units: int) -> "ForecastBasis":
        return cls(rng.normal(size=(inputs, units)), rng.normal(scale=0.7, size=units))

    def design(self, histories: Array) -> Array:
        x = histories[..., -self.weights.shape[0] :]
        return np.concatenate(
            (np.ones_like(x[..., :1]), x, np.tanh(x @ self.weights + self.bias)), axis=-1
        )


@dataclass(frozen=True)
class Forecaster:
    basis: ForecastBasis
    weights: Array
    width: float

    def center(self, history: Array) -> Array:
        return self.basis.design(history) @ self.weights

    def sample(self, history: Array, rng: np.random.Generator) -> Array:
        mu = self.center(history)
        return rng.normal(mu, self.width)

    def menu(self, history: Array, candidates: Array) -> Array:
        """Choose the forecast closest to the central prediction, lower in a tie."""
        options = np.sort(candidates, axis=-1)
        idx = np.abs(options - self.center(history)[..., None]).argmin(axis=-1)
        return np.take_along_axis(
            np.broadcast_to(options, (*idx.shape, options.shape[-1])), idx[..., None], -1
        )[..., 0]


@dataclass(frozen=True)
class ForecastAdapter:
    """Ordinary decisions expose past observations. Only the tape can reveal a future."""

    source: Forecaster
    random_draws: bool = False

    @property
    def capabilities(self) -> frozenset[str]:
        return frozenset({"action", "sample", "constrained"})

    def encode(self, history: History) -> tuple[float, ...]:
        return history.observations[-1]

    def action(self, history: History) -> float:
        return float(self.source.center(np.asarray(self.encode(history))))

    def sample(self, history: History, rng: Random) -> float:
        center = self.action(history)
        return rng.gauss(center, self.source.width) if self.random_draws else center

    def constrained(self, history: History, menu: tuple[float, ...], rng: Random) -> float:
        if not menu or not np.all(np.isfinite(menu)):
            raise ValueError("expected a finite nonempty forecast menu")
        command = self.sample(history, rng)
        return min(menu, key=lambda candidate: (abs(candidate - command), candidate))


def train_forecaster(seed: int) -> Forecaster:
    rng = np.random.default_rng(seed)
    histories, outcomes = series(rng, 32)
    basis = ForecastBasis.random(rng, 1, 12)
    x = basis.design(histories).reshape(-1, 14)
    weights = ridge(x, outcomes.ravel(), 0.1)
    width = float(np.sqrt(np.mean((outcomes.ravel() - x @ weights) ** 2)))
    return Forecaster(basis, weights, width)


def menu_probabilities(center: Array, width: float, options: Array) -> Array:
    """A normal draw is assigned to the nearest offered forecast, including the two tails."""
    if width <= 0 or options.shape[-1] == 0 or np.any(np.diff(options, axis=-1) <= 0):
        raise ValueError("supply positive width and sorted distinct options")
    boundaries = 0.5 * (options[..., 1:] + options[..., :-1])
    cdf = ndtr((boundaries - center[..., None]) / width)
    shape = (*center.shape, 1)
    return np.diff(np.concatenate((np.zeros(shape), cdf, np.ones(shape)), axis=-1), axis=-1)
