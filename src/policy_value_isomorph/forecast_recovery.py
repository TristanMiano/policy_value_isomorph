"""Independently copy forecasts or predict their consequences on untouched series."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .forecast_policy import (
    ForecastBasis,
    Forecaster,
    conditional_mean,
    menu_probabilities,
    series,
    train_forecaster,
)
from .pendulum import Array, ridge


@dataclass
class LinearForecast:
    weights: Array
    width: float = 0.0

    def center(self, history: Array) -> Array:
        return self.weights[0] + history[..., -1] * self.weights[1]


def fit_models(source: Forecaster, data_seed: int, init_seed: int) -> dict:
    rng = np.random.default_rng(data_seed)
    train, y_train = series(rng, 24)
    validation, y_val = series(rng, 8)
    basis = ForecastBasis.random(np.random.default_rng(init_seed), 2, 16)
    x, xv = basis.design(train).reshape(-1, 19), basis.design(validation).reshape(-1, 19)
    t, v = source.center(train), source.center(validation)
    draws = rng.normal(t[..., None], source.width, (*t.shape, 8))
    val_draws = rng.normal(v[..., None], source.width, (*v.shape, 8))
    fits = {"query": source}
    for name, target, check in (
        ("copy", t, v),
        ("sample_copy", draws.mean(-1), val_draws.mean(-1)),
        ("outcome", y_train, y_val),
    ):
        proposals = [ridge(x, target.ravel(), p) for p in (0.001, 0.1, 1.0)]
        weights = min(proposals, key=lambda w: np.mean((xv @ w - check.ravel()) ** 2))
        center = (x @ weights).reshape(t.shape)
        width = 0.0
        if name == "sample_copy":
            width = float(np.sqrt(np.mean((draws - center[..., None]) ** 2)))
        elif name == "outcome":
            width = float(np.sqrt(np.mean((y_train - center) ** 2)))
        fits[name] = Forecaster(basis, weights, width)
    line = np.column_stack((np.ones(t.size), train[..., -1].ravel()))
    fits["line_copy"] = LinearForecast(np.linalg.lstsq(line, t.ravel(), rcond=None)[0])
    return fits


def closest(mu: Array, menus: Array) -> Array:
    return np.take_along_axis(
        menus, np.abs(menus - mu[..., None]).argmin(axis=-1)[..., None], axis=-1
    )[..., 0]


def forecast_block(seed: int) -> dict:
    source = train_forecaster(seed)
    anchor, _ = series(np.random.default_rng(seed + 37), 8)
    anchor_outputs = {}
    rows = []
    for split in range(2):
        data_seed = seed + 100 + 10 * split
        rng = np.random.default_rng(data_seed + 1)
        tests, actual = series(rng, 20)
        menus = np.sort(rng.uniform(-2, 2, (*actual.shape, 5)), axis=-1)
        original = source.center(tests)
        restricted = source.menu(tests, menus)
        original_mass = menu_probabilities(original, source.width, menus)
        for init in range(2):
            init_seed = data_seed + 2 + init
            models = fit_models(source, data_seed, init_seed)
            metrics = {}
            for name, model in models.items():
                prediction = model.center(tests)
                choice = closest(prediction, menus)
                mse = float(np.mean((prediction - actual) ** 2))
                measures = dict(
                    action_error=float(abs(prediction - original).mean()),
                    mse=mse,
                    menu_error=float(abs(choice - restricted).mean()),
                    restricted_loss=float(np.mean((choice - actual) ** 2)),
                )
                if model.width > 0:
                    mass = menu_probabilities(prediction, model.width, menus)
                    measures.update(
                        menu_mass_error=float(0.5 * np.abs(mass - original_mass).sum(-1).mean()),
                        draw_mse=mse + model.width**2,
                        log_loss=float(
                            0.5 * np.log(2 * np.pi * model.width**2) + 0.5 * mse / model.width**2
                        ),
                    )
                metrics[name] = measures
                anchor_outputs.setdefault(name, []).append(model.center(anchor))
            oracle = conditional_mean(tests)
            metrics["known_process"] = dict(
                mse=float(((actual - oracle) ** 2).mean()),
                action_error=float(abs(oracle - original).mean()),
                menu_error=float(abs(closest(oracle, menus) - restricted).mean()),
                restricted_loss=float(np.mean((closest(oracle, menus) - actual) ** 2)),
            )
            rows.append(
                dict(
                    split=split,
                    init=init,
                    data_seed=data_seed,
                    init_seed=init_seed,
                    metrics=metrics,
                )
            )
    stability = {
        name: float(np.mean([abs(x[i] - x[j]) for i in range(4) for j in range(i)]))
        for name, x in anchor_outputs.items()
    }
    return dict(seed=seed, rows=rows, stability=stability)
