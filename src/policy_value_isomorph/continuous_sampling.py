"""Bounded probability laws from observed torque samples, with explicit physical cell widths."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .pendulum import Array, Basis, advance, play, quantile, ridge, starts, train_source


def truncated_mean(mu: Array, width: float) -> Array:
    lo, hi = (-2 - mu) / width, (2 - mu) / width
    return mu + width * (np.exp(-(lo**2) / 2) - np.exp(-(hi**2) / 2)) / (
        np.sqrt(2 * np.pi) * (ndtr(hi) - ndtr(lo))
    )


def fit_law(source, data_seed: int, init_seed: int):
    rng = np.random.default_rng(data_seed)
    train, validation = starts(rng, 384), starts(rng, 96)

    def observations(state):
        center = source.center(state)[:, None]
        return quantile(center, source.sigma, rng.random((len(state), 12)))

    observed, val = observations(train), observations(validation)
    basis = Basis.random(np.random.default_rng(init_seed), 32)
    design, val_design = basis.design(train), basis.design(validation)
    grid = np.linspace(-2, 2, 501)
    fits = []
    for width in (0.28, 0.36, 0.44):
        # Conditional means move inward at the boundaries. Undo that effect before regression.
        target = np.interp(observed.mean(axis=1), truncated_mean(grid, width), grid)
        weights = ridge(design, target, 0.05)
        mu = np.clip(val_design @ weights, -2, 2)[:, None]
        log_z = np.log(ndtr((2 - mu) / width) - ndtr((-2 - mu) / width))
        loss = (((val - mu) / width) ** 2 / 2 + np.log(width) + log_z).mean()
        fits.append((loss, width, weights))
    _, width, weights = min(fits, key=lambda x: x[0])
    return lambda state: np.clip(basis.design(state) @ weights, -2, 2), width


@dataclass(frozen=True)
class Rule:
    cells: int = 64
    warped: bool = True
    weights: bool = True
    temperature: float = 1.0
    unit_scale: float = 1.0


RULES = {
    "physical": Rule(),
    "equal": Rule(weights=False),
    "coarse": Rule(cells=8),
    "uniform_grid": Rule(warped=False),
    "cool": Rule(temperature=0.5),
    "warm": Rule(temperature=2.0),
    "rescaled": Rule(unit_scale=100.0),
}


def cell_law(mu: Array, width: float, rule: Rule) -> tuple[Array, Array, Array]:
    x = np.linspace(-1, 1, rule.cells + 1)
    edges = 2 * (np.sign(x) * abs(x) ** 1.8 if rule.warped else x)
    middle = (edges[1:] + edges[:-1]) / 2
    scale = rule.unit_scale
    energy = ((scale * middle - scale * mu[..., None]) / (scale * width)) ** 2 / 2
    log_mass = -energy / rule.temperature
    if rule.weights:
        log_mass += np.log(np.diff(edges) * scale)
    mass = np.exp(log_mass - log_mass.max(axis=-1, keepdims=True))
    return edges, middle, mass / mass.sum(axis=-1, keepdims=True)


def draw_cells(middle: Array, mass: Array, u: Array) -> Array:
    """One or many inverse-CDF draws per row. Input probabilities have a final draw axis."""
    cumulative = mass.cumsum(axis=-1)
    cumulative[..., -1] = 1
    return middle[np.sum(cumulative[..., None, :] < u[..., None], axis=-1)]


def sampling_block(seed: int) -> dict:
    source = train_source(np.random.default_rng(seed), True)
    fixed_source = train_source(np.random.default_rng(seed + 41), False)
    anchors = starts(np.random.default_rng(seed + 37), 48)
    probabilities = (np.arange(64) + 0.5) / 64
    rows, anchor_draws = [], {name: [] for name in RULES}
    for split in range(2):
        data_seed = seed + 100 + 10 * split
        rng = np.random.default_rng(data_seed + 1)
        test, openings = starts(rng, 128), starts(rng, 40)
        uniforms = rng.random((40, len(openings)))
        mu = source.center(test)[:, None]
        truth = quantile(mu, source.sigma, probabilities)

        def replay(chooser):
            state, total = openings.copy(), np.zeros(len(openings))
            for u in uniforms:
                state, reward = advance(state, chooser(state, u))
                total += reward
            return float(total.mean())

        original_return = replay(lambda s, u: quantile(source.center(s), source.sigma, u))
        fixed = fixed_source.center(test)[:, None]
        completions = {
            "fixed_command": dict(
                deviation_from_fixed=0.0,
                fixed_return40=float(play(openings, fixed_source.center, 40).mean()),
            )
        }
        for width in (0.25, 0.75):
            commands = quantile(fixed, width, probabilities)
            completions[f"fixed_width_{width}"] = dict(
                deviation_from_fixed=float(abs(commands - fixed).mean()),
                fixed_return40=replay(lambda s, u: quantile(fixed_source.center(s), width, u)),
            )
        for init in range(2):
            init_seed = data_seed + 2 + init
            center, width = fit_law(source, data_seed, init_seed)
            metrics = {
                **completions,
                "source": dict(quantile_error=0.0, cell_mass_error=0.0, return40=original_return),
            }
            for name, rule in RULES.items():
                edges, middle, mass = cell_law(center(test), width, rule)
                cdf = ndtr((edges - mu) / source.sigma)
                target_mass = np.diff(cdf, axis=-1) / (cdf[:, -1:] - cdf[:, :1])
                estimated = draw_cells(middle, mass, probabilities)

                def choose(s, u):
                    _, m, p = cell_law(center(s), width, rule)
                    return draw_cells(m, p, u[:, None])[:, 0]

                metrics[name] = dict(
                    quantile_error=float(abs(estimated - truth).mean()),
                    cell_mass_error=float(0.5 * abs(mass - target_mass).sum(axis=1).mean()),
                    return40=replay(choose),
                )
                _, m, p = cell_law(center(anchors), width, rule)
                anchor_draws[name].append(draw_cells(m, p, probabilities))
            rows.append(
                dict(
                    split=split,
                    init=init,
                    data_seed=data_seed,
                    init_seed=init_seed,
                    fitted_width=width,
                    source_width=source.sigma,
                    metrics=metrics,
                )
            )
    stability = {
        name: float(np.mean([abs(x[i] - x[j]) for i in range(4) for j in range(i)]))
        for name, x in anchor_draws.items()
    }
    return dict(seed=seed, rows=rows, stability=stability)
