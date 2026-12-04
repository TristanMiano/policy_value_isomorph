"""Recover bounded torque scores from commands, restricted choices, or physical returns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .pendulum import Array, Basis, Controller, advance, features, play, ridge, starts

GRID = np.linspace(-2, 2, 33)


def menu_choice(scores: Array, actions: Array) -> Array:
    """Menus are ordered from low torque to high. First maximum resolves ties."""
    return np.take_along_axis(
        np.broadcast_to(actions, scores.shape), scores.argmax(axis=-1)[..., None], axis=-1
    )[..., 0]


def distance_scores(center: Array, actions: Array) -> Array:
    return -((actions - center[..., None]) ** 2)


def menu_bounds(menus: Array, centers: Array) -> tuple[Array, Array]:
    """Each observed nearest-menu choice bounds the ideal command at the bisectors."""
    favorite = menu_choice(distance_scores(centers[:, None], menus), menus)[..., None]
    mid = (menus + favorite) / 2
    return (
        np.where(menus < favorite, mid, -2).max(axis=(1, 2)),
        np.where(menus > favorite, mid, 2).min(axis=(1, 2)),
    )


def physical_scores(source: Controller, state: Array, actions: Array) -> Array:
    """Undiscounted 12-step return, force candidate first then follow the fixed source."""
    a = np.broadcast_to(actions, (*state.shape[:-1], actions.shape[-1]))
    expanded = np.broadcast_to(state[..., None, :], (*a.shape, 2))
    after, immediate = advance(expanded, a)
    return immediate + play(after, source.center, 11)


@dataclass
class Scores:
    source: Controller
    tree: cKDTree
    labels: Array
    neighbors: int
    basis: Basis
    rank_weights: Array
    return_weights: Array

    def score(self, name: str, state: Array, actions: Array) -> Array:
        if name == "query":
            return distance_scores(self.source.center(state), actions)
        if name == "local":
            distance, idx = self.tree.query(features(state), k=self.neighbors)
            w = 1 / np.maximum(distance, 1e-8) ** 2
            center = (w * self.labels[idx]).sum(axis=-1) / w.sum(axis=-1)
            return distance_scores(center, actions)
        x = self.basis.design(state)
        if name == "menu":
            return distance_scores(np.clip(x @ self.rank_weights, -2, 2), actions)
        if name == "return":
            slopes = x @ self.return_weights
            return slopes[..., :1] * actions + slopes[..., 1:] * actions**2
        raise KeyError(name)


def fit(source: Controller, data_seed: int, init_seed: int) -> Scores:
    rng = np.random.default_rng(data_seed)
    state, validation = starts(rng, 384), starts(rng, 96)
    labels = source.center(state)
    tree = cKDTree(features(state))
    basis = Basis.random(np.random.default_rng(init_seed), 32)
    design = basis.design(state)
    menus = np.sort(rng.uniform(-2, 2, (len(state), 4, 6)), axis=-1)
    lower, upper = menu_bounds(menus, labels)
    rank_weights = ridge(design, (lower + upper) / 2, 0.05)
    # Remove each state's action-independent return before fitting its two coefficients.
    actions = np.linspace(-2, 2, 9)
    polynomial = np.column_stack((actions, actions**2))
    returns = physical_scores(source, state, actions)
    slopes = np.linalg.lstsq(
        polynomial - polynomial.mean(0), (returns - returns.mean(1, keepdims=True)).T, rcond=None
    )[0].T
    model = Scores(source, tree, labels, 3, basis, rank_weights, ridge(design, slopes, 0.05))
    errors = []
    for k in (3, 8, 16):
        model.neighbors = k
        selected = menu_choice(model.score("local", validation, GRID), GRID)
        errors.append(np.abs(selected - source.center(validation)).mean())
    model.neighbors = (3, 8, 16)[np.argmin(errors)]
    return model


def control_block(seed: int) -> dict:
    from .pendulum import train_source

    source = train_source(np.random.default_rng(seed), False)
    rows = []
    curves = {}
    anchors = starts(np.random.default_rng(seed + 37), 96)
    for split in range(2):
        data_seed = seed + 100 + 10 * split
        rng = np.random.default_rng(data_seed + 1)
        test, openings = starts(rng, 160), starts(rng, 48)
        restricted = np.sort(rng.uniform(-2, 2, (len(test), 5)), axis=1)
        target = source.center(test)
        restricted_target = menu_choice(distance_scores(target, restricted), restricted)
        original_return = play(openings, source.center, 40).mean()
        for init in range(2):
            init_seed = data_seed + 2 + init
            scores = fit(source, data_seed, init_seed)
            metrics = {}
            for name in ("query", "local", "menu", "return"):

                def choose(s, method=name):
                    return menu_choice(scores.score(method, s, GRID), GRID)

                action = choose(test)
                restricted_action = menu_choice(scores.score(name, test, restricted), restricted)
                neighborhood = np.array([-0.1, 0, 0.1]) + np.zeros((len(test), 1))
                near = scores.score(name, test, neighborhood)
                curv = (near[:, 0] - 2 * near[:, 1] + near[:, 2]) / 0.1**2
                # Compare local slope signs to the exact copy score at neutral torque.
                slope = (near[:, 2] - near[:, 0]) / 0.2
                metrics[name] = dict(
                    action_error=float(np.mean(abs(action - target))),
                    return40=float(play(openings, choose, 40).mean()),
                    menu_error=float(np.mean(abs(restricted_action - restricted_target))),
                    curvature=float(curv.mean()),
                    slope_agreement=float(np.mean(np.sign(slope) == np.sign(target))),
                )
                curves.setdefault(name, []).append(choose(anchors))
            metrics["source"] = dict(
                action_error=0.0, return40=float(original_return), menu_error=0.0
            )
            rows.append(
                dict(
                    split=split,
                    init=init,
                    data_seed=data_seed,
                    init_seed=init_seed,
                    neighbors=scores.neighbors,
                    metrics=metrics,
                )
            )
    # Six within-source pairs of fitted rules on the very same independent states.
    stability = {
        name: float(np.mean([np.abs(x[i] - x[j]) for i in range(4) for j in range(i)]))
        for name, x in curves.items()
    }
    return dict(seed=seed, rows=rows, stability=stability)
