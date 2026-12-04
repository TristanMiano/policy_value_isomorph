"""Finite board graph and exact, fixed-seat returns for the cross-reward study."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib
import os
import numpy as np
from policy_value_isomorph.tictactoe import WIN_LINES

OUT = Path(
    os.getenv(
        "PVI_IX_OUTPUT", Path(__file__).resolve().parents[1] / "experiments/phase_ix"
    )
)
NAMES = [
    "win",
    "lose",
    "draw",
    "avoid_draw",
    "long",
    "short",
    "center",
    "corners",
    "weighted_cells",
    "open_pairs",
    "adjacent_pairs",
    "mixture_a",
    "mixture_b",
    "mixture_c",
    "prize_a",
    "prize_b",
]
GROUPS = (
    ["outcome"] * 4
    + ["duration"] * 2
    + ["spatial"] * 3
    + ["pattern"] * 2
    + ["mixture"] * 3
    + ["prize"] * 2
)
EDGES = [
    (i, j)
    for i in range(9)
    for j in range(i + 1, 9)
    if abs(i // 3 - j // 3) + abs(i % 3 - j % 3) == 1
]
PAIRS = [(i, 8 - i) for i in range(4)]
POW = 3 ** np.arange(9)
SEED = 9417


def rng(*keys):
    return np.random.default_rng(np.random.SeedSequence([SEED, *keys]))


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


@dataclass
class Graph:
    cells: np.ndarray
    side: np.ndarray
    child: np.ndarray
    legal: np.ndarray
    end: np.ndarray
    ply: np.ndarray
    ids: np.ndarray
    orbit: np.ndarray
    ordinary: np.ndarray
    fixed: bool

    @property
    def x(self):
        return np.column_stack([self.cells, self.side]).astype("f")

    def split(self, block, k):
        group = np.ones(len(self.cells), dtype=np.int8)
        random = rng(block, k, 95)
        for ply in range(1, 10):
            # Keep even terminal and continuing members of every orbit together.
            ids = np.unique(self.orbit[self.ply == ply])
            random.shuffle(ids)
            a = int(0.65 * len(ids))
            b = int(0.8 * len(ids))
            for n, subset in enumerate((ids[:a], ids[a:b], ids[b:])):
                group[np.isin(self.orbit, subset) & (self.ply == ply)] = n
        group[0] = 2
        if self.fixed:
            normal = graph(False)
            lookup = np.full(3**9, -1, dtype=np.int8)
            lookup[normal.ids] = normal.split(block, k)
            common = lookup[self.ids] >= 0
            group[common] = lookup[self.ids[common]]
        return group


@lru_cache
def graph(fixed=False):
    ids = np.arange(3**9)
    digits = (ids[:, None] // POW) % 3
    cells = np.choose(digits, [0, 1, -1]).astype(np.int8)
    nx = (cells == 1).sum(1)
    no = (cells == -1).sum(1)
    wins = cells[:, WIN_LINES].sum(2)
    xwin = (wins == 3).any(1)
    owin = (wins == -3).any(1)
    valid = (nx == no) | (nx == no + 1)
    ordinary = valid & (~xwin | (nx == no + 1)) & (~owin | (nx == no)) & ~(xwin & owin)
    take = np.flatnonzero(valid if fixed else ordinary)
    ply = (nx + no)[take]
    order = np.lexsort((take, ply))
    take = take[order]
    ply = ply[order]
    end = ply == 9
    if not fixed:
        end |= xwin[take] | owin[take]
    c = cells[take]
    side = 1 - 2 * (ply % 2)
    legal = (c == 0) & ~end[:, None]
    lookup = np.full(3**9, -1)
    lookup[take] = np.arange(len(take))
    child = np.zeros_like(legal, dtype=np.int64)
    p, a = np.where(legal)
    child[p, a] = lookup[take[p] + POW[a] * np.where(side[p] == 1, 1, 2)]
    assert child[p, a].min() >= 0
    grid = np.arange(9).reshape(3, 3)
    maps = [
        np.rot90(base, k).ravel() for base in (grid, grid[:, ::-1]) for k in range(4)
    ]
    orbit = np.min([digits[take][:, m] @ POW for m in maps], axis=0)
    return Graph(c, side, child, legal, end, ply, take, orbit, ordinary[take], fixed)


def connectivity(c, weights):
    total = []
    for row in c:
        largest = []
        for seat in (1, -1):
            left = set(np.flatnonzero(row == seat))
            best = 0.0
            while left:
                queue = [left.pop()]
                mass = 0.0
                while queue:
                    i = queue.pop()
                    mass += weights[i]
                    new = {
                        j
                        for j in left
                        if abs(j // 3 - i // 3) + abs(j % 3 - i % 3) == 1
                    }
                    left -= new
                    queue.extend(new)
                best = max(best, mass)
            largest.append(best)
        total.append(largest[0] - largest[1])
    return np.array(total) / weights.sum()


def rewards(g, panel=None, development_extra=False):
    """Return [reward, board, X/O focal seat]. Seeded prizes agree on shared terminal boards."""
    ids = np.flatnonzero(g.end)
    cells = g.cells[ids]
    line = cells[:, WIN_LINES].sum(2)
    w = np.sign((line == 3).sum(1) - (line == -3).sum(1))
    open_line = (line == 2).astype(int) - (line == -2).astype(int)
    a, b = np.array(EDGES).T
    adjacent = (cells[:, a] == cells[:, b]) * cells[:, a]
    feat = np.array(
        [
            w,
            (w == 0).astype(float),
            (g.ply[ids] - 7) / 2,
            cells[:, 4],
            cells[:, [0, 2, 6, 8]].mean(1),
            cells @ np.arange(1, 10) / 45,
            open_line.mean(1),
            adjacent.mean(1),
        ]
    )
    # Each line of sum +/-2 necessarily consists of two equal marks and an empty square.
    both = np.stack(
        [feat, feat * np.array([-1, 1, 1, -1, -1, -1, -1, -1])[:, None]], axis=-1
    )
    base = [both[0], -both[0], both[1], -both[1], both[2], -both[2], *both[3:]]

    def prize(seed):
        return rng(19, seed).uniform(-1, 1, (3**9, 2))[g.ids[ids]]

    def mix(seed):
        weight = rng(18, seed).uniform(-1, 1, 8)
        weight /= abs(weight).sum()
        return np.einsum("f,fbs->bs", weight, both)

    base += [mix(i) for i in range(3)] + [prize(i) for i in range(2)]
    names = NAMES.copy()
    groups = GROUPS.copy()
    if panel is not None:
        extras = (
            ("spatial", "pattern", "mixture", "prize")
            if development_extra
            else ("spatial", "pattern", "mixture", "prize", "connected", "opposite")
        )
        for fi, family in enumerate(extras):
            for j in range(2):
                key = 100 + panel * 100 + fi * 2 + j
                random = rng(20, key)
                if family == "mixture":
                    v = mix(key)
                elif family == "prize":
                    v = prize(key)
                else:
                    if family == "spatial":
                        weight = random.uniform(-1, 1, 9)
                        value = cells @ weight / abs(weight).sum()
                    elif family == "pattern":
                        weight = random.uniform(-1, 1, 8)
                        value = open_line @ weight / abs(weight).sum()
                    elif family == "connected":
                        value = connectivity(cells, random.uniform(0.25, 1, 9))
                    else:
                        a, b = np.array(PAIRS).T
                        weight = random.uniform(0.25, 1, 4)
                        value = (
                            ((cells[:, a] == cells[:, b]) * cells[:, a])
                            @ weight
                            / weight.sum()
                        )
                    v = np.stack([value, -value], axis=1)
                names.append(f"{family}_{j}")
                groups.append(family)
                base.append(v)
    r = np.zeros((len(names), len(g.cells), 2))
    r[:, ids] = np.array(base)
    return names, groups, r


def solve(g, terminal, random=False):
    """Exact optimal (or uniform) fixed-seat returns and focal-mover values of each legal move."""
    val = terminal.copy()
    q = np.zeros((len(val), len(g.cells), 9))
    for ply in reversed(range(9)):
        p = np.flatnonzero((g.ply == ply) & ~g.end)
        focal = ply % 2
        other = 1 - focal
        legal = g.legal[p]
        child = g.child[p]
        options = val[:, child, focal]
        q[:, p] = np.where(legal, options, 0)
        val[:, p, focal] = (
            q[:, p].sum(2) / legal.sum(1)
            if random
            else np.where(legal, options, -np.inf).max(2)
        )
        val[:, p, other] = (val[:, child, other] * legal).sum(2) / legal.sum(1)
    return q, val


def starts(g, split):
    result = np.zeros((2, len(g.cells), 2))
    result[0, 0, :] = 0.5
    eligible = (split == 2) & ~g.end & (g.ply > 0)
    for seat in (0, 1):
        p = eligible & (g.ply % 2 == seat)
        result[1, p, seat] = 0.5 / p.sum()
    return result
