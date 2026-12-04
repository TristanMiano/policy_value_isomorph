"""Reward tables, independent board collections, and tic-tac-toe calibration."""

from functools import cache
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np
import torch
from phase_ix_game import NAMES, GROUPS, graph, rewards, rng, solve

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(
    os.environ.get("PVI_IX_EXTENSION_OUTPUT", ROOT / "experiments/phase_ix_extension")
)
GAMES = ["tictactoe", "connect4", "reversi4"]
TEACHERS = NAMES + [
    "fork",
    "late_options",
    "enable",
    "border",
    "diagonal",
    "border_pairs",
    "best_open_line",
    "open_line_mass",
    "frontier",
    "isolated",
    "horizontal_pairs",
    "vertical_pairs",
    "row_presence",
    "column_presence",
    "top_row",
    "bottom_row",
]
FAMILIES = GROUPS + [
    "tactics",
    "mobility",
    "development",
    "spatial",
    "spatial",
    "pattern",
    "tactics",
    "tactics",
    "shape",
    "shape",
    "pattern",
    "pattern",
    "distribution",
    "distribution",
    "spatial",
    "spatial",
]
FRESH = ["spatial", "pattern", "mixture", "prize", "connected", "opposite"]
TARGETS = TEACHERS + [f"new_{family}_{i}" for family in FRESH for i in range(2)]
TARGET_FAMILIES = FAMILIES + [family for family in FRESH for _ in range(2)]
ANCESTORS = ["win", "lose", "fork", "mixture_a", "mixture_c", "prize_a", "cells"]
MIDDLE = [0, 6, 9]
BUDGETS = [32, 128, 512]
FIT, HELD = 1024, 192


@cache
def native():
    folder = ROOT / "src/policy_value_isomorph"
    inputs = [
        folder / name
        for name in (
            "ix_transfer.cpp",
            "ix_transfer_game.hpp",
            "ix_random_rewards.hpp",
            "phase_v_rules.hpp",
        )
    ]
    digest = hashlib.sha256(
        b"".join(p.read_bytes() for p in inputs)
        + (sys.version + torch.__version__).encode()
    ).hexdigest()[:18]
    directory = Path(tempfile.gettempdir()) / ("pvi-ix-extension-" + digest)
    directory.mkdir(exist_ok=True)
    lib = directory / ("_ix_transfer" + sysconfig.get_config_var("EXT_SUFFIX"))
    if not lib.exists():
        tmp = lib.with_name(str(os.getpid()) + lib.suffix)
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-fopenmp",
                "-march=native",
                "-shared",
                "-fPIC",
                "-I" + sysconfig.get_paths()["include"],
                "-I" + str(Path(torch.__file__).parent / "include"),
                str(inputs[0]),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(lib)
    spec = importlib.util.spec_from_file_location("_ix_transfer", lib)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(game: str, block: int):
    gi = GAMES.index(game)
    n = (9, 42, 16)[gi]
    lines = (8, 69, 10)[gi]

    def coefficients(keys, dim, signed=True):
        result = []
        for key in keys:
            v = key.uniform(-1, 1, dim) if signed else key.uniform(0.25, 1, dim)
            result.extend(v / np.abs(v).sum())
        return result

    panel = 3000 + block

    def key(fam, j):
        return 100 + panel * 100 + fam * 2 + j

    mix = coefficients([rng(18, i) for i in [0, 1, 2, key(2, 0), key(2, 1)]], 8)

    def family(f, dim, signed):
        return coefficients([rng(20, key(f, j)) for j in range(2)], dim, signed)

    table = np.zeros(0, np.float32)
    if gi == 0:
        g = graph()
        _, _, r = rewards(g, panel)
        table = np.zeros((19683, 2, 28), np.float32)
        table[g.ids[g.end]] = r[:, g.end].transpose(1, 2, 0)
    keys = [int(rng(19, i).integers(2**63)) for i in (0, 1, key(3, 0), key(3, 1))]
    return native().Simulator(
        gi,
        mix,
        family(0, n, True),
        family(1, lines, True),
        family(4, n, False),
        family(5, n // 2, False),
        keys,
        table,
    )


@cache
def tic_states() -> np.ndarray:
    g = graph()
    bits = 2 ** np.arange(9)
    return np.column_stack(
        [(g.cells == 1) @ bits, (g.cells == -1) @ bits, (1 - g.side) // 2]
    ).astype(np.uint64)


def exact_labels(engine) -> np.ndarray:
    g = graph()
    pay, flow = engine.exact_parts(tic_states())
    q, val = solve(g, pay.astype(float))
    # All terminal-only jobs are already solved. The three running prizes add an edge payment.
    for ply in reversed(range(9)):
        p = np.flatnonzero((g.ply == ply) & ~g.end)
        who = ply % 2
        for seat in (0, 1):
            v = val[16:19, g.child[p], seat] + flow[p, :, seat].transpose(2, 0, 1)
            if seat == who:
                q[16:19, p] = np.where(g.legal[p], v, 0)
                val[16:19, p, seat] = np.where(g.legal[p], v, -np.inf).max(2)
            else:
                val[16:19, p, seat] = (v * g.legal[p]).sum(2) / g.legal[p].sum(1)
    return q.astype("f")


def case_panel(engine, roots: np.ndarray, game: str, block: int):
    """Sample without replacement within held seats and cover the spread of game stages."""
    rr = rng(884, GAMES.index(game), block)
    cases = []
    seats = []
    stage = []
    for seat in (0, 1):
        ix = np.flatnonzero(roots[:, 2] == seat)
        ix = rr.permutation(ix)
        ix = sorted(ix, key=lambda j: (int(roots[j, 0]) | int(roots[j, 1])).bit_count())
        for band, part in enumerate(np.array_split(ix, 3)):
            for j in rr.choice(part, 16, replace=False):
                cases.append(roots[j])
                seats.append(seat)
                stage.append(band)
    for seat in (0, 1):
        for _ in range(16):
            cases.append(engine.initial())
            seats.append(seat)
            stage.append(3)
    return (
        np.array(cases, np.uint64),
        np.array(seats),
        rr.integers(0, 2**63, len(cases), dtype=np.uint64),
        np.array(stage),
    )


def prepare(game: str, block: int):
    d = OUT / game / f"b{block:03d}"
    d.mkdir(parents=True, exist_ok=True)
    dest = d / "data.npz"
    engine = build(game, block)
    if dest.exists():
        return engine, dict(np.load(dest))
    seed = int(rng(895, GAMES.index(game), block).integers(2**63))
    roots = np.asarray(engine.collect(FIT, HELD, seed), np.uint64)
    tr, te = roots[:FIT], roots[FIT:]
    rr = rng(983, block, GAMES.index(game))
    roots = np.vstack((rr.permutation(tr), rr.permutation(te)))
    x, mask = engine.inputs(roots)
    args = case_panel(engine, te, game, block)
    sampled = engine.labels(roots, 2, 6, seed + 91)
    data = dict(
        roots=roots,
        x=x,
        mask=mask,
        q=sampled,
        cases=args[0],
        seats=args[1],
        keys=args[2],
        stage=args[3],
        seed=np.uint64(seed),
    )
    if game == "tictactoe":
        index = {tuple(s): i for i, s in enumerate(tic_states())}
        ix = [index[tuple(s)] for s in roots]
        data["exact"] = exact_labels(engine)[:, ix]
        data["high"] = engine.labels(roots[FIT : FIT + 96], 8, 24, seed + 319)
    staging = dest.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(staging, **data)
    staging.replace(dest)
    return engine, data


if __name__ == "__main__":
    import argparse
    import time

    p = argparse.ArgumentParser()
    p.add_argument("game", choices=GAMES)
    p.add_argument("block", type=int)
    a = p.parse_args()
    t = time.monotonic()
    _, data = prepare(a.game, a.block)
    print(a.game, a.block, data["q"].shape, time.monotonic() - t)
