"""Separate sampling and planning error, and replay saved complete-game selectors."""

import argparse
import json

import numpy as np
from ix_extension_data import FIT, GAMES, OUT, build, graph, tic_states


def tic_tables(engine):
    states = tic_states()
    terminal, payments = engine.exact_parts(states)
    return graph(), terminal.astype(float), payments


def options(g, value, payments, p, seat):
    result = value[:, g.child[p], seat].copy()
    result[16:19] += payments[p, :, seat].transpose(2, 0, 1)
    return result


def uniform_tail(g, terminal, payments):
    """Expected prize with uniformly random play at every remaining decision."""
    value = terminal.copy()
    for ply in reversed(range(9)):
        p = np.flatnonzero((g.ply == ply) & ~g.end)
        legal = g.legal[p]
        for seat in (0, 1):
            value[:, p, seat] = (options(g, value, payments, p, seat) * legal).sum(
                -1
            ) / legal.sum(-1)
    return value


def short_planner(g, terminal, payments, subset):
    """Exact expectation of the finite-lookahead rule before taking any samples."""
    value = uniform_tail(g, terminal, payments)
    p = np.flatnonzero(~g.end)
    legal = g.legal[p]
    # Two further turns after the forced first action. Keep terminal values at both depths.
    for _ in range(2):
        updated = terminal.copy()
        for seat in (0, 1):
            choices = options(g, value, payments, p, seat)
            best = np.where(legal, choices, -np.inf).max(-1)
            mean = (choices * legal).sum(-1) / legal.sum(-1)
            updated[:, p, seat] = np.where((g.ply[p] % 2) == seat, best, mean)
        value = updated
    return np.stack(
        [options(g, value, payments, [j], int(g.ply[j] % 2))[:, 0] for j in subset], 1
    )


def q_errors(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """First average within each legal menu, then equally across held boards, for each reward."""
    square = ((pred - ref) ** 2 * mask).sum(-1) / mask.sum(-1)
    preferred = np.argmax(np.where(mask, pred, -np.inf), axis=-1)
    achieved = np.take_along_axis(ref, preferred[:, :, None], axis=-1)[:, :, 0]
    regret = np.where(mask, ref, -np.inf).max(-1) - achieved
    return np.stack([np.sqrt(square.mean(1)), regret.mean(1)], -1)


def calibrate(engine, data):
    g, terminal, payments = tic_tables(engine)
    index = {tuple(row): i for i, row in enumerate(tic_states())}
    held = slice(FIT, FIT + 96)
    ix = [index[tuple(s)] for s in data["roots"][held]]
    short = short_planner(g, terminal, payments, ix)
    full = data["exact"][:, held]
    low = data["q"][:, held]
    high = data["high"]
    mask = data["mask"][held]
    pairs = [(low, full), (high, full), (short, full), (low, short), (high, short)]
    return np.stack([q_errors(a, b, mask) for a, b in pairs])


def exact_player(engine, data, weights, targets) -> np.ndarray:
    """Enumerate all ordinary tic-tac-toe continuations under a saved deterministic selector."""
    g, terminal, payments = tic_tables(engine)
    # All actions are tied by increasing index. Forward in float32; validation below also
    # replays the exact compiled arithmetic used during the confirmation games.
    x = np.array(g.x, dtype=np.float32)[None]
    for i, w in enumerate(weights):
        x = x @ w[:, :, :-1].transpose(0, 2, 1) + w[:, None, :, -1]
        if i + 1 < len(weights):
            x = np.maximum(x, 0)
    actions = np.argmax(np.where(g.legal, x, -np.inf), -1)
    targets = np.array(targets, dtype=int)
    value = terminal[targets].copy()
    for ply in reversed(range(9)):
        p = np.flatnonzero((g.ply == ply) & ~g.end)
        for seat in (0, 1):
            choices = value[:, g.child[p], seat].copy()
            for i, j in enumerate(targets):
                if 16 <= j < 19:
                    choices[i] += payments[p, :, seat, j - 16]
            if seat == ply % 2:
                value[:, p, seat] = np.take_along_axis(
                    choices, actions[:, p, None], -1
                )[:, :, 0]
            else:
                value[:, p, seat] = (choices * g.legal[p]).sum(-1) / g.legal[p].sum(-1)
    index = {tuple(s): i for i, s in enumerate(tic_states())}
    return value[:, [index[tuple(s)] for s in data["cases"]], data["seats"]]


def expected_record(r, tag):
    from ix_extension_data import ANCESTORS, BUDGETS, MIDDLE

    names = list(r["sources"])
    if tag == "own":
        return r["own"]
    if tag in names:
        return r["direct"][names.index(tag)]
    kind, ancestor, *ids = tag.split("/")
    if kind in ("deep", "random_middle"):
        return r[kind][["win", "cells"].index(ancestor)]
    a = ANCESTORS.index(ancestor)
    b = BUDGETS.index(int(ids[-1]))
    return (
        r["curve"][a, b]
        if kind == "curve"
        else r["chain"][a, b, MIDDLE.index(int(ids[0]))]
    )


def verify_examples(engine, data, d) -> tuple[int, np.ndarray]:
    catalog = json.loads((d / "players.json").read_text())
    differences = []
    with np.load(d / "players.npz") as nets, np.load(d / "results.npz") as results:
        stored = {
            k: results[k]
            for k in [
                "sources",
                "own",
                "direct",
                "curve",
                "chain",
                "deep",
                "random_middle",
            ]
        }
        for tag, selector in catalog.items():
            ws = [nets[k] for k in selector["weights"]]
            targets = selector["targets"]
            expected = expected_record(stored, tag)
            replay = engine.play(
                ws, targets, data["cases"], data["seats"], data["keys"]
            )
            if not np.array_equal(replay, expected):
                raise ValueError(f"Saved selector replay diverged: {d}/{tag}")
            if d.parent.parent.name == "tictactoe" and tag in (
                "win",
                "lose",
                "fork",
                "cells",
                "prize_a",
            ):
                exact = exact_player(engine, data, ws, targets)
                differences.append(
                    exact[:, :96].mean(-1) - expected[:, :96, 0].mean(-1)
                )
    return sum(len(s["targets"]) for s in catalog.values()), np.array(differences)


def run_one(game: str, group: int) -> None:
    d = OUT / game / f"b{group:03d}"
    if not (d / "sampled" / "results.npz").exists():
        raise FileNotFoundError(d)
    dest = d / "checks.npz"
    if dest.exists():
        return
    engine = build(game, group)
    with np.load(d / "data.npz") as data:
        train = {engine.orbit(s) for s in data["roots"][:FIT]}
        held = {engine.orbit(s) for s in data["roots"][FIT:]}
        if train & held:
            raise ValueError("Training and held board symmetry groups overlap")
        uniform = engine.play(
            [], list(range(44)), data["cases"], data["seats"], data["keys"]
        )
        checks = dict(uniform=uniform)
        if game == "tictactoe":
            checks["calibration"] = calibrate(engine, data)
        if group in (1, 100):
            for arm in ["sampled", "exact"] if game == "tictactoe" else ["sampled"]:
                count, error = verify_examples(engine, data, d / arm)
                checks["replayed_" + arm] = count
                if error.size:
                    checks["enumerated_minus_played_" + arm] = error
    np.savez_compressed(dest, **checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first", type=int)
    p.add_argument("last", type=int)
    p.add_argument(
        "--replay",
        action="store_true",
        help="Redeploy every saved example on archived cases",
    )
    args = p.parse_args()
    for i in range(args.first, args.last + 1):
        for game in GAMES:
            if args.replay:
                d = OUT / game / f"b{i:03d}"
                with np.load(d / "collection.npz") as data:
                    for arm in (
                        ["sampled", "exact"] if game == "tictactoe" else ["sampled"]
                    ):
                        count, _ = verify_examples(build(game, i), data, d / arm)
                        print(game, i, arm, count, flush=True)
            else:
                run_one(game, i)
