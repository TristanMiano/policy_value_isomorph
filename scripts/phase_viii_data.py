"""Paired decision boards, candidate boards, training labels and evaluator-only concepts."""

from types import SimpleNamespace

import numpy as np
import torch

from phase_viii_sources import OUT
from run_inverse_value import cc_inputs, terminal_target
from policy_value_isomorph.inverse_afterstate import features, lines
from policy_value_isomorph.phase_iv_game import game as small_game
from policy_value_isomorph.phase_iv_fit import masks
from policy_value_isomorph.phase_iv_source import actors
from policy_value_isomorph.phase_iv_metrics import Evaluation
from policy_value_isomorph.neural_game_control import network, policy_tensors
from policy_value_isomorph.phase_v import native, install_source, opening_panel, seed
from policy_value_isomorph.phase_v_study import masks as large_masks


def data(game, block, split, folder=None):
    d = SimpleNamespace(game=game, block=block, split=split)
    folder = folder or OUT / "sources" / game / f"block_{block}"
    rng = np.random.default_rng(seed(game, block, 810, split))
    if game == "tictactoe":
        b = small_game()
        d.b = b
        archived = (folder / "baseline.npz").exists()
        d.logits, source, opponents = actors(block + (21100 if archived else 0), folder)
        d.ev = Evaluation(source["fixed"], opponents)
        orig = source["fixed"]
        if (folder / f"data_{split}.npz").exists():
            archive = np.load(folder / f"data_{split}.npz")
            d.count, d.part = archive["counts"], archive["partition"]
        else:
            archive = np.load(folder / "baseline.npz")
            d.count, d.part = b.dense(archive[f"fixed_{split}_counts"]), b.split(block, split)
        cells = np.array([s.board for s in b.states]) * b.side[:, None]
        d.input = np.column_stack([cells == 1, cells == -1, b.side == -1]).astype("f")
        d.legal = b.legal
        d.test = np.flatnonzero((d.part == 2) & ~b.ends)
        d.trV, d.vaV = [b.dense(m) for m in masks(d.part, "V")[:2]]
        frequency = b.uniform.copy()
        tr = d.part == 0
        frequency[tr] = orig[tr]
        d.path = terminal_target(b, frequency)
        d.constant = terminal_target(b, np.full_like(orig, np.sqrt(0.5)))
        d.stop = b.ends[b.child]
        d.child = b.child
        d.outcomes = np.column_stack([b.endings(orig, orig), b.endings(b.uniform, b.uniform)])
        d.childlegal = d.legal
        d.childlogits = d.logits
        pnet = network(10, 9)
        pnet.load_state_dict(torch.load(folder / "source.pt", weights_only=True))
        px = policy_tensors(b.states)[0]
        with torch.no_grad():
            d.policy = [pnet[:2](px).numpy(), pnet[:4](px).numpy()]
        d.guarantee = b.optimal
        d.unique = list(range(b.n))
    else:
        e = native().Engine(False)
        sd = install_source(e, folder)
        d.e = e
        archive = np.load(folder / f"data_{split}_0.npz")
        roots = [tuple(s) for s in archive["states"].tolist()]
        d.roots = roots
        d.count, d.part = archive["counts"], archive["partition"]
        d.test = archive["test"][archive["equal"] > 0]
        d.input = cc_inputs(roots)
        d.legal = np.array([e.legal(s) for s in roots])[:, None] & (1 << np.arange(7)) != 0
        _, (d.trV, d.vaV) = large_masks(e, roots, d.part, d.legal, d.count)
        tr = np.flatnonzero((d.part == 0) & (d.count.sum(1) > 0))
        salt = seed(game, block, 811, split)
        d.path = e.terminal_returns(
            roots, salt, 16, 1, [roots[i] for i in tr], d.count[tr].argmax(1).tolist()
        )
        d.constant = e.terminal_returns(roots, salt, 16, 3, [], [])
        d.logits = e.raw_scores(roots, 0)
        d.child = np.zeros_like(d.count)
        keys = {tuple(e.start()): 0}
        for i, a in zip(*np.where(d.legal)):
            state = tuple(e.next(roots[i], int(a)))
            d.child[i, a] = keys.setdefault(state, len(keys))
        d.unique = list(keys)
        d.childlegal = np.array([e.legal(s) for s in keys])[:, None] & (1 << np.arange(7)) != 0
        d.stop = ~d.childlegal.any(1)[d.child]
        d.outcomes = e.ending_chances(d.unique, salt + 1, 24)
        codes = e.features(d.unique, True, 0)
        terms = np.where(codes >= 0, sd["source"][codes.clip(min=0)], 0)
        terms[~d.childlegal] = 0
        d.policy = [terms.reshape(len(keys), -1).astype("f")]
        d.childlogits = e.raw_scores(d.unique, 0)
        np.testing.assert_allclose(terms.sum(-1)[d.childlegal], d.childlogits[d.childlegal], atol=1e-5)
        d.pairs = [opening_panel(e, game, block, split, f) for f in (0, 1)]
    archive.close()
    d.tr = d.legal & ((d.part == 0) & (d.count.sum(1) > 0))[:, None]
    d.va = d.legal & ((d.part == 1) & (d.count.sum(1) > 0))[:, None]
    d.trV &= d.tr
    d.vaV &= d.va
    d.freq = d.count / d.count.sum(1, keepdims=True).clip(min=1)
    d.pick = np.where(d.legal, d.logits, -np.inf).argmax(1)
    d.fx = np.concatenate(
        [features(x, game, True) for x in np.array_split(d.input, max(1, len(d.input) // 128))]
    )
    d.actions = d.legal.shape[1]
    d.cells = (d.input.shape[1] - 1) // 2
    held = np.zeros_like(d.tr)
    held[d.test] = d.legal[d.test]

    def choose(mask):
        ids = np.flatnonzero(mask)
        return rng.choice(ids, min(1700, len(ids)), replace=False)

    d.probes = [choose(d.trV), choose(held)]
    return d


def concepts(d, edge):
    """One candidate move and its successor. Absolute seats and mover-relative features."""
    i, a = np.divmod(edge, d.actions)
    out = d.outcomes[d.child[i, a]]
    n = d.cells
    x = d.fx[i, a]
    mine = x[:, :n]
    other = x[:, n : 2 * n]
    seat = d.input[i, -1].astype(int)
    groups, _ = lines(d.game)
    m, o = mine[:, groups].sum(2), other[:, groups].sum(2)
    length = groups.shape[1]
    names = [
        "copy_X",
        "copy_draw",
        "copy_O",
        "uniform_X",
        "uniform_draw",
        "uniform_O",
        "uniform_mover",
        "uniform_other",
        "favorite",
        "stop",
        "seat_O",
        "pieces",
        "own_open_line",
        "other_open_line",
        "own_complete",
        "center_move",
    ]
    center = [4] if d.game == "tictactoe" else [3]
    values = [
        *out.T,
        out[np.arange(len(i)), 3 + 2 * seat],
        out[np.arange(len(i)), 5 - 2 * seat],
        d.pick[i] == a,
        d.stop[i, a],
        seat,
        (mine + other).sum(1),
        ((m == length - 1) & (o == 0)).sum(1),
        ((o == length - 1) & (m == 0)).sum(1),
        (m == length).sum(1),
        np.isin(a, center),
    ]
    for name, cols in (("move", np.eye(d.actions)[a]), ("own_cell", mine), ("other_cell", other)):
        names.extend(f"{name}_{j}" for j in range(cols.shape[1]))
        values.extend(cols.T)
    return names, np.stack(values, axis=1).astype("d")
