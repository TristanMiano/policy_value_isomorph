"""Freeze multilayer sources and sample their own legal transitions before any reconstruction."""

from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from phase_viii_sources import OUT as ARCHIVE
from phase_viii_fit import stack
from run_inverse_value import cc_inputs, terminal_target
from policy_value_isomorph.phase_iv_game import game as ttt
from policy_value_isomorph.phase_iv_fit import collect
from policy_value_isomorph.phase_iv_source import actors
from policy_value_isomorph.phase_iv_metrics import Evaluation
from policy_value_isomorph.phase_v import (
    native,
    install_source,
    prefixes,
    seed,
    split_of,
    opening_panel,
)

OUT = Path(os.environ.get("PVI_LAYER_DEPTH_OUTPUT", ARCHIVE.parent / "layer_depth"))
METHODS = ("policy", "frequencyQ", "frequencyV", "terminalQ", "terminalV")


def network(n, widths, outputs, init):
    torch.manual_seed(init)
    layers = []
    for width in widths:
        layers.extend([nn.Linear(n, width), nn.ReLU()])
        n = width
    return nn.Sequential(*layers, nn.Linear(n, outputs))


def weights(net):
    return [
        (m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
        for m in net
        if isinstance(m, nn.Linear)
    ]


def save_weights(dst, models):
    np.savez_compressed(
        dst,
        **{
            f"{name}_{i}_{key}": arr
            for name, p in models.items()
            for i, (w, b) in enumerate(p)
            for key, arr in (("w", w), ("b", b))
        },
    )


def load_weights(path, name, depth):
    with np.load(path) as f:
        return [(f[f"{name}_{i}_w"], f[f"{name}_{i}_b"]) for i in range(depth + 1)]


def absolute(relative):
    n = (relative.shape[1] - 1) // 2
    turn = 1 - 2 * relative[:, -1:]
    return np.column_stack(
        ((relative[:, :n] - relative[:, n : 2 * n]) * turn, turn)
    ).astype("f")


def candidate_boards(x, g):
    n = x.shape[1] - 1
    actions = 9 if g == "tictactoe" else 7
    child = np.repeat(x[:, None, :], actions, axis=1)
    cell = np.arange(actions)[None, :]
    if g == "connect4":
        heights = (x[:, :n] != 0).reshape(-1, 7, 6).sum(2)
        cell = 6 * cell + np.minimum(heights, 5)
    child[np.arange(len(x))[:, None], np.arange(actions), cell] = x[:, -1, None]
    child[:, :, -1] *= -1
    return child


def source(g, b, family):
    folder = OUT / family / g / f"block_{b}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "source.npz"
    src = ARCHIVE / "sources" / g / f"block_{b}"
    depth = 2 if family == "native" else 4
    if path.exists():
        return load_weights(path, "source", depth)
    if g == "tictactoe":
        env = ttt()
        x = np.array([[*s.board, s.to_move] for s in env.states], dtype="f")
        teacher = np.load(src / "source.npz")["moves"].astype(int)
        xx = x[env.dec]
        legal = env.legal[env.dec]
    else:
        engine = native().Engine(False)
        install_source(engine, src)
        boards = sorted(
            set(prefixes(engine, 5500, np.random.default_rng(seed(g, b, 1690))))
        )
        xx = absolute(cc_inputs(boards))
        legal = (
            np.array([engine.legal(s) for s in boards])[:, None] & (1 << np.arange(7))
            != 0
        )
        teacher = engine.raw_scores(boards, 0).argmax(1)
    mask = torch.tensor(legal)
    tx = torch.tensor(xx)
    y = torch.tensor(teacher)
    net = network(
        xx.shape[1],
        [128] * 2 if family == "native" else [64] * 4,
        legal.shape[1],
        seed(g, b, 1691),
    )
    if family == "native":
        net.load_state_dict(torch.load(src / "source.pt", weights_only=True))
        epoch = None
    else:
        opt = torch.optim.Adam(net.parameters(), lr=0.002)
        for epoch in range(1, 301 if g == "tictactoe" else 61):
            for idx in torch.randperm(len(y)).split(192):
                opt.zero_grad()
                loss = nn.functional.cross_entropy(
                    net(tx[idx]).masked_fill(~mask[idx], -torch.inf), y[idx]
                )
                loss.backward()
                opt.step()
            if g == "tictactoe" and epoch % 5 == 0:
                with torch.no_grad():
                    if torch.equal(net(tx).masked_fill(~mask, -torch.inf).argmax(1), y):
                        break
    with torch.no_grad():
        logits = net(tx).masked_fill(~mask, -torch.inf)
        chosen = logits.argmax(1).numpy()
        meta = dict(
            epochs=epoch,
            n=len(y),
            teacher_matches=int((chosen == teacher).sum()),
            loss=float(nn.functional.cross_entropy(logits, y)),
        )
    if g == "tictactoe":
        payoff = env.optimal[env.dec, chosen]
        best = np.where(legal, env.optimal[env.dec], -np.inf)
        meta.update(
            optimal=int((payoff == best.max(1)).sum()),
            regret=float((best.max(1) - payoff).mean()),
            common_tie=int((chosen == best.argmax(1)).sum()),
        )
    p = weights(net)
    (folder / "source.json").write_text(json.dumps(meta))
    save_weights(path, {"source": p})
    return p


def board_data(g, b, k, family, p):
    folder = OUT / family / g / f"block_{b}"
    dest = folder / f"collection_{k}.npz"
    rng = np.random.default_rng(seed(g, b, 1692, k))
    d = SimpleNamespace(g=g, b=b, k=k, folder=folder, a=9 if g == "tictactoe" else 7)
    if g == "tictactoe":
        env = d.env = ttt()
        d.x = np.array([[*s.board, s.to_move] for s in env.states], dtype="f")
        d.legal = env.legal
        d.child = env.child
        d.scores = stack(d.x, p)[1]
        law = env.greedy(d.scores)
        if not dest.exists():
            part = env.split(b + 1900, k)
            counts, _ = collect(env.sampler(law), part, 1, b + 1900, k)
            np.savez_compressed(dest, counts=env.dense(counts), part=part)
        with np.load(dest) as f:
            d.count, d.part = f["counts"], f["part"]
        d.held = np.flatnonzero((d.part == 2) & ~env.ends)
        demonstrated = env.uniform.copy()
        train = (d.part == 0) & (d.count.sum(1) > 0)
        demonstrated[train] = d.count[train] / d.count[train].sum(1)[:, None]
        d.terminal = terminal_target(env, demonstrated)
        _, _, opps = actors(b, ARCHIVE / "sources" / g / f"block_{b}")
        d.ev = Evaluation(law, opps)
    else:
        e = d.env = native().Engine(False)
        install_source(e, ARCHIVE / "sources" / g / f"block_{b}")
        salt = seed(g, b, 1693, k)
        if not dest.exists():
            starts = [tuple(e.start())] * 64 + prefixes(e, 512, rng)
            paths = [[s] for s in starts]
            raw = Counter()
            for _ in range(43):
                ids = [i for i, path in enumerate(paths) if e.legal(path[-1])]
                if not ids:
                    break
                board = [paths[i][-1] for i in ids]
                mask = (
                    np.asarray([e.legal(s) for s in board])[:, None]
                    & (1 << np.arange(7))
                    != 0
                )
                scores = stack(absolute(cc_inputs(board)), p)[1]
                moves = np.where(mask, scores, -np.inf).argmax(1)
                for i, s, a in zip(ids, board, moves):
                    raw[s, int(a)] += 1
                    paths[i].append(tuple(e.next(s, int(a))))
            assert all(not e.legal(path[-1]) for path in paths)
            pool = sorted(set(prefixes(e, 2700, rng)))
            held = [s for s in pool if split_of(e, s, salt) == 2]
            held = [
                held[i]
                for i in rng.choice(len(held), min(320, len(held)), replace=False)
            ]
            roots = sorted({s for s, a in raw} | set(held))
            states = list(roots)
            idx = {s: i for i, s in enumerate(states)}
            edges = np.zeros((len(roots), 7), int)
            count = np.zeros_like(edges)
            for i, s in enumerate(roots):
                for a in range(7):
                    if e.legal(s) & (1 << a):
                        c = tuple(e.next(s, a))
                        if c not in idx:
                            idx[c] = len(states)
                            states.append(c)
                        edges[i, a] = idx[c]
                        count[i, a] = raw[s, a]
            np.savez_compressed(
                dest,
                states=np.array(states, dtype="u8"),
                edges=edges,
                counts=count,
                part=np.array([split_of(e, s, salt) for s in states]),
                held=np.array([idx[s] for s in held]),
                path_ids=np.array([idx[s] for path in paths for s in path]),
                offsets=np.cumsum([0] + list(map(len, paths))),
            )
        with np.load(dest) as f:
            states = [tuple(row) for row in f["states"].tolist()]
            d.child, d.count, d.part, d.held = (
                f["edges"],
                f["counts"],
                f["part"],
                f["held"],
            )
        d.x = absolute(cc_inputs(states))
        d.legal = (
            np.array([e.legal(s) for s in states])[:, None] & (1 << np.arange(7)) != 0
        )
        d.scores = stack(d.x, p)[1]
        n = len(d.count)
        tr = np.flatnonzero((d.part[:n] == 0) & (d.count.sum(1) > 0))
        d.terminal = e.terminal_returns(
            states[:n],
            seed(g, b, 1694, k),
            16,
            1,
            [states[i] for i in tr],
            d.count[tr].argmax(1).tolist(),
        )
        d.panels = [opening_panel(e, g, b, k, f) for f in (0, 1)]
    d.n = len(d.count)
    d.freq = d.count / d.count.sum(1, keepdims=True).clip(min=1)
    d.picks = np.where(d.legal, d.scores, -np.inf).argmax(1)
    seen = d.count.sum(1) > 0
    np.testing.assert_array_equal(d.count[seen].argmax(1), d.picks[: d.n][seen])
    d.roots = np.flatnonzero((d.part[: d.n] == 0) & seen)
    return d
