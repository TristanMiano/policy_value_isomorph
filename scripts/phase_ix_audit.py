"""Independent game enumeration, symmetry/scale checks and replay of deterministic fixtures."""

import json
from functools import lru_cache
import numpy as np
import torch
from phase_ix_game import OUT, graph, rewards, solve, digest
from phase_ix_evaluate import Evaluator
from phase_ix_fit import tensor
from policy_value_isomorph.tictactoe import TicTacToeState, WIN_LINES


def check(fixed):
    g = graph(fixed)
    names, groups, r = rewards(g)
    q, opt = solve(g, r)
    assert len(g.cells) == (6046 if fixed else 5478)
    idx = {tuple(row): i for i, row in enumerate(g.cells.tolist())}

    @lru_cache(None)
    def tree(board, side):
        pos = idx[board]
        s = (1 - side) // 2
        state = TicTacToeState(board, side)
        legal = (
            [i for i, a in enumerate(board) if a == 0] if fixed else state.legal_moves()
        )
        assert legal == np.flatnonzero(g.legal[pos]).tolist()
        if not legal:
            return r[:, pos].copy()
        children = []
        for a in legal:
            child = list(board)
            child[a] = side
            children.append(tree(tuple(child), -side))
        vals = np.stack(children, 1)
        actual = vals.mean(1)
        actual[:, s] = vals[:, :, s].max(1)
        np.testing.assert_allclose(vals[:, :, s], q[:, pos, legal], atol=1e-10)
        return actual

    np.testing.assert_allclose(tree((0,) * 9, 1), opt[:, 0, :], atol=1e-10)
    assert tree.cache_info().currsize == len(g.cells)
    part = g.split(1, 0)
    for o in np.unique(g.orbit):
        assert np.ptp(part[g.orbit == o]) == 0
    ev = Evaluator(g, r, part)
    picks = np.where(g.legal, q, -np.inf).argmax(2)
    numpy_play = ev.cpu(picks, np.arange(len(r)))
    np.testing.assert_allclose(numpy_play[:, :, 0], ev.reference[:, :, 1], atol=1e-10)
    np.testing.assert_allclose(
        ev.evaluate(tensor(picks, torch.long), np.arange(len(r))), numpy_play, atol=3e-6
    )
    # Compare every reward pair under each D4 transform and positive affine calibration.
    ids = np.flatnonzero(g.end)
    grid = np.arange(9).reshape(3, 3)
    maps = [np.rot90(a, k).ravel() for a in (grid, grid[:, ::-1]) for k in range(4)]
    raw = r[:, ids].reshape(len(r), -1)

    def unit(x):
        v = x - x.mean(1, keepdims=True)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-15)

    z = unit(raw)
    equiv = []
    for it, m in enumerate(maps):
        mapped = [idx[tuple(c[m])] for c in g.cells[ids]]
        oth = r[:, mapped].reshape(raw.shape)
        c = z @ unit(oth).T
        for i, j in zip(*np.where(np.abs(c) > 1 - 1e-11)):
            if i < j:
                equiv.append(
                    [
                        names[i],
                        names[j],
                        it,
                        int(np.sign(c[i, j])),
                        bool(np.allclose(raw[i], oth[j])),
                    ]
                )
    best = ((q >= np.where(g.legal, q, -np.inf).max(2)[:, :, None] - 1e-10) & g.legal)[
        :, ~g.end
    ]
    agreement = np.array([np.all(best == b, axis=2).mean(1) for b in best])
    ends = g.cells[ids][:, WIN_LINES].sum(2)
    data = dict(
        boards=len(g.cells),
        decisions=int((~g.end).sum()),
        terminals=len(ids),
        double_line_seats=int(((ends == 3).any(1) & (ends == -3).any(1)).sum()),
        names=names,
        payoff_hash=digest(raw),
        equivalences=equiv,
        optimal_set_agreement=agreement.tolist(),
        reference=ev.reference.tolist(),
        population=["empty", "held_b1_s0"],
        reference_columns=["uniform", "optimal"],
    )
    np.savez_compressed(
        OUT / ("registry_nine.npz" if fixed else "registry_ordinary.npz"),
        boards=g.ids[ids],
        terminal=r[:, ids],
        optimal_start=opt[:, 0],
    )
    return data


if __name__ == "__main__":
    result = {str(k): check(k) for k in (False, True)}
    (OUT / "game_audit.json").write_text(json.dumps(result, indent=1))
    print([(r["boards"], r["decisions"], r["terminals"]) for r in result.values()])
