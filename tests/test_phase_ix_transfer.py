"""Evidence-specific regression checks for counterfactual reward and held-board comparisons."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase_ix_game import graph, rewards, solve, starts


def test_ordinary_and_nine_placement_references():
    for fixed, decisions, terminals in ((False, 4520, 958), (True, 5920, 126)):
        g = graph(fixed)
        names, _, r = rewards(g)
        assert g.end.sum() == terminals and (~g.end).sum() == decisions
        q, exact = solve(g, r)
        _, random = solve(g, r, random=True)
        assert (exact[:, 0] >= random[:, 0] - 1e-12).all()
        assert not q[:, ~g.legal].any()
        np.testing.assert_allclose(r[names.index("lose")], -r[names.index("win")])
        if fixed:
            np.testing.assert_allclose(exact[4:6, 0], random[4:6, 0])
            np.testing.assert_array_equal(r[4, g.end], 1)


def test_shared_starts_and_symmetry_holdouts():
    a, b = graph(False), graph(True)
    pa, pb = a.split(135, 1), b.split(135, 1)
    lookup = dict(zip(b.ids, pb))
    np.testing.assert_array_equal(pa, [lookup[i] for i in a.ids])
    for g, part in ((a, pa), (b, pb)):
        u = np.unique(np.column_stack([g.orbit, part]), axis=0)
        assert len(u) == len(np.unique(g.orbit))
        weights = starts(g, part)
        np.testing.assert_allclose(weights.sum(1), 0.5)
        assert not weights[1, (part != 2) | g.end].any() and not weights[1, 0].any()


def test_fresh_targets_and_board_sufficiency():
    small, large = graph(False), graph(True)
    names, groups, r = rewards(small, 1007)
    assert len(names) == 28 and groups[-4:] == ["connected"] * 2 + ["opposite"] * 2
    assert len(rewards(small, 1007, True)[0]) == 24
    assert np.max(abs(r)) <= 1 + 1e-12
    _, _, other = rewards(large, 1007)
    ix = np.flatnonzero(small.end & (small.ply == 9))
    src = {int(v): i for i, v in enumerate(large.ids)}
    np.testing.assert_allclose(r[:, ix], other[:, [src[int(v)] for v in small.ids[ix]]])


def test_frozen_reader_uses_only_activities_and_legal_outputs():
    import torch
    from phase_ix_fit import Bank, tensor
    from phase_ix_evaluate import Evaluator
    from phase_ix_readout import train_readers

    game = graph()
    part = game.split(135, 0)
    _, _, reward = rewards(game)
    evaluator = Evaluator(game, reward[:1], part)
    source = Bank(1, [10, 3, 9], 135)
    before = [p.detach().clone() for p in source.parameters()]
    hidden = source(tensor(game.x)[None], hidden=True)[0][0]
    fitting = np.flatnonzero((part == 0) & ~game.end)[:32]
    held = np.flatnonzero((part == 2) & ~game.end)
    # A constant representation cannot supply board-dependent scores.
    constant = hidden[:1].expand_as(hidden)
    chosen = []

    def capture(moves, targets):
        chosen.append(moves.detach().cpu().numpy())
        return np.zeros((len(targets), 2, 3))

    evaluator.evaluate = capture
    train_readers(
        constant,
        evaluator,
        fitting,
        held,
        [0],
        135,
        0,
        0,
        budgets=(32,),
        starts=(0,),
        steps=2,
    )
    _, inverse = np.unique(game.legal, axis=0, return_inverse=True)
    for picks in chosen:
        for m in np.unique(inverse):
            rows = np.flatnonzero(inverse == m)
            assert np.unique(picks[0, rows]).size == 1
        assert game.legal[~game.end, picks[0, ~game.end]].all()
    for original, parameter in zip(before, source.parameters()):
        assert torch.equal(original, parameter) and parameter.grad is None


def test_shuffled_legal_payoffs_preserve_the_action_distributions():
    from phase_ix_scramble import shuffled_values

    small = graph()
    _, _, r = rewards(small)
    q, _ = solve(small, r[:2])
    rows = np.flatnonzero((small.split(187, 1) == 0) & ~small.end)[:128]
    changed, moved, total = shuffled_values(
        q, small.legal, rows, np.random.default_rng(8471)
    )
    assert 0 < moved <= total == small.legal[rows].sum()
    for action in range(9):
        subset = rows[small.legal[rows, action]]
        np.testing.assert_equal(
            np.sort(q[:, subset, action], axis=1),
            np.sort(changed[:, subset, action], axis=1),
        )
    rest = np.setdiff1d(np.arange(len(small.cells)), rows)
    np.testing.assert_array_equal(q[:, rest], changed[:, rest])
