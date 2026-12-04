"""Check reward semantics, the planning horizon, and case-to-group accounting."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ix_extension_archive import summarize_cases
from ix_extension_calibrate import short_planner, tic_tables
from ix_extension_data import OUT, build, exact_labels, graph, rewards, solve
from ix_extension_reward_similarity import group_measures
from policy_value_isomorph.connect_four import ConnectFourState


def test_same_game_reward_ordering_and_payment_distance():
    outcomes = np.array([1, 1, 0, -1, 1, -1, -1, -1])
    seats = np.repeat([0, 1], 4)
    games = np.zeros((4, 8, 3))
    games[:, :, 1] = outcomes
    games[:, :, 0] = np.stack([outcomes, -outcomes, outcomes == 0, 0.25 * outcomes])
    own = np.zeros((4, 8, 5))
    own[0, :6, 1] = 12
    own[1, :6, 1] = 4
    m = group_measures(games, seats, own)
    np.testing.assert_allclose(m["win_loss"], [100, 0, 50, 100])
    np.testing.assert_allclose(m["all_outcomes"], [100, 0, 45, 100])
    np.testing.assert_array_equal(m["ties"], [0, 0, 100, 0])
    np.testing.assert_array_equal(m["pair_counts"], [[2, 5], [3, 3]])
    np.testing.assert_array_equal(
        m["win_loss_pair_counts"][:, 2], [[0, 2, 0], [0, 3, 0]]
    )
    np.testing.assert_allclose(m["absolute_error"], [0, 1.75, 1, 0.75 * 7 / 8])
    np.testing.assert_array_equal(m["win_rate_difference"], [0, -50, -75, -75])


def test_archived_case_totals_and_primary_repetitions():
    d = OUT / "connect4" / "b100"
    with (
        np.load(d / "collection.npz") as c,
        np.load(d / "sampled" / "results.npz") as full,
        np.load(d / "sampled" / "group.npz") as g,
    ):
        strata = 2 * c["stage"] + c["seats"]
        np.testing.assert_equal(summarize_cases(full["own"], strata), g["own"])
        np.testing.assert_equal(g["direct"][..., 1:4].sum(-1), 16)
        # Independent labels are re-drawn once per group, and methods share the same case keys.
        assert (
            len(set(c["keys"])) == 128 and len({tuple(s) for s in c["roots"]}) == 1216
        )
        assert len({tuple(s) for s in c["cases"][:96]}) == 96
        assert not {tuple(s) for s in c["roots"][:1024]} & {
            tuple(s) for s in c["cases"][:96]
        }


def test_enumeration_matches_independent_saved_player_calculation():
    d = OUT / "tictactoe" / "b100"
    # Catalog order is win, lose, random prizes A, fork, raw cells for this check.
    ids = [0, 1, 14, 16, 32]
    with np.load(d / "checks.npz") as independently_evaluated:
        for arm in ("sampled", "exact"):
            with (
                np.load(d / arm / "enumerated.npz") as exact,
                np.load(d / arm / "group.npz") as data,
            ):
                sampled = data["direct"][ids, :, :6, 0].sum(-1) / 96
                np.testing.assert_allclose(
                    exact["held96"][ids] - sampled,
                    independently_evaluated["enumerated_minus_played_" + arm],
                    atol=1e-7,
                    rtol=0,
                )
                assert exact["refitted_case_differences"] == 0


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="The native research simulator uses a Linux OpenMP C++ toolchain",
)
def test_tic_reference_and_truncated_horizon():
    engine = build("tictactoe", 100)
    g, terminal, flow = tic_tables(engine)
    _, _, old = rewards(graph(), 3100)
    ix = list(range(16)) + list(range(32, 44))
    np.testing.assert_allclose(terminal[ix], old, atol=1e-7)
    reference, _ = solve(g, old)
    exact = exact_labels(engine)
    np.testing.assert_allclose(exact[ix], reference, atol=1e-6)
    selected = np.flatnonzero((g.ply >= 6) & ~g.end)
    short = short_planner(g, terminal, flow, selected)
    mask = g.legal[selected]
    np.testing.assert_allclose(short[:, mask], exact[:, selected][:, mask], atol=1e-6)


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="The native research simulator uses a Linux OpenMP C++ toolchain",
)
def test_connect_four_threats_and_actual_rules():
    engine = build("connect4", 100)
    rng = np.random.default_rng(1723)
    for _ in range(15):
        board = ConnectFourState.initial()
        s = engine.initial()
        while not board.is_terminal():
            legal = board.legal_moves()
            assert sum(1 << a for a in legal) == engine.moves(s)
            for side in (0, 1):
                trial = ConnectFourState(board.board, 1 - 2 * side)
                expected = 0
                for a in legal:
                    after = trial.apply_move(a)
                    if after.winner() == trial.to_move:
                        for i, (p, q) in enumerate(zip(board.board, after.board)):
                            if p != q:
                                expected |= 1 << (7 * a + 5 - i // 7)
                assert engine.threats(s, side) == expected
            a = int(rng.choice(legal))
            board = board.apply_move(a)
            s = engine.step(s, a)
        assert engine.moves(s) == 0 and engine.winner(s) == board.terminal_return(1)


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="The native research simulator uses a Linux OpenMP C++ toolchain",
)
def test_reversi_pass_preserves_pieces_and_terminal_rewards():
    sim = build("reversi4", 100)
    with np.load(OUT / "reversi4" / "b100" / "collection.npz") as d:
        passes = [s.tolist() for s in d["roots"] if sim.moves(s) == 1 << 16]
    assert passes
    s = passes[0]
    c = sim.step(s, 16)
    assert c[:2] == s[:2] and c[2] == 1 - s[2] and sim.moves(c) not in (0, 1 << 16)
    all_one = [65535, 0, 1]
    terminal, _ = sim.exact_parts([all_one])
    np.testing.assert_equal(terminal[0, 0], [1, -1])
    np.testing.assert_equal(terminal[1, 0], [-1, 1])
    np.testing.assert_equal(terminal[4, 0], [1, 1])
