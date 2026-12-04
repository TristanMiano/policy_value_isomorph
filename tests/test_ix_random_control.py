"""Independent checks of random reward timing, opponent sampling, and training labels."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ix_extension_data import OUT as HISTORICAL, build
from ix_random_control import GAMES, map_keys
from ix_random_records import available, pack, read_group

MASK = 2**64 - 1


def test_archived_replication_reads_without_loose_files(tmp_path):
    for group in range(148, 164):
        np.savez_compressed(tmp_path / f"b{group:03d}.npz", values=[group])
    pack(tmp_path, 148)
    loose = tmp_path / "b163.npz"
    loose.unlink()
    assert available(loose)
    with read_group(loose) as record:
        np.testing.assert_array_equal(record["values"], [163])


def scramble(value):
    value &= MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def choices(engine, board):
    bits = engine.moves(board)
    return [i for i in range(bits.bit_length()) if bits & (1 << i)]


def pick(actions, key):
    return actions[((scramble(key) & 0xFFFFFFFF) * len(actions)) >> 32]


def path_prizes(engine, states, seat, keys):
    """Direct polynomial in all successor prizes, with the last state paid in full."""
    assert not engine.moves(states[-1])
    values = np.zeros(32)
    values[0] = engine.winner(states[-1]) * (1 - 2 * seat)
    for i, (first, second, turn) in enumerate(states):
        board_key = scramble(
            first
            ^ scramble(second ^ 0x709AD150ACB6248B)
            ^ scramble(0xBC2F4398D16942CD + 2 * turn + seat)
        )
        draws = np.array(
            [2 * ((scramble(board_key ^ k) >> 11) / 2**53) - 1 for k in keys]
        )
        ending = i == len(states) - 1
        if ending:
            values[1:16] = draws[:15]
        values[16:] += 0.8**i * (1 if ending else 0.6) * draws[15:]
    return values


def manual_labels(engine, root, action, seat, keys):
    child = engine.step(root, action)
    if not engine.moves(child):
        return path_prizes(engine, [child], seat, keys)
    means = []
    for reply in range(2):
        key = scramble(
            419 ^ scramble(root[0] + scramble(root[1] + root[2])) ^ scramble(3 + reply)
        )
        next_board = engine.step(child, pick(choices(engine, child), key))
        if not engine.moves(next_board):
            means.append(path_prizes(engine, [child, next_board], seat, keys))
            continue
        candidates = []
        for follow in choices(engine, next_board):
            leaf = engine.step(next_board, follow)
            returns = []
            for path_id in range(3):
                path = [child, next_board, leaf]
                path_key = scramble(key + 1983 + path_id)
                while actions := choices(engine, path[-1]):
                    path_key = scramble(path_key + 131)
                    path.append(engine.step(path[-1], pick(actions, path_key)))
                returns.append(path_prizes(engine, path, seat, keys))
            candidates.append(np.mean(returns, axis=0))
        means.append(np.max(candidates, axis=0))
    return np.mean(means, axis=0)


@pytest.mark.skipif(
    sys.platform != "linux", reason="The study simulator uses OpenMP on Linux"
)
@pytest.mark.parametrize("game", GAMES)
def test_planning_and_deployment_prize_each_visited_state(game):
    engine = build(game, 100)
    with np.load(HISTORICAL / game / "b100" / "collection.npz") as data:
        roots = data["cases"][:2].tolist()
        if game == "reversi4":
            roots.append(
                next(s for s in data["roots"].tolist() if choices(engine, s) == [16])
            )
    keys = map_keys(game, 100, "fixed").tolist()
    labels = engine.random_labels(roots, 2, 3, 419, keys)
    for i, root in enumerate(roots):
        for action in choices(engine, root):
            expected = manual_labels(engine, root, action, root[2], keys)
            np.testing.assert_allclose(
                labels[:, i, action], expected, rtol=0, atol=5e-7
            )
    seats = [r[2] for r in roots]
    plays = engine.play([], list(range(32)), roots, seats, [319] * len(roots), keys)
    for i, (root, seat) in enumerate(zip(roots, seats)):
        path = []
        board = root
        while actions := choices(engine, board):
            key = (scramble(319 + 247) if board[2] == seat else 319) + 193 * len(path)
            board = engine.step(board, pick(actions, key))
            path.append(board)
        np.testing.assert_allclose(
            plays[:, i, 0], path_prizes(engine, path, seat, keys), rtol=0, atol=5e-7
        )
        np.testing.assert_equal(plays[:, i, 2], len(path))
