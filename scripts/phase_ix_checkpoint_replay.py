"""Replay the fixed review selection by moving probability forward into terminal boards."""

import json
import numpy as np
from phase_ix_game import OUT
from phase_ix_replay import replay


def forward_evaluator():
    """Use the archived terminal table and actual moves, with equal weight on each seat."""
    with np.load(OUT / "panels" / "ordinary_100.npz") as saved:
        ids = saved["board_ids"]
        prizes = saved["terminal"]

    def forward(game, partition, choices, targets):
        np.testing.assert_array_equal(game.ids[game.end], ids)
        n_targets, n_boards = choices.shape
        offset = np.arange(n_targets)[:, None] * n_boards
        base = np.arange(n_boards)
        results = np.zeros((n_targets, 2, 3))
        for seat in range(2):
            held = (
                (~game.end) & (partition == 2) & (game.ply > 0) & (game.ply % 2 == seat)
            )
            for population in range(2):
                mass = np.zeros((n_targets, n_boards))
                if population == 0:
                    mass[:, 0] = 1.0
                else:
                    mass[:, held] = 1.0 / held.sum()
                for depth in range(9):
                    parents = base[(game.ply == depth) & ~game.end]
                    if depth % 2 == seat:
                        children = game.child[parents, choices[:, parents]]
                        moved = np.bincount(
                            (offset + children).ravel(),
                            weights=mass[:, parents].ravel(),
                            minlength=n_targets * n_boards,
                        )
                        mass += moved.reshape(mass.shape)
                    else:
                        # Every legal opponent move receives equal probability. Several parents
                        # can reach the same child, hence the sum over incoming probability.
                        amount = mass[:, parents] / game.legal[parents].sum(1)
                        for action in range(9):
                            take = game.legal[parents, action]
                            children = game.child[parents[take], action]
                            moved = np.bincount(
                                (offset + children).ravel(),
                                weights=amount[:, take].ravel(),
                                minlength=n_targets * n_boards,
                            )
                            mass += moved.reshape(mass.shape)
                terminal = mass[:, game.end]
                np.testing.assert_allclose(terminal.sum(1), 1.0, atol=1e-12, rtol=0)
                outcomes = prizes[0, :, seat]
                results[:, population, 0] += 0.5 * (
                    terminal * prizes[targets, :, seat]
                ).sum(1)
                results[:, population, 1] += 0.5 * (terminal * (outcomes > 0)).sum(1)
                results[:, population, 2] += 0.5 * (terminal * (outcomes == 0)).sum(1)
        return results

    return forward


if __name__ == "__main__":
    audit = replay(evaluate=forward_evaluator())
    audit["largest_absolute_difference"] = max(x[1] for x in audit["comparisons"])
    path = OUT / "checkpoint_j" / "forward_replay.json"
    path.write_text(json.dumps(audit, indent=2) + "\n")
    print(audit["example_players"], audit["largest_absolute_difference"])
