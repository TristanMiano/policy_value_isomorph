import numpy as np
import pytest
import torch

from policy_value_isomorph.inverse_afterstate import features
from policy_value_isomorph.inverse_value import Transitions, components, continuation


def test_return_uses_next_mover_sign_terminal_counts_and_no_illegal_padding():
    # At the root, the second action terminates. The first gives the opponent
    # one legal action; the following board is again the first player's turn.
    edges = {"root": ["op", "end"], "op": ["again"], "again": ["end", "end"], "end": []}
    states = list(edges)
    raw = np.array([[1, 3], [2, 90], [3, 1], [10, 10]], dtype=np.float32)
    graph = Transitions.build(
        states,
        np.array([[0, 4], [1, 0], [1, 0], [0, 0]]),
        lambda s: raw[[states.index(i) for i in s]],
        lambda s: np.arange(2) < len(edges[s]),
        lambda s, a: edges[s][a],
    )
    q = torch.nn.Identity()
    rows = np.array([0, 0])
    act = torch.tensor([0, 1])
    got = components(q, q, graph, rows, act, "terminal")
    np.testing.assert_allclose(
        got.numpy(), [(1 + 0.9 * 2) ** 2, (3 - 1) ** 2], rtol=1e-6
    )
    got = components(q, q, graph, rows, act, "hard")
    # The uniformly explored non-expert action only has a zero label.
    assert got[0].item() == pytest.approx(0.5 * (1 - 0.81 * 3) ** 2, rel=1e-6)
    # The terminating expert move carries both the expert and exploration labels.
    assert got[1].item() == pytest.approx(0.5 * (2 * (3 - 1) ** 2 + 3**2))
    assert (
        continuation(
            torch.tensor([[4.0, 7.0]]), torch.tensor([[False, False]]), "soft"
        ).item()
        == 0
    )


@pytest.mark.parametrize("game,n,actions", [("tictactoe", 9, 9), ("connect4", 42, 7)])
def test_shared_afterboard_features_preserve_only_legal_placement_and_geometry(
    game, n, actions
):
    # Two different candidate moves produce the same resulting board.
    x = np.zeros((2, 2 * n + 1), np.float32)
    j = 1 if game == "tictactoe" else 6
    x[0, 0] = 1
    x[1, j] = 1
    x[:, n + 2 * j] = 1
    v = features(x, game, False)
    q = features(x, game, True)
    np.testing.assert_array_equal(v[0, 1], v[1, 0])
    assert not np.array_equal(q[0, 1], q[1, 0])
    assert v[0, 1, :n].sum() == 2
    assert q.shape[2] - v.shape[2] == actions
