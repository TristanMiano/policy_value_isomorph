"""Score one board with a saved detour network without a policy, planner or simulator."""

import argparse
from pathlib import Path

import numpy as np


def predict(game: str, method: str, board: str, seat: str) -> np.ndarray:
    """Rows run top to bottom. X is the player who moved first in either game."""
    rows, cols = (3, 3) if game == "tictactoe" else (6, 7)
    cells = np.array(list(board.replace("/", ""))).reshape(rows, cols)
    if not np.isin(cells, [".", "X", "O"]).all() or seat not in ("X", "O"):
        raise ValueError("use ., X and O for cells and X or O for the choosing seat")
    if game == "connect4":
        cells = cells[::-1].T
    cells = cells.ravel()
    other = "O" if seat == "X" else "X"
    x = np.r_[cells == seat, cells == other, seat == "O"].astype(np.float32)
    directory = Path(__file__).resolve().parents[1] / "experiments/inverse_value/models"
    with np.load(directory / game / (method + ".npz"), allow_pickle=False) as net:
        prefix = ""
        if method.startswith("line_"):
            from policy_value_isomorph.inverse_afterstate import features

            x = features(x[None, :], game, method in ("line_Q", "line_frequency"))[0]
            prefix = "readout."
        for i in (0, 2, 4):
            x = x @ net[f"{prefix}{i}.weight"].T + net[f"{prefix}{i}.bias"]
            if i < 4:
                x = np.maximum(x, 0)
    return x[:, 0] if prefix else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=("tictactoe", "connect4"))
    parser.add_argument(
        "method",
        choices=(
            "inverse",
            "hard",
            "soft",
            "terminal",
            "path",
            "teacher",
            "clone",
            "frequency",
            "line_V",
            "line_Q",
            "line_teacher",
            "line_frequency",
            "line_constant",
        ),
    )
    parser.add_argument(
        "board", help="row-major cells using ., X and O, optionally separated by /"
    )
    parser.add_argument("seat", choices=("X", "O"))
    parser.add_argument(
        "--legal", type=int, nargs="+", required=True, help="available zero-based moves"
    )
    args = parser.parse_args()
    scores = predict(args.game, args.method, args.board, args.seat)
    legal = sorted(set(args.legal))
    if min(legal) < 0 or max(legal) >= len(scores):
        parser.error("legal move outside this game's action range")
    print("scores", {a: round(float(scores[a]), 6) for a in legal})
    print("chosen move", legal[int(scores[legal].argmax())])
