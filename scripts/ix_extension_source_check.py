"""Measure how closely original teachers fit their own reward before interpreting reuse."""

import argparse
import time
import numpy as np
from ix_extension_data import FIT, GAMES, OUT


def diagnose(game: str, block: int, arm: str) -> None:
    d = OUT / game / f"b{block:03d}"
    destination = d / arm / "source_diagnostics.npz"
    if destination.exists():
        return
    with np.load(d / "data.npz") as data, np.load(d / arm / "single.npz") as trained:
        x = data["x"][FIT:][None]
        mask = data["mask"][FIT:]
        seats = data["seats"]
        for j in range(5):
            x = x @ trained[f"w{j}"] + trained[f"b{j}"]
            if j < 4:
                x = np.maximum(x, 0)
        choice = np.where(mask, x, -np.inf).argmax(-1)
        q = data["exact" if arm == "exact" else "q"][:32, FIT:]
        best = np.where(mask, q, -np.inf).max(-1)
        chosen = np.take_along_axis(q, choice[:, :, None], axis=-1)[:, :, 0]
        average = (q * mask).sum(-1) / mask.sum(-1)
        record = dict(
            label_gap=(best - chosen).mean(-1),
            uniform_label_gap=(best - average).mean(-1),
        )
        if game == "tictactoe":
            by_board = {tuple(s): i for i, s in enumerate(data["roots"][FIT:])}
            ix = [by_board[tuple(s)] for s in data["cases"][:96]]
            assert np.all(seats[:96] == data["cases"][:96, 2])
            exact = data["exact"][:32, FIT:]
            record["optimal_prize"] = (
                np.where(mask, exact, -np.inf).max(-1)[:, ix].mean(-1)
            )
            record["exact_gap"] = (
                np.where(mask, exact, -np.inf).max(-1)
                - np.take_along_axis(exact, choice[:, :, None], -1)[:, :, 0]
            ).mean(-1)
    np.savez_compressed(destination, **record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("begin", type=int)
    p.add_argument("end", type=int)
    p.add_argument("--follow", action="store_true")
    a = p.parse_args()
    for b in range(a.begin, a.end + 1):
        for game in GAMES:
            for arm in ["sampled", "exact"] if game == "tictactoe" else ["sampled"]:
                path = OUT / game / f"b{b:03d}" / arm / "results.npz"
                while a.follow and not path.exists():
                    time.sleep(5)
                diagnose(game, b, arm)
