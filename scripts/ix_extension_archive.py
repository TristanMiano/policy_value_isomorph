"""Preserve all independent results by player, target, seat and board stage."""

import argparse
import time
import numpy as np
from ix_extension_data import GAMES, MIDDLE, OUT
from ix_extension_calibrate import run_one as verify
from ix_extension_allocate import primary

PLAYED = ("own", "direct", "curve", "chain", "deep", "random_middle")


def summarize_cases(result: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Sums of prize, wins, draws, losses and moves, over each of eight 16-game strata."""
    out = []
    for stage_seat in range(8):
        games = result[..., strata == stage_seat, :]
        if games.shape[-2] != 16:
            raise ValueError("Unequal stage and seat coverage")
        verdict = games[..., 1]
        out.append(
            np.stack(
                [
                    games[..., 0].sum(-1, dtype=float),
                    (verdict == 1).sum(-1),
                    (verdict == 0).sum(-1),
                    (verdict == -1).sum(-1),
                    games[..., 2].sum(-1),
                ],
                -1,
            )
        )
    return np.stack(out, -2)


def archive(game: str, group: int) -> None:
    d = OUT / game / f"b{group:03d}"
    arms = ["sampled", "exact"] if game == "tictactoe" else ["sampled"]
    if all((d / arm / "group.npz").exists() for arm in arms):
        return
    verify(game, group)
    with np.load(d / "data.npz") as src:
        meta = {k: src[k] for k in ["roots", "cases", "seats", "keys", "stage", "seed"]}
    np.savez_compressed(d / "collection.npz", **meta)
    strata = meta["stage"] * 2 + meta["seats"]
    for arm in arms:
        with np.load(d / arm / "results.npz") as raw:
            records = {k: raw[k] for k in raw.files if k not in PLAYED}
            for name in PLAYED:
                records[name] = summarize_cases(raw[name], strata)
            rawdirect = raw["direct"][[0, 1, 16, 32], 40:, :96]
            rawchain = raw["chain"][[0, -1], 1, :, 8:, :96]
            records.update(
                primary=primary(raw),
                reserved_direct_cases=rawdirect,
                reserved_middle_cases=rawchain,
            )
            # This exact equality checks the archive against the released primary population.
            direct = records["direct"][:, 40:, :6, 0].sum((1, 2)) / (96 * 4)
            chain = records["chain"][:, 1, :, 8:, :6, 0].sum((1, 2, 3)) / (
                96 * 4 * len(MIDDLE)
            )
            np.testing.assert_allclose(
                records["primary"],
                [
                    direct[0] - direct[1],
                    direct[0] - direct[16],
                    chain[0] - chain[-1] - direct[0] + direct[32],
                ],
                atol=1e-12,
                rtol=0,
            )
        staging = d / arm / "group.part.npz"
        np.savez_compressed(staging, **records)
        staging.replace(d / arm / "group.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first", type=int)
    p.add_argument("last", type=int)
    p.add_argument(
        "--follow",
        action="store_true",
        help="Archive each group when all its game fits have finished",
    )
    a = p.parse_args()
    for group in range(a.first, a.last + 1):
        for game in GAMES:
            ready = (
                OUT
                / game
                / f"b{group:03d}"
                / ("exact" if game == "tictactoe" else "sampled")
                / "results.npz"
            )
            while a.follow and (
                not ready.exists() or time.time() - ready.stat().st_mtime < 3
            ):
                time.sleep(5)
            archive(game, group)
