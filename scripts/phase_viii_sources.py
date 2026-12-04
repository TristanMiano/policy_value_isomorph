"""Generate fresh frozen originals and independently collected, symmetry-split move counts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from policy_value_isomorph.phase_iv_game import game
from policy_value_isomorph.phase_iv_source import run as train_small, actors
from policy_value_isomorph.phase_iv_fit import collect
from policy_value_isomorph.phase_v import source, native, install_source
from policy_value_isomorph.phase_v_study import collect as collect_large

OUT = Path(__file__).resolve().parents[1] / "experiments/phase_viii"
GAMES = ("tictactoe", "connect4")


def generate(job):
    g, block = job
    torch.set_num_threads(1)
    folder = OUT / "sources" / g / f"block_{block}"
    folder.mkdir(exist_ok=True, parents=True)
    if g == "tictactoe":
        if not (folder / "source.npz").exists():
            train_small(block, folder, folder)
        b = game()
        _, players, _ = actors(block, folder)
        sampler = b.sampler(players["fixed"])
        for split in (0, 1):
            path = folder / f"data_{split}.npz"
            if not path.exists():
                part = b.split(block, split)
                counts, _ = collect(sampler, part, 1, block, split)
                np.savez_compressed(path, partition=part, counts=b.dense(counts))
    else:
        if not (folder / "source.npz").exists():
            source(g, block, folder)
        engine = native().Engine(False)
        install_source(engine, folder)
        engine.configure(False, 0)
        for split in (0, 1):
            if not (folder / f"data_{split}_0.npz").exists():
                collect_large(engine, g, block, split, False, folder)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=int)
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    with ProcessPoolExecutor(5) as pool:
        for result in pool.map(
            generate, [(g, b) for b in range(args.first, args.first + args.count) for g in GAMES]
        ):
            print(*result, flush=True)
