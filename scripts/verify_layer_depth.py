"""Replay the confirmation collections, decisions, and whole-layer matrices from saved weights."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import torch

from layer_depth_data import METHODS, OUT, board_data, load_weights, candidate_boards
from layer_depth_study import legal_scores
from layer_depth_summary import load
from phase_viii_fit import stack
from policy_value_isomorph.phase_iv_fit import collect


def similarity(left, right):
    """Compute alignment in feature space independently of the saved board-pair implementation."""
    x = left.astype(float) - left.mean(axis=0, dtype=float)
    y = right.astype(float) - right.mean(axis=0, dtype=float)
    return np.linalg.norm(x.T @ y) ** 2 / (
        np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    )


def check_collection(d, collection, source):
    parents, moves = np.where(d.legal[: d.n])
    for part in np.array_split(np.arange(len(parents)), 16):
        roots, actions = parents[part], moves[part]
        children = candidate_boards(d.x[roots], d.g)[np.arange(len(roots)), actions]
        np.testing.assert_array_equal(children, d.x[d.child[roots, actions]])
    seen = d.count.sum(1) > 0
    np.testing.assert_array_equal(d.freq[seen].sum(1), np.ones(seen.sum()))
    if d.g == "tictactoe":
        np.testing.assert_array_equal(seen, ~d.env.ends)
        actual, _ = collect(
            d.env.sampler(d.env.greedy(stack(d.x, source)[1])),
            d.part,
            1,
            d.b + 1900,
            d.k,
        )
        np.testing.assert_array_equal(d.env.dense(actual), d.count)
        native = load_weights(
            OUT / "native" / d.g / f"block_{d.b}" / "source.npz", "source", 2
        )
        ref = np.where(d.legal, stack(d.x, native)[1], -np.inf).argmax(1)
        np.testing.assert_array_equal(ref[seen], d.picks[seen])
        return
    ids, offsets = collection["path_ids"], collection["offsets"]
    assert len(offsets) == 577 and offsets[0] == 0 and offsets[-1] == len(ids)
    ends = ids[offsets[1:] - 1]
    assert not d.legal[ends].any()
    inside = np.ones(len(ids), dtype=bool)
    inside[offsets[1:] - 1] = False
    from_ids = ids[inside]
    chosen = d.picks[from_ids]
    np.testing.assert_array_equal(
        d.child[from_ids, chosen], ids[np.flatnonzero(inside) + 1]
    )
    recounted = np.zeros_like(d.count)
    np.add.at(recounted, (from_ids, chosen), 1)
    np.testing.assert_array_equal(recounted, d.count)


def verify(job):
    family, game, block = job
    torch.set_num_threads(1)
    folder = OUT / family / game / f"block_{block}"
    depth = 4 if family == "deep" else 2
    source = load_weights(folder / "source.npz", "source", depth)
    for split in (0, 1):
        d = board_data(game, block, split, family, source)
        with np.load(folder / f"collection_{split}.npz") as coll:
            check_collection(d, coll, source)
        base = load(folder / f"result_{split}.json.gz")
        ids = np.array(base["views"])
        assert len(set(ids)) == 256 and np.isin(ids, d.held).all()
        assert (d.part[d.roots] == 0).all() and (d.part[ids] == 2).all()
        assert (d.part[base["train_views"]] == 0).all()
        h = stack(d.x[ids], source)[0]
        for method in METHODS:
            copies = []
            for fit in (0, 1):
                label = method + str(fit)
                model = load_weights(folder / f"fits_{split}.npz", label, depth)
                choices = np.where(
                    d.legal[d.held],
                    legal_scores(d.x[d.held], game, method, model),
                    -np.inf,
                ).argmax(1)
                np.testing.assert_allclose(
                    (choices == d.picks[d.held]).mean(),
                    base["evaluated"][label]["agreement"],
                    atol=1e-10,
                )
                hidden = stack(d.x[ids], model)[0]
                copies.append([[similarity(x, y) for y in hidden] for x in h])
            key = "source_policy" if method == "policy" else "source"
            saved = base["history"]["640"][
                "frequencyQ" if method == "policy" else method
            ][key]
            np.testing.assert_allclose(np.mean(copies, axis=0), saved, atol=1e-7)
    return 20


if __name__ == "__main__":
    ids = json.loads((OUT / "plan.json").read_text())["blocks"]
    cases = [
        (family, game, b)
        for b in ids
        for family, game in (
            ("deep", "tictactoe"),
            ("deep", "connect4"),
            ("native", "tictactoe"),
        )
    ]
    with ProcessPoolExecutor(4) as pool:
        print(
            f"Replayed {sum(pool.map(verify, cases))} confirmation reconstructions and all 60 collections."
        )
