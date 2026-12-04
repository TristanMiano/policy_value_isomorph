"""Check hard and soft action values on fresh, exactly enumerable late Connect Four boards."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
import torch

from run_inverse_value import (
    OUT,
    LARGE,
    cc_inputs,
    seed,
    native,
    install_source,
    Transitions,
    train,
)
from policy_value_isomorph.inverse_value import GAMMA, TEMPERATURE


def audit(block):
    torch.set_num_threads(1)
    folder = LARGE / "connect4" / f"block_{block:02}"
    e = native().Engine(False)
    install_source(e, folder)
    archived = json.loads((OUT / "connect4" / f"block_{block:02}.json").read_text())[
        "rows"
    ]
    audits = []

    @lru_cache(maxsize=220000)
    def moves(s):
        return (e.legal(s) & (1 << np.arange(7))) != 0

    @lru_cache(maxsize=220000)
    def next_state(s, a):
        return tuple(e.next(s, int(a)))

    @lru_cache(maxsize=None)
    def values(s):
        legal = np.flatnonzero(moves(s))
        q = np.zeros((2, 7))
        if not len(legal):
            return q, np.zeros(2), q[0].copy()
        favorite = int(legal[np.argmax(e.raw_scores([s], 0)[0, legal])])
        reward = np.zeros(7)
        reward[favorite] = len(legal) / (1 + len(legal))
        for a in legal:
            c = next_state(s, a)
            replies = np.flatnonzero(moves(c))
            q[:, a] = reward[a]
            if len(replies):
                q[:, a] += GAMMA**2 * np.mean(
                    [values(next_state(c, b))[1] for b in replies], axis=0
                )
        best = q[:, legal].max(1)
        best[1] += TEMPERATURE * np.log(
            np.exp((q[1, legal] - best[1]) / TEMPERATURE).mean()
        )
        return q, best, reward

    for k in (0, 1):
        with np.load(folder / f"data_{k}_0.npz") as ds:
            roots = list(map(tuple, ds["states"].tolist()))
            counts, part = ds["counts"], ds["partition"]
        tr = np.flatnonzero((part == 0) & (counts.sum(1) > 0))
        va = np.flatnonzero((part == 1) & (counts.sum(1) > 0))
        excluded = {e.canonical(s) for s in roots}
        g = Transitions.build(roots, counts, cc_inputs, moves, next_state)
        rng = np.random.default_rng(seed("connect4", block, 857, k))
        late = []
        # Uniformly choose among moves that keep play going. Restart when none exist.
        while len(late) < 32:
            s = tuple(e.start())
            for _ in range(36 + len(late) % 4):
                options = [
                    c
                    for a in np.flatnonzero(moves(s))
                    if moves(c := next_state(s, a)).any()
                ]
                if not options:
                    break
                s = options[rng.integers(len(options))]
            else:
                key = e.canonical(s)
                if key not in excluded:
                    late.append(s)
                    excluded.add(key)
        truth = np.array([values(s)[0] for s in late])
        immediate = np.array([values(s)[2] for s in late])
        mask = np.array([moves(s) for s in late])
        for f in (0, 1):
            for j, method in enumerate(("hard", "soft")):
                net, meta = train(g, tr, va, seed("connect4", block, 855, k, f), method)
                prior = next(
                    r
                    for r in archived
                    if (r["method"], r["split"], r["fit"]) == (method, k, f)
                )
                np.testing.assert_allclose(
                    meta["training_loss"], prior["training_loss"], atol=1e-7
                )
                predicted = net(torch.from_numpy(cc_inputs(late))).numpy()
                q = truth[:, j, :]
                picks = np.where(mask, predicted, -np.inf).argmax(1)
                peak = np.where(mask, q, -np.inf).max(1)

                def error(v):
                    return float(np.mean((((v - q) ** 2 * mask).sum(1) / mask.sum(1))))

                audits.append(
                    dict(
                        split=k,
                        fit=f,
                        method=method,
                        boards=32,
                        mse=error(predicted),
                        immediate_oracle_mse=error(immediate),
                        mean_optimal_score=float(peak.mean()),
                        gap=float((peak - q[np.arange(len(late)), picks]).mean()),
                        cases=[list(s) for s in late] if j == f == 0 else [],
                    )
                )
    return dict(block=block, rows=audits)


if __name__ == "__main__":
    ids = json.loads((OUT / "design.json").read_text())["confirmation_blocks"][
        "connect4"
    ]
    with ProcessPoolExecutor(5) as pool:
        result = list(pool.map(audit, ids))
    (OUT / "connect4_endgames.json").write_text(
        json.dumps(result, separators=(",", ":")) + "\n"
    )
