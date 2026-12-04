"""Compare hidden spaces on identical boards, substitute mapped activity and test changed choices."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import numpy as np
import torch
from scipy.spatial.distance import pdist

from phase_viii_data import data, concepts
from phase_viii_fit import OUT, stack, key, jobs, configs
from phase_viii_analyze import load_params, numeric
from policy_value_isomorph.hidden_units import linear, centered, corr, tail, choices, gradients
from policy_value_isomorph.neural_game_control import network
from policy_value_isomorph.inverse_value import network as action_network
from policy_value_isomorph.phase_v import seed


def geometry(x, y):
    x = centered(x).astype("d")
    y = centered(y).astype("d")
    denom = np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    cka = float(np.sum((x.T @ y) ** 2) / max(denom, 1e-12))
    dx, dy = pdist(x[:192]), pdist(y[:192])
    distance = float(corr(dx[:, None], dy[:, None])[0, 0])
    return cka, distance


def normalize(z, legal):
    lo = np.where(legal, z, np.inf).min(1)
    hi = np.where(legal, z, -np.inf).max(1)
    lo = np.where(legal.any(1), lo, 0)
    hi = np.where(legal.any(1), hi, 0)
    return np.where(legal, (z - lo[:, None]) / (hi - lo).clip(min=1e-8)[:, None], 0)


def arrays(d, edges):
    i, a = np.divmod(edges, d.actions)
    ch = d.child[i, a]
    return i, a, ch


def unique_nonterminal(d, e):
    i, a, ch = arrays(d, e)
    valid = d.childlegal[ch].any(1)
    _, first = np.unique(ch[valid], return_index=True)
    return e[valid][np.sort(first)]


def gen_controls(d, block):
    if d.game == "tictactoe":
        torch.manual_seed(block + 81331)
        net = network(10, 9)
        raw = np.array([[*s.board, s.to_move] for s in d.b.states], dtype="f")
        with torch.no_grad():
            return [net[:2](torch.from_numpy(raw)).numpy(), net[:4](torch.from_numpy(raw)).numpy()]
    e = d.e
    ids = e.features(d.unique, True, 0)
    rnd = np.random.default_rng(block + 81331).normal(size=int(ids.max() + 1))
    return [np.where(ids >= 0, rnd[ids.clip(min=0)], 0).reshape(len(ids), -1)]


def mapped_test(source, dest, source_test, dest_test):
    pred = linear(source, dest, source_test)
    rel = np.mean((pred - dest_test) ** 2) / max(np.mean((dest_test - dest.mean(0)) ** 2), 1e-10)
    cka, dist = geometry(source_test, dest_test)
    return pred, dict(cka=cka, distance=dist, relative_mse=float(rel))


def tests(d, role, depth, p, twin, random_policy):
    q = role == "frequencyQ"
    x = d.fx if q else d.fx[:, :, : -d.actions]
    xf = x.reshape(-1, x.shape[-1])
    tr, te = [unique_nonterminal(d, e) for e in d.probes]
    h, _ = stack(xf[tr], p)
    t, _ = stack(xf[te], p)
    tr_r, tr_a, tr_c = arrays(d, tr)
    te_r, te_a, te_c = arrays(d, te)
    score = stack(x[te_r], p)[1][:, :, 0]
    base = score[np.arange(len(te)), te_a]
    twintr, _ = stack(xf[tr], twin)
    twinte, _ = stack(xf[te], twin)
    n = d.cells
    raw = d.fx.reshape(-1, d.fx.shape[-1])[:, : 2 * n + 1]
    senders = [(f"policy{j}", s[tr_c], s[te_c]) for j, s in enumerate(d.policy)]
    locations = [(f"random_policy{j}", s[tr_c], s[te_c]) for j, s in enumerate(random_policy)]
    controls = [
        ("cells", raw[tr], raw[te]),
        *locations,
        *[(f"twin{j}", a, b) for j, (a, b) in enumerate(zip(twintr, twinte))],
    ]
    result = {}
    for j in range(depth):
        for label, st, sv in senders + controls:
            pred, v = mapped_test(st, h[j], sv, t[j])
            patched = tail(pred, p[j + 1 :])
            flip, rank = choices(score, d.legal[te_r], te_a, patched)
            v.update(
                score_mae=float(np.abs(patched - base).mean()),
                flip=float(flip.mean()),
                rank=float(np.abs(rank).mean()),
            )
            if label.startswith("policy"):
                back, reverse = mapped_test(h[j], st, t[j], sv)
                idx = int(label[-1])
                if d.game == "tictactoe":
                    pp = d.policy_weights

                    def apply(z):
                        if idx == 0:
                            z = np.maximum(z @ pp[0] + pp[1], 0)
                        return z @ pp[2] + pp[3]
                else:

                    def apply(z):
                        return z.reshape(-1, 7, 12).sum(-1)

                raw_pred = apply(back)
                raw_true = d.childlogits[te_c]
                lm = d.childlegal[te_c]
                orig = np.where(lm, raw_true, -np.inf).argmax(1)
                v["reverse_relative_mse"] = reverse["relative_mse"]
                v["reverse_score_mae"] = float(np.abs(raw_true[lm] - raw_pred[lm]).mean())
                v["reverse_flip"] = float(np.mean(np.where(lm, raw_pred, -np.inf).argmax(1) != orig))
            result[f"{label}_to_{j}"] = v

    # Probes for the original's next move on exactly these distinct successor boards.
    def scores(boards):
        return normalize(d.childlogits[boards], d.childlegal[boards])

    y, z = scores(tr_c), scores(te_c)
    lm = d.childlegal[te_c]
    rm = np.where(lm, z, -np.inf).argmax(1)
    alt = lm.copy()
    alt[np.arange(len(lm)), rm] = False
    ok = alt.any(1)
    original_second = np.where(alt, z, -np.inf).argmax(1)
    ys, zs = d.outcomes[tr_c], d.outcomes[te_c]
    probes = {}
    for name, st, sv in (
        senders + controls + [(f"value{j}", a, b) for j, (a, b) in enumerate(zip(h, t))]
    ):
        pred = linear(st, y, sv)
        gap_true = (z[np.arange(len(z)), rm] - z[np.arange(len(z)), original_second])[ok]
        gap_pred = (pred[np.arange(len(z)), rm] - pred[np.arange(len(z)), original_second])[ok]
        outcomes = linear(st, ys, sv)
        probes[name] = dict(
            move=float(np.mean(np.where(lm, pred, -np.inf).argmax(1) == rm)),
            rank_two=float((np.where(alt, pred, -np.inf).argmax(1)[ok] == original_second[ok]).mean()),
            gap_mae=float(np.mean(np.abs(gap_pred - gap_true))),
            value_mse=float(np.mean((pred[lm] - z[lm]) ** 2)),
            outcome_mse=np.mean((outcomes - zs) ** 2, axis=0),
        )
    perm = np.arange(t[-1].shape[1])[::-1]
    permuted = t[-1][:, perm] @ p[-1][0][perm, 0] + p[-1][1][0]
    permcheck = dict(
        max_score_error=float(np.abs(permuted - base).max()), cka=geometry(t[-1], t[-1][:, perm])[0]
    )
    return dict(maps=result, probes=probes, train=len(tr), test=len(te), permutation=permcheck)


def choice_clone(d, fit):
    """Copy the recorded move probabilities with a separately fitted cross-entropy policy."""
    init = seed(d.game, d.block, 828, d.split, fit)
    tr = np.flatnonzero(d.tr.any(1))
    va = np.flatnonzero(d.va.any(1))
    net = action_network(d.input.shape[1], d.actions, init)
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    x = torch.from_numpy(d.input)
    y = torch.from_numpy(d.count.argmax(1))
    legal = torch.from_numpy(d.legal)
    rng = np.random.default_rng(init)
    best = float("inf")

    def loss(rows):
        return torch.nn.functional.cross_entropy(net(x[rows]).masked_fill(~legal[rows], -1e9), y[rows])

    for step in range(1, 321):
        opt.zero_grad()
        loss(rng.choice(tr, 96)).backward()
        opt.step()
        if step in (80, 160, 320):
            with torch.no_grad():
                val = float(loss(va))
                if val < best:
                    best = val
                    pred = net(x[d.test]).numpy()
                    chosen = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
    if d.block == 220 and d.split == 0 and fit == 0:
        np.savez_compressed(OUT / "fits" / d.game / "220_0" / "choice_clone.npz", **chosen)
    return pred


def transfers(d, role, p, cloner, choice_scores):
    # Explicitly distinguish cheap observations (favorite labels) and privileged calibration (other moves' scores).
    tr = d.probes[0]
    ids = d.test
    train_i, train_a, _ = arrays(d, tr)
    target = normalize(d.logits, d.legal)
    teacher = target[ids]
    mask = d.legal[ids]
    favorite = teacher.argmax(1)
    # A legal singleton or completely tied menu still resolves to the lowest LEGAL index.
    favorite = np.where(mask, teacher, -np.inf).argmax(1)
    x = d.fx if role == "frequencyQ" else d.fx[:, :, : -d.actions]
    fx = x.reshape(-1, x.shape[-1])
    h, raw = stack(x[ids], p)
    raw = raw[..., 0]
    htr, _ = stack(fx[tr], p)
    z = h[-1].reshape(-1, h[-1].shape[-1])
    predicted = linear(htr[-1], target[train_i, train_a, None], z).reshape(mask.shape)
    cell = d.fx[:, :, : 2 * d.cells + 1]
    cells = cell.reshape(-1, cell.shape[-1])
    xc = cells[tr]
    xt = cell[ids].reshape(-1, cell.shape[-1])
    y = d.freq[train_i, train_a, None]
    ordinary = linear(xc, y, xt).reshape(mask.shape)

    # Local least-squares surrogate fitted within three board-occupancy ranges.
    def stage(v):
        return np.minimum((v[:, : 2 * d.cells].sum(1) * 3 / (d.cells + 1)).astype(int), 2)

    local = ordinary.copy().ravel()
    for j in range(3):
        sub = stage(xc) == j
        which = stage(xt) == j
        if sub.any() and which.any():
            local[which] = linear(xc[sub], y[sub], xt[which])[:, 0]
    # First-order attribution sums the current derivative times each supplied input.
    g = gradients([v.reshape(-1, v.shape[-1]) for v in h], p)[0]
    sensitivity = (g * (h[0].reshape(g.shape) > 0)) @ p[0][0].T
    saliency = np.sum(sensitivity * x[ids].reshape(len(xt), -1), 1).reshape(mask.shape)
    prob = np.where(
        mask,
        np.exp(
            np.where(mask, d.logits[ids], -1e30)
            - np.where(mask, d.logits[ids], -1e30).max(1, keepdims=True)
        ),
        0,
    )
    prob /= prob.sum(1, keepdims=True)
    models = dict(
        retained=raw,
        calibrated=predicted,
        clone=stack(d.fx[ids], cloner)[1][..., 0],
        choice_clone=choice_scores,
        cells=ordinary,
        local=local.reshape(mask.shape),
        saliency=saliency,
        source_scores=teacher,
        source_probabilities=prob,
    )
    # Rebuild the network's final activities from named quantities without reading
    # the original's choice on the test board. Uniform win chances require the evaluator.
    _, train_concepts = concepts(d, tr)
    _, test_concepts = concepts(d, (ids[:, None] * d.actions + np.arange(d.actions)).ravel())
    columns = [6, 7, 9, 10, 11, 12, 13, 14, 15]
    inferred = linear(train_concepts[:, columns], htr[-1], test_concepts[:, columns])
    models["concepts"] = (inferred @ p[-1][0][:, 0] + p[-1][1][0]).reshape(mask.shape)
    cost = 0.25 * np.isin(np.arange(d.actions), [4] if d.game == "tictactoe" else [3])
    reduced = mask.copy()
    reduced[np.arange(len(ids)), favorite] = False
    eligible = reduced.any(1)
    p1 = np.where(mask, teacher - cost, -np.inf).argmax(1)
    p2 = np.where(reduced, teacher, -np.inf).argmax(1)
    mover = d.outcomes[d.child[ids], 3 + 2 * d.input[ids, -1, None].astype(int)]

    def soft(v):
        e = np.where(mask, np.exp((v - np.where(mask, v, -np.inf).max(1, keepdims=True)) / 0.25), 0)
        return e / e.sum(1, keepdims=True)

    result = {}
    for name, v in models.items():
        norm = normalize(v, mask)
        direct = np.where(mask, norm, -np.inf).argmax(1)
        pick = np.where(mask, norm - cost, -np.inf).argmax(1)
        second = np.where(reduced, norm, -np.inf).argmax(1)
        result[name] = dict(
            ordinary=float(np.mean(direct == favorite)),
            cost=float(np.mean(pick == p1)),
            remove=float(np.mean(second[eligible] == p2[eligible])),
            probability_error=float(0.5 * np.abs(soft(norm) - soft(teacher)).sum(1).mean()),
            cost_regret=float(
                np.mean(
                    teacher[np.arange(len(ids)), p1]
                    - cost[p1]
                    - teacher[np.arange(len(ids)), pick]
                    + cost[pick]
                )
            ),
            win_regret=float(
                np.mean(np.where(mask, mover, -np.inf).max(1) - mover[np.arange(len(ids)), direct])
            ),
        )
    return result


def run(job):
    game, block, k, stage = job
    torch.set_num_threads(1)
    dest = OUT / "alignment" / game / f"{block}_{k}.json.gz"
    if dest.exists():
        with gzip.open(dest, "rt") as fp:
            old = json.load(fp)
        if "choice_clone" in next(iter(old["rows"].values()))["transfer"]:
            return job
    dest.parent.mkdir(exist_ok=True, parents=True)
    d = data(game, block, k)
    if game == "tictactoe":
        weights = torch.load(OUT / "sources" / game / f"block_{block}" / "source.pt", weights_only=True)
        d.policy_weights = [weights[k].numpy().T for k in ("2.weight", "2.bias", "4.weight", "4.bias")]
    random = gen_controls(d, block)
    folder = OUT / "fits" / game / f"{block}_{k}"
    rows = {}
    with np.load(folder / "weights_0.npz") as m0, np.load(folder / "weights_1.npz") as m1:
        for f, (file, other) in enumerate(((m0, m1), (m1, m0))):
            cloner = load_params(file, key("frequencyQ", 8, 2, False), 2)
            choice_scores = choice_clone(d, f)
            for cfg in configs(stage):
                role, w, depth, fixed = cfg
                if w not in (2, 8) or fixed:
                    continue
                name = key(*cfg)
                p = load_params(file, name, depth)
                row = tests(d, role, depth, p, load_params(other, name, depth), random)
                row["transfer"] = transfers(d, role, p, cloner, choice_scores)
                rows[f"{f}_{name}"] = row
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as fp:
        json.dump(dict(rows=rows), fp, default=numeric, allow_nan=False, separators=(",", ":"))
    tmp.replace(dest)
    return job


if __name__ == "__main__":
    import sys

    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(run, jobs(sys.argv[1])):
            print(result, flush=True)
