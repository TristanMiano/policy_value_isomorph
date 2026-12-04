"""Read the actual high-win value fits alongside a policy imitation with the same line inputs."""

from concurrent.futures import ProcessPoolExecutor
import gzip, json
import numpy as np
import torch
from torch import nn

from layer_depth_data import OUT, ARCHIVE, network, weights, save_weights
from layer_depth_study import embed
from phase_viii_data import data
from phase_viii_alignment import unique_nonterminal
from phase_viii_fit import stack, key
from phase_viii_analyze import load_params, numeric
from phase_viii_statistics import stat, holm
from policy_value_isomorph.phase_v import seed


def run(job):
    g, b = job
    torch.set_num_threads(1)
    for k in (0, 1):
        d = data(g, b, k)
        # All three archived V fits consume the identical afterstate features.
        xf = d.fx[:, :, : -d.actions].reshape(-1, d.fx.shape[-1] - d.actions)
        train, held = [unique_nonterminal(d, e) for e in d.probes]
        idx = np.divmod(train, d.actions)
        children = d.child[idx]
        if g == "tictactoe":
            roots = children
        else:
            lookup = {s: i for i, s in enumerate(d.roots)}
            roots = np.array([lookup.get(d.unique[i], -1) for i in children])
        selected = (roots >= 0) & d.tr.any(1)[roots.clip(min=0)]
        train = train[selected]
        roots = roots[selected]
        if len(roots) < 1:
            raise ValueError("No directly demonstrated continuing board")
        x = torch.from_numpy(xf[train])
        mask = torch.tensor(d.legal[roots])
        labels = torch.tensor(d.count[roots].argmax(1))
        heldchild = d.child[np.divmod(held, d.actions)]
        assert not np.intersect1d(heldchild, children[selected]).size
        orig = d.childlogits[heldchild]
        legal = d.childlegal[heldchild]
        original = d.policy[-1][heldchild]
        policy_emb = {}
        emb = {}
        models = {}
        rows = {}
        for f in (0, 1):
            init = seed(g, b, 1750, k, f)
            rng = np.random.default_rng(init)
            net = network(x.shape[1], [64, 8], d.actions, init)
            opt = torch.optim.Adam(net.parameters(), lr=0.002)

            def loss(ids):
                return nn.functional.cross_entropy(
                    net(x[ids]).masked_fill(~mask[ids], -torch.inf), labels[ids]
                )

            for step in range(640):
                opt.zero_grad()
                loss(rng.integers(len(x), size=128)).backward()
                opt.step()
            pars = weights(net)
            models[str(f)] = pars
            h, z = stack(xf[held], pars)
            policy_emb[f] = embed(h)[0]
            rows[f"imitation{f}"] = dict(
                agreement=float(
                    np.mean(
                        np.where(legal, z, -np.inf).argmax(1)
                        == np.where(legal, orig, -np.inf).argmax(1)
                    )
                ),
                loss=float(loss(np.arange(len(x))).detach()),
            )
            with np.load(
                ARCHIVE / "fits" / g / f"{b}_{k}" / f"weights_{f}.npz"
            ) as file:
                for method in ("frequencyV", "pathV", "constantV"):
                    p = load_params(file, key(method, 8, 2, False), 2)
                    emb[method, f] = embed(stack(xf[held], p)[0])[0]
        geometry = {}
        base = embed([original])[0]
        for m in ("frequencyV", "pathV", "constantV"):
            cross = (policy_emb[0] @ emb[m, 1].T + policy_emb[1] @ emb[m, 0].T) / 2
            twin = (policy_emb[0] @ policy_emb[1].T + emb[m, 0] @ emb[m, 1].T) / 2
            geometry[m] = dict(
                cross=cross,
                gap=twin - cross,
                native=(base @ emb[m, 0].T + base @ emb[m, 1].T) / 2,
            )
        dst = OUT / "archived" / g
        dst.mkdir(exist_ok=True, parents=True)
        if b == 220:
            save_weights(dst / f"policy_{k}.npz", models)
        with gzip.open(dst / f"{b}_{k}.json.gz", "wt") as fp:
            json.dump(
                dict(geometry=geometry, rows=rows, held=len(held), train=len(train)),
                fp,
                default=numeric,
                separators=(",", ":"),
                allow_nan=False,
            )
    return job


def summary(ids):
    out = {}
    contrasts = []
    for g in ("tictactoe", "connect4"):
        z = {}
        agreement = []
        for b in ids:
            parts = []
            for k in (0, 1):
                with gzip.open(OUT / "archived" / g / f"{b}_{k}.json.gz", "rt") as f:
                    parts.append(json.load(f))
            agreement.append(
                np.mean([row["agreement"] for p in parts for row in p["rows"].values()])
            )
            for m in parts[0]["geometry"]:
                for measure in ("cross", "gap", "native"):
                    v = np.mean([p["geometry"][m][measure] for p in parts], axis=0)
                    for i, j in np.ndindex(v.shape):
                        z.setdefault(f"{m}/{measure}/{i + 1}/{j + 1}", []).append(
                            v[i, j]
                        )
        out[g] = {k: stat(v, g) for k, v in z.items()}
        out[g]["imitation_agreement"] = stat(agreement, g)
        for m in ("frequencyV", "pathV", "constantV"):
            for i in (1, 2):
                contrasts.append(
                    dict(game=g, method=m, layer=i, **stat(z[f"{m}/gap/{i}/{i}"], g))
                )
    holm(contrasts)
    (OUT / "archived" / "summary.json").write_text(
        json.dumps(dict(summary=out, contrasts=contrasts), separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    ids = json.loads((OUT / "plan.json").read_text())["blocks"]
    with ProcessPoolExecutor(4) as pool:
        for j in pool.map(
            run, [(g, b) for b in ids for g in ("tictactoe", "connect4")]
        ):
            print(j, flush=True)
    summary(ids)
