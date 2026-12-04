"""Development-only layer and teacher selection; prospective paired precision simulations."""

import json
import numpy as np
from scipy.stats import t
from phase_ix_game import OUT, NAMES, GROUPS, rng
from phase_ix_fit import folder

PILOT = list(range(1, 6))
INTER = [0, 6, 9]


def balanced(x, indices, groups):
    indices = np.asarray(indices)
    g = np.asarray(groups)[indices]
    return np.mean(
        [np.mean(x[..., indices[g == v]], axis=-1) for v in dict.fromkeys(g)], axis=0
    )


def pilot_design():
    values = []
    for b in PILOT:
        splits = []
        for k in (0, 1):
            for f in (0, 1):
                d = folder(b, k, f) / "matrix_pilot"
                opt = np.load(d / "reference.npz")["reference"][:, 1, 1]
                model = []
                for i, n in enumerate(NAMES):
                    v = np.load(d / (n + ".npz"))["affine"][:, 1, :, 1, 0]
                    model.append(
                        balanced(
                            (opt - v) / 2, [j for j in range(16) if i != j], GROUPS
                        )
                    )
                splits.append(model)
        values.append(splits)
    v = np.array(values)
    avg = v.mean((0, 1))
    layer = int(avg.mean(0).argmin())
    ranks = avg[:, layer]
    best = int(ranks.argmin())
    rep = []
    for family in dict.fromkeys(GROUPS):
        idx = np.flatnonzero(np.array(GROUPS) == family)
        x = ranks[idx]
        rep.append(int(idx[np.round(np.abs(x - np.median(x)), 12).argmin()]))
    data = dict(
        layer=layer,
        selected=best,
        representatives=rep,
        intermediates=INTER,
        names=NAMES,
        groups=GROUPS,
        mean_regret=avg.tolist(),
        per_block=v.mean(1).tolist(),
    )
    (OUT / "development.json").write_text(json.dumps(data, indent=2))
    print(
        "development",
        layer + 1,
        NAMES[best],
        [(NAMES[i], round(ranks[i], 4)) for i in np.argsort(ranks)],
    )
    return data


def confirm_plan():
    design = json.loads((OUT / "development.json").read_text())
    rows = []
    bidx = design["selected"]
    l = design["layer"]
    for b in PILOT:
        cases = []
        for k in (0, 1):
            for f in (0, 1):
                d = folder(b, k, f)
                base = d / "matrix_pilot"

                def score(n):
                    a = np.load(base / (n + ".npz"))["affine"]
                    return a[min(l, len(a) - 1), 1, :, 1, 0]

                fixed = balanced(score("win") - score("lose"), range(2, 16), GROUPS) / 2
                with np.load(d / "recursive_pilot.npz") as z:
                    names = z["sources"].tolist()
                    idx = names.index(NAMES[bidx])
                    raw = names.index("cells")
                    groups = z["groups"].tolist()
                    cols = range(16, len(groups))
                    direct = z["direct"][:, :, 1, 0]
                    later = z["trained"].mean((1, 2))[:, :, 1, 0]
                    a = balanced(direct[idx] - direct[raw], cols, groups) / 2
                    c = (
                        balanced(
                            direct[idx] - direct[names.index("shared_matched")],
                            cols,
                            groups,
                        )
                        / 2
                    )
                    change = (
                        balanced(
                            later[idx] - later[raw] - direct[idx] + direct[raw],
                            cols,
                            groups,
                        )
                        / 2
                    )
                cases.append([fixed, a, c, change])
        rows.append(cases)
    v = np.asarray(rows)
    sd = v.mean(1).std(0, ddof=1)
    # Simulate independent future blocks from the observed paired dispersion. Inflate by 50%
    # for the small pilot and new families. Sensitivity includes twice the observed variation.
    # Precision in the design is tightened after the pilot because several single-source
    # advantages are well below one percent of the declared reward span.
    desired = np.array([0.001, 0.0025, 0.001, 0.0025])
    sd_use = np.maximum(sd, 0.001) * 1.5

    def half(n):
        return t.ppf(0.975, n - 1) * sd_use / np.sqrt(n)

    n = next(n for n in range(32, 257, 4) if np.all(half(n) <= desired))
    interaction = []
    for b in PILOT:
        with np.load(folder(b, 0, 0) / "robust_pilot.npz") as z:
            interaction.append(
                float(
                    np.mean(
                        z["online64_384_transfer"][bidx, 16:, 1, 0]
                        - z["common64_384_transfer"][bidx, 16:, 1, 0]
                    )
                    / 2
                )
            )
    if (OUT / "confirmation.json").exists():
        raise FileExistsError("Confirmation plan already fixed")
    gen = rng(887)
    sims = []
    for num in (12, 24, n, 2 * n):
        noise = gen.standard_normal((4000, num, 4))
        se = noise.std(1, ddof=1) / np.sqrt(num)
        crit = t.ppf(1 - 0.05 / (2 * 4), num - 1)
        power = {
            str(delta): np.mean(
                abs(noise.mean(1) + delta / sd_use) > crit * se, axis=0
            ).tolist()
            for delta in (0.001, 0.0025, 0.01, 0.025)
        }
        sims.append(dict(blocks=num, halfwidth=half(num).tolist(), power=power))
    plan = dict(
        **{
            k: design[k]
            for k in ("selected", "representatives", "layer", "intermediates")
        },
        pilot=PILOT,
        blocks=list(range(100, 100 + n)),
        sd=sd.tolist(),
        replicates=v.tolist(),
        power=sims,
        splits=2,
        source_starts=2,
        nonlinear_starts=2,
        target_budget=128,
        primary_head="affine",
        metrics=[
            "win_minus_lose",
            "selected_minus_raw",
            "selected_minus_shared_matched",
            "change_to_third",
        ],
        precision=desired.tolist(),
        original_precision=0.025,
        interaction_pilot=interaction,
        interaction_projected_halfwidth=float(
            t.ppf(0.975, n - 1) * 1.5 * np.std(interaction, ddof=1) / np.sqrt(n)
        ),
        inflated_sd=sd_use.tolist(),
        fresh_panels="1000 + independent block ID",
        seeds=9417,
    )
    (OUT / "confirmation.json").write_text(json.dumps(plan, indent=2))
    print("confirmation", n, sd, half(n))


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "development":
        pilot_design()
    else:
        confirm_plan()
