"""Produce the transfer, ranking and recursive comparisons from the independent block records."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, t
from phase_ix_game import OUT, NAMES
from phase_ix_collect import collect, load_np
from phase_ix_statistics import estimate, holm, family, export, ranks, nested


def primary_and_chain(data, out):
    chain = data["chain_names"]
    g = data["families"]
    values = data["values"]
    ret = values[:, :, 0, 0, 1, :, 1, 0]
    idx = chain.index("win")
    raw = chain.index("cells")
    direct = data["chain_direct"][..., 1, 0]
    after = data["chain_trained"][..., 1, 0].mean((2, 3))
    shared = chain.index("shared_matched")
    fresh = slice(16, None)

    def diff(arr, a, b):
        return 50 * (arr[:, a, fresh] - arr[:, b, fresh])

    initial = diff(direct, idx, raw)
    later = diff(after, idx, raw)
    fixed = family(50 * (ret[:, 0] - ret[:, 1]), range(2, 16), g).mean(-1)
    columns = [
        fixed,
        initial.mean(1),
        diff(direct, idx, shared).mean(1),
        (later - initial).mean(1),
    ]
    primary = []
    for label, vec in zip(
        [
            "winning − losing, 14 fixed rewards",
            "winning − cells, fresh",
            "winning − equal-budget shared, fresh",
            "change in winning − cells, third generation",
        ],
        columns,
    ):
        primary.append(dict(comparison=label, **estimate(vec)))
    holm(primary)
    for r, x in zip(
        primary, [None, initial, diff(direct, idx, shared), later - initial]
    ):
        r["nested_95"] = nested(x) if x is not None else None
    info = dict(
        primary=primary,
        final=estimate(later.mean(1)),
        initial=estimate(initial.mean(1)),
        final_nested_95=nested(later),
        block_values=np.column_stack(columns).tolist(),
    )
    # Ratio of means only when the paired denominator is separated from zero.
    a = initial.mean(1)
    b = later.mean(1)
    rng = np.random.default_rng(126)
    boot = rng.integers(len(a), size=(16000, len(a)))
    info["retention_ratio"] = float(b.mean() / a.mean())
    info["ratio_95"] = (
        np.quantile(b[boot].mean(1) / a[boot].mean(1), [0.025, 0.975]).tolist()
        if estimate(a)["lo"] * estimate(a)["hi"] > 0
        else None
    )
    returnrows = []
    rankinfo = {}
    groups = {
        "direct": direct,
        "trained": after,
        "permuted": data["chain_permuted"][..., 1, 0].mean((2, 3)),
        "random": data["chain_untrained"][..., 1, 0].mean(2),
        "deep_final": data["chain_deep_final"][..., 1, 0].mean(2),
    }
    for mid, label in enumerate(["winning", "center", "open pairs"]):
        groups["through " + label] = data["chain_trained"][:, :, mid, ..., 1, 0].mean(2)
    sources = [j for j, s in enumerate(chain) if s in NAMES]
    for key, x in groups.items():
        for j, label in enumerate(chain):
            v = x[:, j, 16:].mean(1)
            d = diff(x, j, raw).mean(1)
            change = d - diff(direct, j, raw).mean(1)
            returnrows.append(
                dict(
                    method=key,
                    source=label,
                    return_mean=v.mean(),
                    return_sd=v.std(ddof=1),
                    advantage_sd=estimate(d)["sd"],
                    advantage=estimate(d)["mean"],
                    advantage_lo=estimate(d)["lo"],
                    advantage_hi=estimate(d)["hi"],
                    **estimate(change),
                )
            )
        rr = ranks(x[:, sources, 16:].mean(-1))
        orig = ranks(direct[:, sources, 16:].mean(-1))
        rankinfo[key] = estimate(
            np.array([spearmanr(v, w).statistic for v, w in zip(orig, rr)])
        )
    holm(returnrows)
    export(out / "generations.tsv", returnrows)
    info["rank_persistence"] = rankinfo
    info["chain_scores"] = {
        key: {s: estimate(diff(x, j, raw).mean(1)) for j, s in enumerate(chain)}
        for key, x in groups.items()
    }
    lineage = []
    ratios = {}
    for j, s in enumerate(chain):
        if j == idx:
            continue
        first = diff(direct, idx, j).mean(1)
        third = diff(after, idx, j).mean(1)
        first_interval = estimate(first)
        ratios[s] = dict(
            mean=float(third.mean() / first.mean()),
            ci=(
                np.quantile(
                    third[boot].mean(1) / first[boot].mean(1), [0.025, 0.975]
                ).tolist()
                if first_interval["lo"] * first_interval["hi"] > 0
                else None
            ),
        )
        for key, v in (("second", first), ("third", third), ("change", third - first)):
            lineage.append(dict(reference=s, generation=key, **estimate(v)))
    holm(lineage)
    info["lineage_ratio"] = ratios
    export(out / "winning_lineage.tsv", lineage)
    info["winning_lineage"] = {
        s: {v["generation"]: v for v in lineage if v["reference"] == s}
        for s in chain
        if s != "win"
    }
    info["absolute_change"] = {
        s: estimate(50 * (after[:, j, 16:] - direct[:, j, 16:]).mean(1))
        for j, s in enumerate(chain)
    }
    controls = []
    for s in ("untrained", "reconstruct", "shared", "shared_matched", "shared_equal"):
        j = data["teachers"].index(s)
        controls.append(
            dict(
                reference=s, **estimate(50 * (ret[:, 0, 16:] - ret[:, j, 16:]).mean(1))
            )
        )
    holm(controls)
    info["winning_controls"] = {v["reference"]: v for v in controls}
    (out / "inference.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    return info


def matrices(d, out):
    names = d["teachers"]
    gs = d["families"]
    targets = d["target_names"]
    a = d["values"]
    ref = d["reference"]
    r = a[:, :, 0, 0, 1, :, 1, 0]
    opt = ref[:, :, 1, 1]
    raw = names.index("cells")
    reg = (opt[:, None, :] - r) * 50
    adv = 50 * (r - r[:, raw : raw + 1])
    rankrows = []
    pairrows = []
    familyrows = []
    weakrows = []
    fresh = r[:, :, 16:].mean(2)
    rr = ranks(fresh[:, :16])
    fixed_scores = []
    ablations = []
    means = {}
    fams = list(dict.fromkeys(gs[16:]))
    for i, n in enumerate(names):
        ids = [j for j in range(16) if i != j]
        byfamily = family(reg[:, i], ids, gs)
        fixed_scores.append(-byfamily.mean(-1))
        fresh_fam = family(reg[:, i], range(16, 28), gs)
        same = [j for j in ids if i < 16 and gs[j] == gs[i]]
        other = [j for j in ids if i >= 16 or gs[j] != gs[i]]
        stats = {
            "fixed other (equal families)": byfamily.mean(-1),
            "fixed other (equal rewards)": reg[:, i, ids].mean(-1),
            "fixed other families": family(reg[:, i], other, gs).mean(-1),
            "worst fixed family": byfamily.max(-1),
            "two worst fixed families": np.sort(byfamily, axis=-1)[:, -2:].mean(-1),
            "all fresh": fresh_fam.mean(-1),
            "fresh familiar families": fresh_fam[:, :4].mean(-1),
            "fresh reserved families": fresh_fam[:, 4:].mean(-1),
            "worst fresh family": fresh_fam.max(-1),
        }
        if i < 16:
            stats.update(
                {
                    "fixed own": reg[:, i, i],
                    "fixed same family except own": reg[:, i, same].mean(-1),
                }
            )
        for key, v in stats.items():
            weakrows.append(dict(source=n, panel=key, **estimate(v)))
        for j, f in enumerate(fams):
            for omitted, inds in [
                (False, np.arange(16 + j * 2, 18 + j * 2)),
                (True, [k for k in range(16, 28) if gs[k] != f]),
            ]:
                x = adv[:, i, inds].mean(-1)
                rec = dict(source=n, family=f, omit=int(omitted), **estimate(x))
                familyrows.append(rec)
        delta = adv[:, i, 16:].mean(-1)
        s = estimate(delta)
        means[n] = dict(
            fixed=estimate(byfamily.mean(-1)),
            fresh_regret=estimate(fresh_fam.mean(-1)),
            fresh=estimate(fresh[:, i]),
            adv=s,
        )
        rankrows.append(
            dict(
                source=n,
                return_mean=fresh[:, i].mean(),
                return_sd=fresh[:, i].std(ddof=1),
                mean_rank=rr[:, i].mean() if i < 16 else "",
                min_rank=rr[:, i].min() if i < 16 else "",
                max_rank=rr[:, i].max() if i < 16 else "",
                **s,
            )
        )
    for i in range(16):
        for j in range(i + 1, 16):
            fixedids = [h for h in range(16) if h not in (i, j)]
            for panel, v in [
                (
                    "fixed common",
                    family(50 * (r[:, i] - r[:, j]), fixedids, gs).mean(-1),
                ),
                ("fresh common", 50 * (fresh[:, i] - fresh[:, j])),
            ]:
                pairrows.append(
                    dict(
                        teacher=NAMES[i], reference=NAMES[j], panel=panel, **estimate(v)
                    )
                )
    for recs, file in [
        (rankrows, "teachers.tsv"),
        (familyrows, "target_families.tsv"),
        (weakrows, "breadth.tsv"),
        (pairrows, "teacher_pairs.tsv"),
    ]:
        holm(recs)
        export(out / file, recs)
    # Log-budget integral for each repeat uses its observed full fitting-set size.
    budgets = d["budgets"]
    log = np.log(budgets)
    curve = a[:, :, :, :, :, 16:, 1, 0].mean(5)
    auc = (
        (curve[:, :, :, :, 1:] + curve[:, :, :, :, :-1])
        * 0.5
        * np.diff(log)[:, None, None, None, :]
    ).sum(4) / (log[:, -1] - log[:, 0])[:, None, None, None]
    for i, source in enumerate(names):
        for layer in range(1 if source in ("cells", "menu") else 4):
            for head, label in enumerate(("affine", "nonlinear")):
                for k, budget in enumerate(("32", "128", "512", "all", "log area")):
                    v = (
                        auc[:, i, layer, head]
                        if k == 4
                        else curve[:, i, layer, head, k]
                    )
                    baseline = (
                        auc[:, raw, 0, head] if k == 4 else curve[:, raw, 0, head, k]
                    )
                    ablations.append(
                        dict(
                            source=source,
                            layer=layer + 1,
                            reader=label,
                            budget=budget,
                            return_mean=v.mean(),
                            return_sd=v.std(ddof=1),
                            **estimate(50 * (v - baseline)),
                        )
                    )
    holm(ablations)
    export(out / "learning.tsv", ablations)
    # Keep the full absolute cell results including conventional outcomes and comparison references.
    applied = ref[:, None, None, None, None, :, :, 1]
    rand = ref[:, None, None, None, None, :, :, 0]
    den = applied - rand
    earned = a[..., 0]
    frac = np.divide(
        earned - rand, den, out=np.full_like(earned, np.nan), where=abs(den) > 1e-10
    )
    payload = dict(
        teachers=names,
        targets=targets,
        groups=gs,
        metrics=["return", "win", "draw"],
        budgets=budgets,
        denominator_mean=(ref[..., 1] - ref[..., 0]).mean(0),
        denominator_sd=(ref[..., 1] - ref[..., 0]).std(0, ddof=1),
    )
    for label, z in (
        ("performance", a),
        ("loss_rate", 1.0 - a[..., 1] - a[..., 2]),
        ("regret", applied - earned),
        ("improvement_fraction", frac),
        ("squared_error", d["errors"]),
        ("reference", ref),
    ):
        payload[label + "_mean"] = z.mean(0)
        payload[label + "_sd"] = z.std(0, ddof=1)
    # Every individual return contrast with raw cells uses the same head, budget, target and starts.
    delta = 50 * (earned - earned[:, raw : raw + 1, :1, :, :, :, :])
    avg = delta.mean(0)
    spread = delta.std(0, ddof=1)
    n = len(delta)
    se = spread / np.sqrt(n)
    statistic = np.divide(abs(avg), se, out=np.zeros_like(avg), where=se > 0)
    p = np.where(se > 0, 2 * t.sf(statistic, n - 1), np.where(avg == 0, 1.0, 0.0))
    valid = np.ones(p.shape, dtype=bool)
    valid[raw] = False
    valid[names.index("menu"), 1:] = False
    flat = p[valid]
    idx = np.argsort(flat)
    adjusted = np.empty_like(flat)
    adjusted[idx] = np.minimum(
        1.0, np.maximum.accumulate(flat[idx] * np.arange(len(flat), 0, -1))
    )
    multiple = np.full_like(p, np.nan)
    multiple[valid] = adjusted
    payload.update(
        paired_raw_mean=avg,
        paired_raw_sd=spread,
        paired_raw_95_half=t.ppf(0.975, n - 1) * se,
        paired_raw_p=p,
        paired_raw_holm=multiple,
    )
    np.savez_compressed(out / "all_cells.npz", **payload)
    orig = np.array(json.loads((OUT / "development.json").read_text())["mean_regret"])[
        :, 0
    ]
    fixed_scores = np.stack(fixed_scores, 1)[:, :16]
    rankinfo = {
        label: estimate(np.array([spearmanr(-orig, row).statistic for row in mat]))
        for label, mat in (("fixed", fixed_scores), ("fresh", fresh[:, :16]))
    }
    # How much does the chosen ordering change if one family has no downstream weight?
    weightinfo = {}
    for label, inds in [
        ("all", range(16, 28)),
        ("familiar", range(16, 24)),
        ("reserved", range(24, 28)),
    ] + [(f"without {f}", [j for j in range(16, 28) if gs[j] != f]) for f in fams]:
        score = r[:, :16, inds].mean(-1)
        order = np.argsort(-score.mean(0))
        v = 50 * (score[:, order[0]] - score[:, order[1]])
        weightinfo[label] = dict(
            first=NAMES[order[0]], second=NAMES[order[1]], difference=estimate(v)
        )
    ov = np.array(
        json.loads((OUT / "game_audit.json").read_text())["False"][
            "optimal_set_agreement"
        ]
    )
    ids = np.where(~np.eye(16, dtype=bool))
    order = np.argsort(ov[ids])
    groups = {}
    for label, ix in (("lowest", order[:60]), ("highest", order[-60:])):
        v = adv[:, ids[0][ix], ids[1][ix]].mean(-1)
        groups[label] = dict(mean_agreement=ov[ids][ix].mean(), **estimate(v))
    result = dict(
        scores=means,
        rank_stability=rankinfo,
        weight_sensitivity=weightinfo,
        optimal_choice_overlap=groups,
    )
    (out / "breadth.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def load_blocks(blocks):
    collect(blocks, OUT / "blocks")
    rows = [load_np(OUT / "blocks" / f"block_{b}.npz") for b in blocks]
    return {
        key: (
            rows[0][key].tolist()
            if rows[0][key].dtype.kind in "US"
            else np.stack([row[key] for row in rows])
        )
        for key in rows[0]
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preview", type=int)
    p.add_argument("--out", type=Path, default=OUT / "summary")
    args = p.parse_args()
    ids = json.loads((OUT / "confirmation.json").read_text())["blocks"]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    d = load_blocks(ids[: args.preview])
    info = primary_and_chain(d, out)
    breadth = matrices(d, out)
    from phase_ix_conditions_report import report

    report(d, out)
    from phase_ix_publish import publish

    publish(d, info, breadth, out)


if __name__ == "__main__":
    main()
