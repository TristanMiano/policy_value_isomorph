"""Quantify information access, objective, experience, and terminal-rule controls."""

import json
import numpy as np
from phase_ix_game import NAMES
from phase_ix_statistics import estimate, holm, export, family


def report(d, out):
    def R(key):
        return d["rob_" + key]

    raw = d["values"][:, d["teachers"].index("cells"), 0, 0, 1, 16:, 1, 0].mean(-1)
    ref = d["reference"][:, :16, 1, 1]
    base = R("q64_640_transfer")[:, :, 16:, 1, 0].mean(-1)
    rows = []
    extra = []
    quality = []
    coverage = []
    matching = []

    def add(label, x):
        extra.append(dict(comparison=label, **estimate(x)))

    for mode in (
        "q64_64",
        "q64_256",
        "q64_640",
        "q64_1280",
        "choice64_640",
        "joint64_640",
        "q8_640",
        "quant16",
        "shuffled",
        "online64_384",
        "common64_384",
        "exchange64_384",
        "nine",
    ):
        a = R(mode + "_transfer")
        own = d.get("rob_" + mode + "_own")
        for pop in range(a.shape[-2]):
            for i, s in enumerate(NAMES):
                v = a[:, i, 16:, pop, 0].mean(-1)
                same = 2 if mode == "nine" and pop == 2 else min(1, pop)
                # Only the common-panel nine-placement contrast has matched starts across rules.
                if mode == "nine" and pop == 1:
                    comp = R("nine_transfer")[:, 0, 16:, pop, 0].mean(-1)
                    comparison = "nine winning teacher"
                else:
                    comp = R("q64_640_transfer")[:, i, 16:, min(same, 1), 0].mean(-1)
                    comparison = "ordinary full-information teacher"
                rows.append(
                    dict(
                        condition=mode,
                        source=s,
                        population=["empty", "held", "shared"][pop],
                        reference=comparison,
                        return_mean=v.mean(),
                        return_sd=v.std(ddof=1),
                        own_mean=own[:, i, pop, 0].mean() if own is not None else "",
                        own_sd=own[:, i, pop, 0].std(ddof=1) if own is not None else "",
                        **estimate(50 * (v - comp)),
                    )
                )
        t = a[:, :, 16:, 1, 0].mean(-1)
        add(mode + " overall minus ordinary full-information", 50 * (t - base).mean(1))
        add(mode + " winning minus raw ordinary", 50 * (t[:, 0] - raw))
        if mode != "nine":
            add(mode + " winning minus losing", 50 * (t[:, 0] - t[:, 1]))
        if own is not None:
            rg = R("nine_reference")[:, :16, 1, 1] if mode == "nine" else ref
            for i, s in enumerate(NAMES):
                rec = dict(
                    source=s,
                    mode=mode,
                    own_return=own[:, i, 1, 0].mean(),
                    own_win=own[:, i, 1, 1].mean(),
                    own_draw=own[:, i, 1, 2].mean(),
                    **estimate(50 * (rg[:, i] - own[:, i, 1, 0])),
                )
                quality.append(rec)
    for key in ("online", "common", "exchange"):
        arr = d["coverage_" + key]
        tv = R(key + "64_384_transfer")[:, :, 16:, 1, 0].mean(-1)
        for i, label in enumerate(NAMES):
            fields = [
                "focal training visits",
                "distinct training positions",
                "distinct training moves",
                "training squared error",
            ]
            for j, field in enumerate(fields):
                coverage.append(
                    dict(
                        collection=key,
                        source=label,
                        measure=field,
                        **estimate(arr[:, i, j]),
                    )
                )
        if key != "common":
            add(
                key + " minus common, transfer",
                50
                * (tv - R("common64_384_transfer")[:, :, 16:, 1, 0].mean(-1)).mean(1),
            )
            add(
                key + " minus common, own return",
                50
                * (
                    R(key + "64_384_own")[:, :, 1, 0]
                    - R("common64_384_own")[:, :, 1, 0]
                ).mean(1),
            )
            add(
                key + " minus common, distinct positions",
                (arr[:, :, 1] - d["coverage_common"][:, :, 1]).mean(1),
            )
    for h, label in enumerate(("original", "quant16")):
        diag = R(label + "_board_recovery")
        add(label + " board reconstruction squared error", diag[:, :, 0].mean(1))
        add(
            label + " distinct / held positions",
            (diag[:, :, 1] / diag[:, :, 2]).mean(1),
        )
    curve = sorted((64, 256, 640, 1280))
    qown = np.stack([50 * (ref - R(f"q64_{s}_own")[:, :, 1, 0]) for s in curve], axis=2)
    qtrans = np.stack(
        [R(f"q64_{s}_transfer")[:, :, 16:, 1, 0].mean(-1) for s in curve], axis=2
    )
    for mode in ("choice", "joint"):
        own = 50 * (ref - R(mode + "64_640_own")[:, :, 1, 0])
        trans = R(mode + "64_640_transfer")[:, :, 16:, 1, 0].mean(-1)
        vals = []
        for b in range(len(own)):
            matched = []
            for i in range(16):
                x = qown[b, i]
                y = qtrans[b, i]
                if x.min() <= own[b, i] <= x.max():
                    order = np.argsort(x)
                    matched.append(
                        50 * (trans[b, i] - np.interp(own[b, i], x[order], y[order]))
                    )
            if matched:
                vals.append(np.mean(matched))
            matching.append(
                dict(
                    block=b + 100,
                    objective=mode,
                    matched=len(matched),
                    eligible=16,
                    mean=np.mean(matched) if matched else "",
                )
            )
        if len(vals) > 1:
            add(mode + " minus action values at interpolated equal own regret", vals)
    cross = (R("q0_choice1") + R("q1_choice0")) / 2
    for l in range(4):
        for label, arr in (
            ("values", R("q0_q1")),
            ("choices", R("choice0_choice1")),
            ("cross", cross),
        ):
            add(f"alignment {label} layer {l + 1}", arr[:, l].mean(1))
        add(
            f"cross minus average within layer {l + 1}",
            (cross[:, l] - (R("q0_q1")[:, l] + R("choice0_choice1")[:, l]) / 2).mean(1),
        )
    for i, label in enumerate(
        ("value squared error", "choice negative log probability", "joint summed loss")
    ):
        for split in range(2):
            add(
                label + (" on fitting" if not split else " on validation"),
                d["objective_loss"][:, i, split].mean(1),
            )
    for split in range(2):
        add(
            "joint value squared error " + ["fitting", "held"][split],
            R("joint64_640_value_error")[:, :, split].mean(1),
        )
    nine = R("nine_transfer")
    ordinary = R("q64_640_transfer")
    for j, label in ((1, "losing"), (8, "weighted cells"), (14, "random prize A")):
        for panel, ids in (
            (
                "common fixed informative",
                [i for i in range(16) if i not in (0, j, 4, 5)],
            ),
            ("fresh", range(16, 28)),
        ):
            f = d["families"]
            g1 = family(
                50 * (ordinary[:, 0, :, 1, 0] - ordinary[:, j, :, 1, 0]), ids, f
            ).mean(-1)
            g2 = family(50 * (nine[:, 0, :, 2, 0] - nine[:, j, :, 2, 0]), ids, f).mean(
                -1
            )
            for tag, v in (("ordinary", g1), ("nine", g2), ("change", g2 - g1)):
                add(f"stopping {tag}: winning minus {label}, {panel}", v)
    holm(rows)
    holm(extra)
    export(out / "conditions.tsv", rows)
    export(out / "conditions_contrasts.tsv", extra)
    export(out / "source_quality.tsv", quality)
    export(out / "coverage.tsv", coverage)
    export(out / "matched_source_regret.tsv", matching)
    (out / "condition_effects.json").write_text(
        json.dumps({r["comparison"]: r for r in extra}, indent=1)
    )
