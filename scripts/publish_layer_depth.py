"""Publish layer curves, cross-depth matrices and reproducible numerical comparisons."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from layer_depth_data import OUT, METHODS
from layer_depth_summary import load

GAMES = {"tictactoe": "Tic-tac-toe", "connect4": "Connect Four"}
NAMES = {
    "policy": "Policy copy",
    "frequencyQ": "Move frequency, Q",
    "frequencyV": "Move frequency, V",
    "terminalQ": "VNM final move, Q",
    "terminalV": "VNM final move, V",
    "probQ": "Probability-normalized frequency, Q",
    "centeredQ": "Sum-constrained frequency, Q",
}
COLORS = {
    "policy": "#55575f",
    "frequencyQ": "#2b75a8",
    "frequencyV": "#288677",
    "terminalQ": "#a0772e",
    "terminalV": "#b34d34",
    "probQ": "#7258a0",
    "centeredQ": "#27866f",
}


def fmt(s, n=3, scale=1):
    return f"{scale * s['mean']:.{n}f} ± {scale * s['sd']:.{n}f}"


def row(vals):
    return "| " + " | ".join(vals) + " |"


def figures(summary, audit):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.6), sharex=True, sharey="row")
    for col, (game, title) in enumerate(GAMES.items()):
        key = "deep/" + game
        s = summary[key]
        aud = audit[key]
        for panel, methods in enumerate(
            (
                ("policy", "frequencyQ", "frequencyV", "terminalV"),
                ("frequencyQ", "centeredQ", "probQ"),
            )
        ):
            ax = axes[panel, col]
            for m in methods:
                if panel:
                    series = aud[m + "/gap"]
                else:
                    name = "frequencyQ" if m == "policy" else m
                    measure = "source_policy" if m == "policy" else "source"
                    series = [s[f"640/{name}/{measure}/{i}/{i}"] for i in range(1, 5)]
                x = np.arange(1, 5)
                ax.plot(
                    x,
                    [v["mean"] for v in series],
                    color=COLORS[m],
                    marker="o",
                    ms=4,
                    label=NAMES[m],
                    lw=1.8,
                    ls="--" if m == "policy" else "-",
                )
                ax.fill_between(
                    x,
                    [v["ci"][0] for v in series],
                    [v["ci"][1] for v in series],
                    color=COLORS[m],
                    alpha=0.11,
                )
            ax.grid(axis="y", alpha=0.20)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks(range(1, 5))
            ax.set_xlim(0.85, 4.15)
            if not panel:
                ax.set_title(title)
                ax.set_ylim(-0.025, 1.02)
            else:
                ax.axhline(0, color="#777", lw=0.7)
                ax.set_xlabel("Hidden layer (input → output)")
    axes[0, 0].set_ylabel("Similarity to frozen policy (0–1)")
    axes[1, 0].set_ylabel("Same-objective minus cross-objective similarity")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.52, 0.515),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(
        left=0.10, right=0.98, top=0.91, bottom=0.10, hspace=0.39, wspace=0.15
    )
    fig.suptitle(
        "How the training objective changes whole layers", fontweight="bold", y=0.98
    )
    fig.savefig(OUT / "layers.png", dpi=165)
    plt.close(fig)
    fig, axes = plt.subplots(
        2, 4, figsize=(12.4, 6), sharex=True, sharey=True, layout="constrained"
    )
    for r, (g, label) in enumerate(GAMES.items()):
        for c, m in enumerate(METHODS[1:]):
            a = axes[r, c]
            src = summary["deep/" + g]
            vals = np.array(
                [
                    [src[f"640/{m}/source/{i}/{j}"]["mean"] for j in range(1, 5)]
                    for i in range(1, 5)
                ]
            )
            im = a.imshow(vals, vmin=0, vmax=1, cmap="viridis", aspect="equal")
            a.set_xticks(range(4), range(1, 5))
            a.set_yticks(range(4), range(1, 5))
            for i, j in np.ndindex(vals.shape):
                a.text(
                    j,
                    i,
                    f"{vals[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if vals[i, j] < 0.45 else "#141414",
                )
            if r == 0:
                a.set_title(NAMES[m], fontsize=11)
            if c == 0:
                a.set_ylabel(label + "\nPolicy layer")
            if r == 1:
                a.set_xlabel("Value layer")
    fig.colorbar(im, ax=axes.ravel(), shrink=0.73, label="Mean similarity")
    fig.suptitle(
        "Every frozen policy layer compared with every value layer", fontweight="bold"
    )
    fig.savefig(OUT / "cross_layer.png", dpi=160)
    plt.close(fig)


def publish():
    summary = load(OUT / "summary.json.gz")
    audit = load(OUT / "audit.json.gz")["summary"]
    sem = load(OUT / "semantics.json.gz")["summary"]
    controls = load(OUT / "controls.json.gz")["summary"]
    c = json.loads((OUT / "contrasts.json").read_text())
    figures(summary, audit)
    out = [
        "# Whole-layer comparisons",
        "",
        "A policy picks the highest-scoring legal move. A Q reconstruction predicts a score for each action from the current board. A V reconstruction gives a single score to each board reached by a candidate. Move frequency means the number of recorded visits taking an action divided by all visits to its parent board. Von Neumann–Morgenstern (VNM) final-move value predicts the expected signed, discounted demonstrated frequency of the last move under uniformly random continuations in both seats. Definitions, training settings, tie handling and source information are in the [study guide](README.md).",
        "",
        "Each cell gives the mean ± sample standard deviation across ten independently trained original players per game. Each original has two board partitions and two reconstruction starts per partition. Each geometry panel contains 256 distinct held decision boards, equally weighted. Geometry compares the centered tables of how similarly each pair of boards activates a layer. It ranges from zero to one. The same-objective gap subtracts cross-objective similarity with independent starts from the average of the policy–policy and value–value similarities. Small gaps can accompany low absolute similarity when same-objective repeats also differ.",
        "",
    ]
    for key, s in summary.items():
        family, g = key.split("/")
        title = GAMES[g]
        L = 4 if family == "deep" else 2
        aud = audit[key]
        out += [f"## {title}, {L} hidden layers", ""]
        for metric, heading in (
            ("source", "Similarity to the actual frozen policy"),
            ("gap", "Same-objective gap"),
            (
                "distance",
                "Correlation of Euclidean board distances, independent policy copy and value",
            ),
        ):
            out += [
                f"### {heading}",
                "",
                row(["Model", *[f"Layer {i}" for i in range(1, L + 1)]]),
                row(["---", *(["---:"] * L)]),
            ]
            if metric == "source":
                out.append(
                    row(
                        [
                            "Policy copy",
                            *[
                                fmt(s[f"640/frequencyQ/source_policy/{i}/{i}"])
                                for i in range(1, L + 1)
                            ],
                        ]
                    )
                )
            for m in METHODS[1:]:
                out.append(
                    row(
                        [
                            NAMES[m],
                            *[
                                fmt(s[f"640/{m}/{metric}/{i}/{i}"])
                                for i in range(1, L + 1)
                            ],
                        ]
                    )
                )
            if metric != "distance":
                for m in ("centeredQ", "probQ"):
                    out.append(
                        row([NAMES[m], *[fmt(x) for x in aud[m + "/" + metric]]])
                    )
            out.append("")
        out += [
            "### What can be read from each layer?",
            "",
            "For every previously withheld symmetry group, train a linear reader on other withheld groups and evaluate on this one. The three numbers in each cell are next-move accuracy, percentage of variation explained in the mover's uniformly continued winning chance, and percentage explained in the best available demonstrated-final-move expected score. Negative explained variation is more squared error than the fitting mean. Draws are included in calculating the probabilities. Tic-tac-toe labels are exact. Connect Four uses fresh 96-path estimates. The independently fitted readers do not alter the deployed player.",
            "",
            row(["Model", *[f"Layer {i}" for i in range(1, L + 1)]]),
            row(["---", *(["---:"] * L)]),
        ]
        for m in ("source", *METHODS):
            out.append(
                row(
                    [
                        NAMES.get(m, "Frozen original"),
                        *[
                            " / ".join(fmt(v, 1, 100) for v in layer[:3])
                            for layer in sem[key][m]
                        ],
                    ]
                )
            )
        out += [
            "",
            "### What happens when the frozen policy supplies a value layer?",
            "",
            "Fit a linear translation on up to 768 training boards and run the recipient's remaining layers with translated held activities. Values are percentages of choices changed. For Q, all legal outputs on a held board change together. For V, replace one candidate's score, holding competing moves fixed, and retain candidates whose successor is also held. The twin uses an independent fit of the recipient objective as the supplier.",
            "",
            row(
                [
                    "Receiving model and supplier",
                    *[f"Layer {i}" for i in range(1, L + 1)],
                ]
            ),
            row(["---", *(["---:"] * L)]),
        ]
        for m in METHODS[1:]:
            for direction, label in (
                ("original_to_fit", "original → fitted"),
                ("twin_to_fit", "twin → fitted"),
                ("fit_to_original", "fitted → original"),
            ):
                out.append(
                    row(
                        [
                            NAMES[m] + " · " + label,
                            *[fmt(v[0], 1, 100) for v in aud[m + "/" + direction]],
                        ]
                    )
                )
        out += [
            "",
            "### Fitting and play",
            "",
            "Each reconstruction plays the legal action with the highest predicted score, with lowest-index ties. Agreement is on all held evaluation decision boards. External win/draw/loss gives both seats and four opponent groups equal weight. Self-draw measures draws playing an exact copy. Loss is negative log probability for the policy, and mean squared error for value predictions, with equal root weight and legal moves averaged within root.",
            "",
            "| Model | Fitting loss | Agreement % | Win % | Draw % | Loss % | Self-draw % |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        out.append(
            row(
                [
                    "Frozen original",
                    "see source record",
                    fmt(s["source/agreement"], 1, 100),
                    *[
                        fmt(s["source/" + x], 1, 100)
                        for x in ("win", "draw", "loss", "self_draw")
                    ],
                ]
            )
        )
        for m in METHODS:
            out.append(
                row(
                    [
                        NAMES[m],
                        fmt(s[f"fit/{m}/loss"], 4),
                        fmt(s[f"fit/{m}/agreement"], 1, 100),
                        *[
                            fmt(s[f"game/{m}/{x}"], 1, 100)
                            for x in ("win", "draw", "loss")
                        ],
                        fmt(s[f"fit/{m}/self_draw"], 1, 100),
                    ]
                )
            )
        for m in ("centeredQ", "probQ"):
            out.append(
                row(
                    [
                        NAMES[m],
                        fmt(aud[m + "/loss"], 4),
                        fmt(aud[m + "/agreement"], 1, 100),
                        *[fmt(v, 1, 100) for v in aud[m + "/wdl"]],
                        fmt(aud[m + "/self_draw"], 1, 100),
                    ]
                )
            )
        out.append("")
        if family == "deep":
            out += [
                "### Identical-board and board-feature controls",
                "",
                "Each row reports the paired same-objective gap. The identical-board control trains every method on the same batch of continuing boards, averaging the two scalar targets over available training arrivals. The other controls subtract each layer's linear prediction from the named public board features before comparing the remaining activities.",
                "",
                "| Model and control | Layer 1 | Layer 2 | Layer 3 | Layer 4 |",
                "|---|---:|---:|---:|---:|",
            ]
            for m in METHODS[1:]:
                for condition, label in (
                    ("matched/raw", "identical fitting boards"),
                    ("natural/ply_turn", "remove turn and move count"),
                    ("natural/cells_turn", "remove linear cells and turn"),
                ):
                    out.append(
                        row(
                            [
                                NAMES[m] + " · " + label,
                                *[
                                    fmt(v)
                                    for v in controls[g][condition + "/" + m + "/gap"]
                                ],
                            ]
                        )
                    )
            out.append("")
    out += [
        "## Paired differences from comparisons on the same objective",
        "",
        "Each interval is an individual 95% confidence interval on the mean gap. Two-sided p-values give the chance, under a zero-mean gap, of a result at least as extreme. Holm adjustment accounts for examining 32 game, objective and layer combinations. The individual player means and the comparisons of adjacent layers are in [contrasts.json](contrasts.json).",
        "",
        "| Game | Value objective | Layer | Gap ± spread | 95% interval | Raw p | Adjusted p |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in c["primary"]:
        lo, hi = r["ci"]
        out.append(
            row(
                [
                    GAMES[r["game"]],
                    NAMES[r["method"]],
                    str(r["layer"]),
                    fmt(r),
                    f"[{lo:.3f}, {hi:.3f}]",
                    f"{r['p']:.3g}",
                    f"{r['adjusted_p']:.3g}",
                ]
            )
        )
    out += [
        "",
        "## Examples of remaining visit-count disagreement",
        "",
        "First measured disagreement for original 220, first split and fit. Moves start at zero. A tic-tac-toe board is row-major. Connect Four is column-major from bottom to top. X and O are shown by their marks. Predicted frequencies are multiplied by the same total visits as the original counts. A raw regression can assign a negative number or fail to sum to that total. For a fitted V example, every legal successor also belongs to the fitting partition.",
        "",
        "| Game and model | Board, then next player | Legal moves | Visits | Observed counts | Predicted counts | Original → fitted |",
        "|---|---|---|---:|---|---|---|",
    ]
    for g in GAMES:
        examples = load(OUT / "deep" / g / "block_220" / "control_0.json.gz")[
            "examples"
        ]
        for name, r in examples.items():
            cells = "".join({0: ".", 1: "X", -1: "O"}[v] for v in r["board"][:-1])
            n = 3 if g == "tictactoe" else 6
            position = "/".join(cells[i : i + n] for i in range(0, len(cells), n))
            out.append(
                row(
                    [
                        GAMES[g]
                        + " "
                        + NAMES[name.split("/")[0]]
                        + " ("
                        + name.split("/")[1]
                        + ")",
                        position + " " + ("X" if r["board"][-1] == 1 else "O"),
                        str(r["moves"]),
                        str(r["total"]),
                        str(r["observed"]),
                        ", ".join(f"{v:.2f}" for v in r["predicted"]),
                        f"{r['original']} → {r['choice']}",
                    ]
                )
            )
    (OUT / "results.md").write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    publish()
