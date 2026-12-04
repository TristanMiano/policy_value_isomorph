"""Write self-contained descriptions and figures using the completed observations."""

import csv, json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase_ix_game import NAMES
from phase_ix_statistics import estimate
from phase_ix_detail import details

LABEL = dict(
    zip(
        NAMES,
        [
            "Winning",
            "Losing",
            "Drawing",
            "Avoiding a draw",
            "Long games",
            "Short games",
            "Center ownership",
            "Corner ownership",
            "Weighted squares",
            "Open pairs",
            "Adjacent pairs",
            "Mixture A",
            "Mixture B",
            "Mixture C",
            "Random prize A",
            "Random prize B",
        ],
    )
)
LABEL.update(
    cells="Raw board",
    menu="Legal moves only",
    untrained="Random 64-unit network",
    reconstruct="Reconstructing the board",
    shared="Shared, 16 labels per board",
    shared_matched="Shared, one label per board",
    shared_equal="Shared, 16 labels and 16× updates",
)


def tab(col, rows):
    return "\n".join(
        ["| " + " | ".join(col) + " |", "|" + "|".join(["---"] * len(col)) + "|"]
        + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    )


def fmt(row):
    return f"{row['mean']:+.3f} ± {row['sd']:.3f} [{row['lo']:+.3f}, {row['hi']:+.3f}]"


def ps(row):
    return f"{row['p_holm']:.3g}"


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def figures(d, out):
    names = d["teachers"]
    raw = names.index("cells")
    r = d["values"][:, :, 0, 0, 1, 16:, 1, 0]
    scores = (r[:, :16] - r[:, raw : raw + 1]).mean(0).reshape(16, 6, 2).mean(2) * 50
    order = np.argsort(-scores.mean(1))
    limit = np.abs(scores).max()
    fig, ax = plt.subplots(figsize=(9.2, 6.8), layout="constrained")
    im = ax.imshow(scores[order], cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_yticks(range(16), [LABEL[NAMES[i]] for i in order])
    ax.set_xticks(
        range(6),
        [
            "Squares",
            "Open pairs",
            "Mixtures",
            "Random prizes",
            "Connected\ngroups",
            "Opposite\npairs",
        ],
    )
    ax.set_title(
        "What each teacher added to the raw board", loc="left", fontweight="bold"
    )
    ax.set_xlabel("New scoring rule learned by the second player")
    for i, row in enumerate(scores[order]):
        for j, v in enumerate(row):
            ax.text(
                j,
                i,
                f"{v:+.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(v) > limit * 0.54 else "#17232d",
            )
    fig.colorbar(im, ax=ax, shrink=0.72, label="Percentage points of the payoff span")
    fig.savefig(out / "transfer.png", dpi=155)
    plt.close(fig)
    names = d["chain_names"]
    ix = names.index("cells")
    labels = [i for i, v in enumerate(names) if v in NAMES]
    direct = d["chain_direct"][:, :, 16:, 1, 0].mean(-1)
    third = d["chain_trained"][:, :, :, :, 16:, 1, 0].mean((2, 3, 4))
    fig, ax = plt.subplots(figsize=(8.7, 4.6), layout="constrained")
    for x, shift, col, label in [
        (direct, -0.13, "#1d6484", "Second player"),
        (third, 0.13, "#bb4d20", "Third player"),
    ]:
        v = 50 * (x[:, labels] - x[:, ix : ix + 1])
        s = [estimate(u) for u in v.T]
        m = np.array([z["mean"] for z in s])
        ax.errorbar(
            m,
            np.arange(len(m)) + shift,
            xerr=[z["hi"] - z["mean"] for z in s],
            fmt="o",
            capsize=3,
            color=col,
            label=label,
        )
    ax.axvline(0, color=".5", lw=1)
    ax.set_yticks(range(len(labels)), [LABEL[names[i]] for i in labels])
    ax.invert_yaxis()
    ax.set_xlabel(
        "Advantage over a raw-board ancestor (percentage points of the payoff span)"
    )
    ax.set_title("What survived an intermediate reward", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    fig.savefig(out / "generations.png", dpi=155)
    plt.close(fig)


def publish(d, info, br, out):
    figures(d, out)
    cond = json.loads((out / "condition_effects.json").read_text())
    names = d["teachers"]
    chain = d["chain_names"]
    n = len(d["values"])
    reg = br["scores"]
    order = sorted(NAMES, key=lambda name: -reg[name]["fresh"]["mean"])
    psort = br["weight_sensitivity"]
    cscore = info["chain_scores"]
    rr = read(out / "teachers.tsv")

    def effect(label):
        return fmt(cond[label])

    def rowscore(s):
        return reg[s]["adv"]

    def groupstat(key):
        return [
            (LABEL[s], fmt(cscore["direct"][s]), fmt(cscore[key][s]))
            for s in chain
            if s in NAMES or s == "shared_matched"
        ]

    text = [
        "# Which tic-tac-toe rewards taught later players useful distinctions?",
        "A teacher is a network trained to play for one terminal prize. Its representation is the list of numbers it computes internally from a board. We froze those numbers' generating weights, gave a new player 128 examples scored for a different prize, then measured what that player actually earned against an opponent choosing uniformly among legal moves. Both seats count equally. The main comparison starts from previously withheld, nonempty positions with the evaluated player to move. The two seats, rewards and opponents stay matched when comparing teachers.",
        f"**{LABEL[order[0]]} had the highest average return among the 16 individual teaching rewards on the new prizes.** Its advantage over learning directly from raw board cells was {fmt(rowscore(order[0]))}. The next two were {LABEL[order[1]].lower()} and {LABEL[order[2]].lower()}. Across the original, fixed rewards the development study selected winning. On the fresh prizes, the top two differed by {fmt(psort['all']['difference'])}. The ranking answers a question about the specified mix of later uses.",
        "A point in the following advantage and regret tables is one percentage point of the declared two-unit prize range from −1 to +1. A difference of 0.5 points therefore means 0.010 more expected prize. Positive advantage favors the first method. Regret measures the payoff forgone relative to the best possible player against the same opponent. Smaller regret means better play. An entry written as mean ± SD [lower, upper] gives the average, the sample standard deviation (spread of independent repeats), and the individual 95% confidence interval for the mean.",
        f"**The winning teacher’s advantage changed from {fmt(info['initial'])} in the second player to {fmt(info['final'])} in the third.** Both are relative to a raw-board ancestor given the same number of generations. The paired change was {fmt(info['primary'][3])}. The signed ratio of the third advantage to the second was {100 * info['retention_ratio']:.1f}% (paired block-resampling interval {str([round(100 * v, 1) for v in info['ratio_95']]) + '%' if info['ratio_95'] else 'unbounded by the denominator data'}). A negative ratio means the descendants of raw cells finished ahead. This is a ratio of two differences in payoff, without an interpretation as the fraction of board information retained.",
        "## Rewards, players and repeats",
        "Winning pays more for completing a line than the opponent, and losing reverses that score. Drawing pays one for a tie and zero otherwise. Avoiding a draw reverses the draw score. Long games reward later endings and short games reward earlier ones. Center ownership compares the two seats’ marks in the center, corner ownership averages the four corner marks, and weighted squares gives greater weight to later cells in row order. Open pairs count lines with two matching marks and an empty square. Adjacent pairs count edge-neighboring pairs of matching marks. Both use own minus opposing counts. Mixtures A–C independently weight these structured features. Random prizes A and B assign a fixed random payoff to each final board and seat. Exact formulas, scales and worked examples appear in the [reward registry](../REGISTRY.md).",
        "There were 16 fixed rewards in six families. Each confirmation repeat added two independent new rewards in each of six families. Four families varied square ownership, open pairs, feature mixtures and random prizes. Two entirely reserved families scored the largest connected group of marks or matching marks opposite each other across the center. Primary fresh results give all six equal weight. The raw-board player sees the nine signed cells and turn. A shared teacher learns all 16 fixed prizes in the same network. The equal-label-budget version sees one reward label for each sampled board, just as a single teacher does.",
        f"The pilot used five independent groups. Confirmation used {n} new groups with two independent partitions of boards per group and two source initializations per partition ({4 * n} separately fitted combinations). Rotations and reflections of one board always belong to the same partition. Each group drew its own new rewards, for {12 * n} fresh draws in total. All payoff expectations integrate over every legal reply of the uniform opponent for the given fitted player. Intervals measure variation across training, boards and fresh rewards. Games or individual moves within a group never count as independent groups. [Allocation fixed before confirmation](../CONFIRMATION.md)",
        "## Four comparisons fixed before confirmation",
        "The p-value measures how extreme the observed paired mean difference is under a zero-mean reference and a Student t model for independent group means. Holm’s adjustment accounts for examining all four primary differences. The second interval resamples whole groups and, inside them, paired new reward draws within each family. For the first comparison the 14 target rewards were fixed.",
        tab(
            [
                "Comparison",
                "Mean ± SD [95% interval]",
                "p",
                "Holm p",
                "Group-and-target 95% interval",
            ],
            [
                (
                    r["comparison"],
                    fmt(r),
                    f"{r['p']:.3g}",
                    ps(r),
                    (
                        ", ".join(f"{v:+.3f}" for v in r["nested_95"])
                        if r["nested_95"]
                        else "Fixed rewards"
                    ),
                )
                for r in info["primary"]
            ],
        ),
        "## What changed the ranking?",
        "The fixed column excludes a teacher’s own reward and weights each remaining family equally. Entries from different rows can therefore average different targets. The fresh column compares every teacher on identical targets. Rank range gives the best and worst place among the 16 single-reward teachers in individual confirmation groups.",
        tab(
            [
                "Teaching reward or control",
                "Fixed regret, mean ± SD",
                "Fresh regret, mean ± SD",
                "Fresh advantage over raw cells, mean ± SD [95% interval]",
                "Observed rank",
            ],
            [
                (
                    LABEL[s],
                    f"{reg[s]['fixed']['mean']:.2f} ± {reg[s]['fixed']['sd']:.2f}",
                    f"{reg[s]['fresh_regret']['mean']:.2f} ± {reg[s]['fresh_regret']['sd']:.2f}",
                    fmt(rowscore(s)),
                    next(
                        (
                            f"{int(float(v['min_rank']))}–{int(float(v['max_rank']))}"
                            for v in rr
                            if v["source"] == s and v["min_rank"]
                        ),
                        "—",
                    ),
                )
                for s in [*order, *names[16:]]
            ],
        ),
        "The legal-moves-only player learns nine constant move scores, then chooses the highest legal one. The random network has the same hidden layers as a trained teacher but keeps its initial weights. Board reconstruction trains it to reproduce the ten inputs. The richer shared controls train on all 16 rewards for every sampled board, with either the same number of updates or 16 times as many.",
        "![Transfer from each original reward to each fresh family](transfer.png)",
        tab(
            [
                "Target weighting",
                "First on average",
                "Second",
                "First minus second, mean ± SD [95% interval]",
            ],
            [
                (label, LABEL[v["first"]], LABEL[v["second"]], fmt(v["difference"]))
                for label, v in psort.items()
            ],
        ),
        f"Rank correlation compares the ordering of teachers, with +1 for the same order and −1 for its reversal. The pilot order compared with individual confirmation orders gave {fmt(br['rank_stability']['fixed'])} for fixed rewards and {fmt(br['rank_stability']['fresh'])} for new rewards. In the 60 of 240 ordered distinct fixed-reward pairs with the least overlap of optimal move sets, teachers gained {fmt(br['optimal_choice_overlap']['lowest'])} over raw cells. In the 60 with the most overlap they gained {fmt(br['optimal_choice_overlap']['highest'])}. ‘Overlap’ here counts boards on which the entire set of best moves was identical. The mean overlaps in these two groups were {100 * br['optimal_choice_overlap']['lowest']['mean_agreement']:.1f}% and {100 * br['optimal_choice_overlap']['highest']['mean_agreement']:.1f}% of 4,520 decision boards. There were no distinct positive-affine or rotation-equivalent ordinary fixed prizes, so giving each equivalent objective one share reproduces the reported weights. Reversed rewards retain separate shares.",
        "## What survives into the third player?",
        "The second player learns one of three intermediate purposes from the original hidden activities. We freeze its new 32-number hidden layer. The third player sees only that layer and learns a fresh final prize. Each comparison with raw cells uses the same intermediate purpose, final prize, label budgets, starts and final decision rule. The table averages winning, owning the center and building open pairs as intermediate purposes. Each uses 128 labeled boards, as does the final learner.",
        tab(
            [
                "Original teaching signal",
                "Second player advantage",
                "Third player advantage",
            ],
            groupstat("trained"),
        ),
        "![Two- and three-generation advantages with individual 95% intervals](generations.png)",
        tab(
            [
                "How the middle layer was trained",
                "Winning ancestor advantage over matched raw ancestor",
            ],
            [
                (label, fmt(cscore[key]["win"]))
                for key, label in [
                    ("through winning", "Winning"),
                    ("through center", "Owning the center"),
                    ("through open pairs", "Building open pairs"),
                    ("random", "Untrained random hidden layer"),
                    (
                        "permuted",
                        "Intermediate labels reassigned among boards with identical legal menus",
                    ),
                    ("deep_final", "Both layers trained on the final purpose"),
                ]
            ],
        ),
        f"Across the seven original rewards followed into generation three, the direct and third-generation rankings had mean correlation {fmt(info['rank_persistence']['trained'])}. Only those seven individual ancestors were tested through an intermediate reward. The equal-budget shared teacher and raw cells supply the two additional ancestors. The shift can reflect ease of fitting, compression into 32 activities, and what the intermediate examples teach. Each deeper representation is a deterministic function of the earlier one at evaluation time.",
        "## Where the result comes from",
        "A source trained on action values predicts what each legal move earns under optimal subsequent focal play against the uniform opponent. A choice-trained source predicts an equal share for each optimal move. Joint training fits both targets with separate outputs. Only the hidden activities reach the new player. The following differences average the 16 source rewards and the twelve fresh targets. Interaction training learns from terminal prizes received in actual games. The active player chooses a uniform move one fifth of the time and otherwise its favorite move. Common experience uses the same uniformly played games for every reward. Exchanged experience rescores another teacher’s games for the current prize.",
        tab(
            [
                "Change in the teaching setup",
                "Mean paired difference ± SD [95% interval]",
            ],
            [
                (label, effect(key))
                for label, key in [
                    (
                        "Only eight hidden units versus 64",
                        "q8_640 overall minus ordinary full-information",
                    ),
                    (
                        "Round each hidden activity to one of 16 levels",
                        "quant16 overall minus ordinary full-information",
                    ),
                    (
                        "Shuffle which board supplies the activities",
                        "shuffled overall minus ordinary full-information",
                    ),
                    (
                        "Learn optimal choices versus action values",
                        "choice64_640 overall minus ordinary full-information",
                    ),
                    (
                        "Learn both choices and returns versus returns alone",
                        "joint64_640 overall minus ordinary full-information",
                    ),
                    (
                        "Learn through play versus shared random games",
                        "online minus common, transfer",
                    ),
                    (
                        "Exchange another teacher’s games versus shared random games",
                        "exchange minus common, transfer",
                    ),
                    (
                        "Change in win-over-lose advantage when games always last nine moves, common informative fixed rewards",
                        "stopping change: winning minus losing, common fixed informative",
                    ),
                ]
            ],
        ),
        f"A weighted sum fitted to recover the cells and turn from the first 64 hidden activities had held-board mean squared error {effect('original board reconstruction squared error')}. The corresponding value after rounding was {effect('quant16 board reconstruction squared error')}. The mean fractions of distinct withheld codes were {effect('original distinct / held positions')} and {effect('quant16 distinct / held positions')}. Distinguishing boards, cheaply recovering them, and learning the right moves for a new purpose measure different properties.",
        "Exact full-information training shares fitting boards, board encodings, initial weights and updates across rewards. Its variation across teachers therefore requires no change in the boards a teacher visits. In the interaction comparison, exchanging games also changes subsequent play and the distribution of prizes conditional on an action. It cannot isolate a purely causal effect of coverage. Playing all nine placements gives 5,920 possible decision positions and 126 endings, including 36 with a line for both seats. With a fixed nine placements, the long and short rewards are constant. Their improvement denominators are zero. The common-position comparison removes both duration targets and reweights the other represented families equally.",
        "## Scope of the result",
        "These measurements answer Value Logic’s question about judging a judge in one operational sense. A player trained to judge moves for an earlier purpose can make some later purposes easier to learn. Its standing changes with the later purposes, label budget, architecture and number of generations. The experiment pays the selected prizes by construction. Preferring one final purpose would require a reason to choose that distribution of prizes. Ordinary and nine-placement tic-tac-toe, a uniform opponent, exact move-value labels and the chosen neural architectures define the tested scope. [Experimental contract and prior work](../CONTRACT.md)",
        "The [companion tables](details.md) report learning curves, actual returns and ordinary outcomes, fit quality, interaction coverage, calibration, alternative start populations and practical precision. The [record guide](../README.md) maps each reported comparison to the individual fitted players and their game records.",
    ]
    unit = text.pop(next(i for i, p in enumerate(text) if p.startswith("A point in")))
    text.insert(2, unit)
    text.insert(
        2,
        "Winning rewards the ordinary game outcome. A mixed reward pays a weighted combination of features such as lines, game length and ownership of squares. The comparison player that learns from raw cells receives the board and the turn directly. Each weighted-sum reader chooses its highest-scoring legal move, taking the first in row order at a tie.",
    )
    i = text.index("## Where the result comes from")
    text[i:i] = [
        "The relative advantage can shrink even if the better original still teaches a better descendant. The next table follows winning versus two individual teachers on exactly the same new prizes. Random prize A assigns unrelated fixed numbers to terminal boards and was the weakest recursive representative during development. For a different view, the payoff earned by winning's descendant changed by "
        + fmt(info["absolute_change"]["win"])
        + " span points in absolute terms when adding the intermediate learner. For raw cells the absolute change was "
        + fmt(info["absolute_change"]["cells"])
        + ".",
        tab(
            [
                "Winning compared with",
                "Second player advantage",
                "Third player advantage",
                "Paired change",
            ],
            [
                (
                    LABEL[s],
                    *[
                        fmt(info["winning_lineage"][s][key])
                        for key in ("second", "third", "change")
                    ],
                )
                for s in ("lose", "prize_a")
            ],
        ),
    ]
    i = next(i for i, p in enumerate(text) if p.startswith("![Transfer"))
    first_pair = next(
        v
        for v in read(out / "teacher_pairs.tsv")
        if v["panel"] == "fresh common"
        and {v["teacher"], v["reference"]} == set(order[:2])
    )
    text.insert(
        i,
        "The two leading fresh teachers were selected from the same results. Their two-sided comparison gives p = "
        + f"{float(first_pair['p']):.3g}"
        + " and Holm-adjusted p = "
        + f"{float(first_pair['p_holm']):.3g}"
        + " across the 240 fixed and fresh teacher pairs. The family-specific rankings are descriptive, with individual paired intervals.",
    )
    i += 1
    text.insert(
        i,
        tab(
            [
                "What was supplied to the target player",
                "Winning teacher minus this control",
                "Holm p for five contrasts",
            ],
            [
                (LABEL[key], fmt(v), ps(v))
                for key, v in info["winning_controls"].items()
            ],
        ),
    )
    (out / "results.md").write_text("\n\n".join(text) + "\n", encoding="utf8")
    details(d, out, cond)
