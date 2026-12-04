"""Compare all teaching rewards on identical continuations and compare their trained win rates."""

import numpy as np
from ix_extension_data import GAMES, OUT, TEACHERS
from ix_extension_rankings import NAMES
from ix_extension_records import read_record
from phase_ix_game import WIN_LINES, graph, rng

RULES = [
    "Win +1, draw 0, loss −1.",
    "Lose +1, draw 0, win −1.",
    "Earn one for a draw and zero otherwise.",
    "Pay a penalty of one for a draw and zero otherwise.",
    "Favor more occupied squares at the end.",
    "Favor fewer occupied squares at the end.",
    "Own more of the central square or squares.",
    "Own more of the four corners.",
    "Own more squares weighted by increasing row-order position.",
    "Own more lines one mark short of completion, with the last square empty.",
    "Form more same-color pairs on neighboring squares sharing an edge.",
    "Use fixed signed combination A of outcome, length, ownership and patterns.",
    "Use fixed signed combination B of the same eight features.",
    "Use fixed signed combination C of the same eight features.",
    "Assign arbitrary prize A to each final board and seat.",
    "Assign an independent arbitrary prize B to each final board and seat.",
    "With a nonending move, go from fewer than two to at least two immediate winning placements, or legal corner placements in Reversi.",
    "Accumulate the fraction of moves still available on one's turns after the board is half full.",
    "Unlock finishing squares in tic-tac-toe, a square above a disc in Connect Four, or new legal placements in Reversi.",
    "Own more squares on the outside border.",
    "Own more squares on the two diagonals descending from the top corners.",
    "Form more same-color neighboring pairs with both pieces on the border.",
    "Have more marks than the opponent in each side's best uncontested line.",
    "Reward squared mark counts in uncontested lines, summed across all lines.",
    "Have more pieces next to at least one empty square.",
    "Have more pieces with no same-color edge neighbor.",
    "Form more same-color horizontal neighbor pairs.",
    "Form more same-color vertical neighbor pairs.",
    "Have pieces in more distinct rows.",
    "Have pieces in more distinct columns.",
    "Own more of the top row.",
    "Own more of the bottom row.",
]
OUTCOME_ORDER = (1, 0, -1)


def counts_for_pair(scores: np.ndarray, outcomes: np.ndarray, high: int, low: int):
    """Each pair contains one game from each of the two outcome classes."""
    left = scores[:, outcomes == high]
    right = scores[:, outcomes == low]
    delta = left[:, :, None] - right[:, None, :]
    return (
        (delta > 0).sum((1, 2)),
        (delta == 0).sum((1, 2)),
        left.shape[1] * right.shape[1],
    )


def group_measures(uniform: np.ndarray, seats: np.ndarray, own: np.ndarray):
    # The uniform player uses the same legal-move draws independently of the scoring rule.
    if not np.all(uniform[:, :, 1:] == uniform[:1, :, 1:]) or not np.array_equal(
        uniform[0, :, 0], uniform[0, :, 1]
    ):
        raise ValueError("The scoring rules must describe the same complete games")
    scores = uniform[:, :, 0].astype(float)
    results = uniform[0, :, 1]
    strict = []
    ties = []
    ordered = []
    pairs = []
    preferences = []
    classes = []
    for seat in (0, 1):
        ix = seats == seat
        u = scores[:, ix]
        y = results[ix]
        above, tied, total = counts_for_pair(u, y, 1, -1)
        if not total:
            raise ValueError("A seat lacks a won or lost game")
        strict.append(above / total)
        ties.append(tied / total)
        preferences.append(np.stack([above, tied, total - above - tied], axis=-1))
        numerator = (above + tied / 2).astype(float)
        den = total
        for high, low in [(1, 0), (0, -1)]:
            a, t, n = counts_for_pair(u, y, high, low)
            numerator += a + t / 2
            den += n
        ordered.append(numerator / den)
        pairs.append([total, den])
        classes.append([int((y == k).sum()) for k in OUTCOME_ORDER])
    win_rate = 100 * own[..., :6, 1].sum(-1) / 96
    return dict(
        win_loss=100 * (np.mean(strict, 0) + np.mean(ties, 0) / 2),
        ties=100 * np.mean(ties, 0),
        all_outcomes=100 * np.mean(ordered, 0),
        absolute_error=np.abs(scores - results).mean(1),
        trained_win_rate=win_rate,
        win_rate_difference=win_rate - win_rate[0],
        score_sums=np.stack(
            [scores[:, results == k].sum(1) for k in OUTCOME_ORDER], -1
        ),
        pair_counts=np.array(pairs),
        win_loss_pair_counts=np.array(preferences),
        class_counts=np.array(classes),
    )


def report():
    from phase_ix_statistics import estimate, export, holm

    out = OUT
    blocks = list(range(100, 372))
    records = {}
    for game in GAMES:
        groups = []
        for block in blocks:
            d = out / game / f"b{block:03d}"
            with (
                read_record(d / "checks.npz") as c,
                read_record(d / "collection.npz") as cases,
                read_record(d / "sampled" / "group.npz") as fitted,
            ):
                groups.append(
                    group_measures(
                        c["uniform"][:32, :96], cases["seats"][:96], fitted["own"]
                    )
                )
        records[game] = {k: np.stack([g[k] for g in groups]) for k in groups[0]}
    dest = out / "summary"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(
        dest / "reward_similarity_groups.npz",
        groups=blocks,
        games=GAMES,
        teachers=TEACHERS,
        **{k: np.stack([records[g][k] for g in GAMES]) for k in groups[0]},
    )
    metrics = [
        "win_loss",
        "ties",
        "all_outcomes",
        "absolute_error",
        "trained_win_rate",
        "win_rate_difference",
    ]
    references = {
        "win_loss": 50.0,
        "all_outcomes": 50.0,
        "absolute_error": 0.0,
        "win_rate_difference": 0.0,
    }
    rows = []
    for metric in metrics:
        contrasts = []
        for game in GAMES:
            for i, teacher in enumerate(TEACHERS):
                x = records[game][metric][:, i]
                stat = estimate(x)
                reference = references.get(metric)
                row = dict(
                    metric=metric,
                    game=game,
                    teacher=teacher,
                    mean=stat["mean"],
                    sd=stat["sd"],
                    lo=stat["lo"],
                    hi=stat["hi"],
                    n=stat["n"],
                    reference=reference,
                    p="NA",
                    p_holm="NA",
                )
                if reference is not None and x.std() > 0:
                    row["p"] = estimate(x - reference)["p"]
                    contrasts.append(row)
                rows.append(row)
        if contrasts:
            holm(contrasts)
    export(dest / "reward_similarity.tsv", rows)
    write_guide(out, records, rows)
    return records, rows


def write_guide(out, records, rows):
    tables = {(r["metric"], r["game"], r["teacher"]): r for r in rows}

    def spread(metric, game, name, digits=1):
        r = tables[metric, game, name]
        if (
            metric == "win_loss"
            and 0 < r["mean"] < 100
            and round(r["mean"], digits) in (0, 100)
        ):
            digits = 3
        return f"{r['mean']:.{digits}f} ± {r['sd']:.{digits}f}"

    def grid(header, lines):
        return "\n".join(
            [
                "| " + " | ".join(header) + " |",
                "|" + "|".join(["---"] * len(header)) + "|",
                *["| " + " | ".join(row) + " |" for row in lines],
            ]
        )

    doc = [
        "# The 32 rewards and how closely they track ordinary winning",
        "Ordinary winning pays +1 for a win, 0 for a draw and −1 for a loss. To compare the scoring rules themselves, we applied all 32 to **the same completed games**. Both players chose legal moves uniformly. Every independent group used 96 previously withheld starting positions, 48 per focal seat. There were 272 groups per game. We also measured ordinary win rates when the independently trained originals actually pursued their respective rewards against the uniform opponent. Their actions can change the game they reach.",
        "**Win-over-loss ordering** pairs each won game with each lost game in the same group and seat. A rule gets one point for awarding the win the greater prize, half for an equal prize, and zero for preferring the loss. We average over pairs within each seat, then give the seats and independent groups equal weight. Thus 100% always prefers wins, 50% is balanced and 0% always prefers losses. A rule paying equally for all wins and losses also scores 50%. The tie rate in the numerical table distinguishes that case from irregular prizes. The first table gives mean percentage ± sample standard deviation (SD) over the 272 groups. [Paired intervals, ties and all outcome comparisons](summary/reward_similarity.tsv)",
        "Unless a rule says otherwise, ownership and pattern scores are measured on the terminal board, giving credit for the focal player's pieces and subtracting the opponent's. Counts are divided by the number of eligible squares, pairs or lines. An uncontested line contains no opponent piece. A line has three squares in tic-tac-toe and four in the other games. Three rules pay during the remaining moves. Creating two opportunities and enabling later placements give opposite payments to the two seats. Late choices credits the focal player's own available placements. [Exact normalizations and random seeds](README.md#what-earns-a-prize)",
    ]
    denominators = []
    for g, label in zip(GAMES, ["Tic-tac-toe", "Connect Four", "4×4 Reversi"]):
        won, drawn, lost = records[g]["class_counts"].sum((0, 1))
        pairs = records[g]["pair_counts"][:, :, 0].sum()
        denominators.append(
            [label, f"{won:,}", f"{drawn:,}", f"{lost:,}", f"{pairs:,}"]
        )
    doc.append(
        "Each game contributed 26,112 completed plays. A single play can appear in many pairs. The 272 independent groups supply the repetitions for uncertainty."
    )
    doc.append(
        grid(["Game", "Won", "Drew", "Lost", "Same-seat win–loss pairs"], denominators)
    )
    doc.append(
        grid(
            [
                "Teaching reward",
                "What earns the prize",
                "Tic-tac-toe %",
                "Connect Four %",
                "4×4 Reversi %",
            ],
            [
                [NAMES[n], RULES[i], *[spread("win_loss", g, n) for g in GAMES]]
                for i, n in enumerate(TEACHERS)
            ],
        )
    )
    doc += [
        "## How close are the actual payments and the trained players?",
        "**Payment distance** is the average absolute difference between a rule's prize and the ordinary −1/0/+1 payment on the same game. Zero means identical payments. Reversing a win or loss changes its payment by two units. The measure records changes in the size of the prize even when the ordering stays the same. **Trained win rate** is the percentage of the 96 withheld starts that the player trained on that rule won against the common uniform opponent. Each cell gives mean ± SD. The numerical table also gives the paired percentage-point change from the player trained to win and its 95% confidence interval.",
    ]
    doc.append(
        grid(
            [
                "Teaching reward",
                "Tic-tac-toe distance",
                "Connect Four distance",
                "Reversi distance",
                "Tic-tac-toe trained wins %",
                "Connect Four trained wins %",
                "Reversi trained wins %",
            ],
            [
                [
                    NAMES[n],
                    *[spread("absolute_error", g, n, 3) for g in GAMES],
                    *[spread("trained_win_rate", g, n) for g in GAMES],
                ]
                for n in TEACHERS
            ],
        )
    )
    doc += [
        "An additional ordering measure compares every pair whose ordinary outcomes differ, including win versus draw and draw versus loss. Each pair contributes in proportion to how often its outcomes occurred within the seat. The archived records contain counts by seat of strict preferences for wins, ties and strict preferences for losses, plus outcome counts and prize sums. The numerical table gives individual 95% confidence intervals estimated from variation between independent groups. Its two-sided p-values measure how extreme the observed mean would be under the reference of 50% ordering or zero difference in payment or win rate. Holm adjustment accounts for the nonconstant comparisons examined together within each metric across all three games. A printed p-value of zero for a variable measurement lies below numerical precision. These analyses followed the original ranking, using the same games and fixed scoring rules. [Group records](summary/reward_similarity_groups.npz)",
        "## Which rules use randomness?",
        "**Random board prizes A and B are fully randomized at assignment.** Each terminal board and focal seat gets its own fixed pseudorandom prize between −1 and +1. Repeated visits receive that same prize and a trained player chooses its highest predicted legal move. The three mixtures use randomness once to set weights on interpretable features. The weights below are signed and sum to one in absolute value. The final five columns concern board shape and ownership. Every other original reward has a fixed human-specified formula.",
    ]
    coefficients = []
    for i, name in enumerate(["A", "B", "C"]):
        w = rng(18, i).uniform(-1, 1, 8)
        w /= abs(w).sum()
        coefficients.append([name, *[f"{v:+.3f}" for v in w]])
    doc.append(
        grid(
            [
                "Mixture",
                "Win",
                "Draw",
                "Duration",
                "Center",
                "Corners",
                "Weighted cells",
                "Nearly completed lines",
                "Matching neighbors",
            ],
            coefficients,
        )
    )
    doc.append("## How close were the alternatives?")
    for game, label in zip(GAMES, ["Tic-tac-toe", "Connect Four", "4×4 Reversi"]):
        variants = TEACHERS[1:]
        ordering = sorted(variants, key=lambda n: -tables["win_loss", game, n]["mean"])
        distance = sorted(
            variants, key=lambda n: tables["absolute_error", game, n]["mean"]
        )
        names = ", ".join(
            f"{NAMES[n]} ({spread('win_loss', game, n)}%)" for n in ordering[:3]
        )
        rev = spread("absolute_error", game, "lose", 3)
        doc.append(
            f"**{label}.** The three alternatives most often favoring wins over losses were {names}. The smallest absolute payment distance was {NAMES[distance[0]]} at {spread('absolute_error', game, distance[0], 3)}. Ordinary losing reversed the preference in every win–loss pair, with payment distance {rev}."
        )
    doc.append(
        "In the two line games, the fullest uncontested line has an exact relationship to winning. At the first completed line, the winner has a full line and the loser has at most one fewer mark in an uncontested line. The resulting score is positive for the winner and negative for the loser. On a drawn full board, every line contains both colors and both scores are zero. This orders all three outcomes correctly while varying the size of the prize. Squaring and summing across every uncontested line also preserved the win–loss ordering on the sampled tic-tac-toe games, but in Connect Four the overlap between win and loss scores was larger."
    )
    boards = graph()
    lines = boards.cells[boards.end][:, WIN_LINES]
    x_marks = (lines == 1).sum(2)
    o_marks = (lines == -1).sum(2)
    x_outcome = (x_marks == 3).any(1).astype(int) - (o_marks == 3).any(1)
    squared = np.where(o_marks == 0, x_marks**2, 0) - np.where(
        x_marks == 0, o_marks**2, 0
    )
    x_prize = squared.sum(1) / (len(WIN_LINES) * 3**2)
    doc.append(
        f"We also checked the squared-line reward on all {len(lines):,} reachable tic-tac-toe ending boards. The following are exact ranges from X's perspective. O receives the opposite score on each board."
    )
    exact_rows = []
    for outcome, label in [(1, "X wins"), (0, "Draw"), (-1, "O wins")]:
        prizes = x_prize[x_outcome == outcome]
        exact_rows.append(
            [label, str(len(prizes)), f"{prizes.min():+.4f}", f"{prizes.max():+.4f}"]
        )
    doc.append(
        grid(
            ["Outcome", "Distinct boards", "Lowest X prize", "Highest X prize"],
            exact_rows,
        )
    )
    doc.append(
        "The reward most useful to a later player resembled winning to different degrees across games. In tic-tac-toe ordinary winning led and the fullest uncontested line came second. In Connect Four losing led despite reversing every win–loss preference. In 4×4 Reversi the leader rewarded matching pairs along the border and scored 98.8 ± 0.8% on win-over-loss ordering. The Reversi winner is determined by total disc count, so a reward based on local friendly pairs can closely track final victory. The independent groups vary games, starting positions and training. The reported random-prize results condition on two specific assignments, and the mixture results condition on three specific weight vectors. [All 32 teaching-reward ranks](summary/full_rankings.md)"
    )
    (out / "REWARD_GUIDE.md").write_text("\n\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    report()
