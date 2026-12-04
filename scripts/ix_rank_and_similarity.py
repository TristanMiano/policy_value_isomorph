"""Publish each structured reward's teaching rank beside its win–loss ordering."""

import csv
from pathlib import Path

import numpy as np
from ix_extension_rankings import NAMES
from phase_ix_statistics import estimate, holm

OUT = Path(__file__).resolve().parents[1] / "experiments/phase_ix_extension/summary"


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write():
    ranks = [
        r
        for r in read("rankings.tsv")
        if (r["arm"], r["population"], r["panel"], r["weight"])
        == ("sampled", "direct", "all44", "job")
        and r["teacher"] in NAMES
    ]
    limits = {
        (r["game"], r["teacher"]): r
        for r in read("rank_uncertainty.tsv")
        if r["arm"] == "sampled" and r["panel"] == "all44"
    }
    measures = {
        (r["game"], r["teacher"]): r
        for r in read("reward_similarity.tsv")
        if r["metric"] == "win_loss"
    }
    doc = [
        "# Teaching rank and similarity to winning",
        "Teaching rank orders the 32 original rewards by the mean prize their students earned on 44 equally weighted later jobs, including winning. Students used 128 labeled boards and faced a uniformly random legal-move opponent from 96 withheld starts per independent group. Rank 1 has the highest measured mean. The rank interval is the middle 95% of 10,000 resamples of the 272 independent groups. [Rank calculations and paired tests](full_rankings.md)",
        "Similarity compares the prizes a teaching reward assigned to the same completed games with both players choosing uniformly among legal moves. Each win is paired with each loss in the same group and seat. A larger prize for the win earns one, a tie half and a larger prize for the loss zero. The percentages are means ± sample standard deviations across groups. Reversing the sign of ordinary winning preserves full information about the outcome while reversing every preference. [All reward definitions](../REWARD_GUIDE.md) · [Similarity intervals and numerical tests](reward_similarity.tsv)",
    ]
    with np.load(OUT / "reward_similarity_groups.npz") as data:
        analyses = []
        for index, (game, label) in enumerate(
            zip(data["games"], ["Tic-tac-toe", "Connect Four", "4×4 Reversi"])
        ):
            selected = sorted(
                [r for r in ranks if r["game"] == game], key=lambda r: float(r["rank"])
            )
            assert len({r["teacher"] for r in selected}) == 32
            lines = [
                "| Teaching rank | Central 95% rank range | Reward | Similarity to winning (%) |",
                "|---:|---:|---|---:|",
            ]
            for r in selected:
                key = (game, r["teacher"])
                lo, hi = [float(limits[key][k]) for k in ("rank_lo", "rank_hi")]
                mu, sd = [float(measures[key][k]) for k in ("mean", "sd")]
                digits = 3 if 99.95 < mu < 100 else 1
                lines.append(
                    f"| {int(float(r['rank']))} | {lo:g}–{hi:g} | {NAMES[key[1]]} | {mu:.{digits}f} ± {sd:.{digits}f} |"
                )
            doc.extend(["## " + label, "\n".join(lines)])
            order = [list(data["teachers"]).index(r["teacher"]) for r in selected]
            vals = data["win_loss"][index][:, order]
            top, bottom = vals[:, :8].mean(1), vals[:, -8:].mean(1)
            analyses.append(
                dict(
                    game=label,
                    top=estimate(top),
                    bottom=estimate(bottom),
                    **estimate(top - bottom),
                )
            )
        holm(analyses)
        doc += [
            "## Top eight and bottom eight",
            "These descriptive groups use the observed teaching ranks. The comparison averages the similarity of the first eight rewards and the last eight, equally weighted. The paired 95% intervals condition on this choice of rewards. Each group contains eight rewards and the difference is top minus bottom. A p-value measures extremeness under a zero difference for those groups. Holm adjustment covers the three games. The Reversi p-value falls below 1e−300, shown as 0 at machine precision. These comparisons measure alignment with the outcome.",
            "| Game | Top eight, mean % ± spread | Bottom eight, mean % ± spread | Difference in percentage points ± spread [95% interval] | Adjusted p |\n|---|---:|---:|---:|---:|\n"
            + "\n".join(
                f"| {r['game']} | {r['top']['mean']:.1f} ± {r['top']['sd']:.1f} | {r['bottom']['mean']:.1f} ± {r['bottom']['sd']:.1f} | {r['mean']:+.1f} ± {r['sd']:.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] | {r['p_holm']:.3g} |"
                for r in analyses
            ),
        ]
    reversi = analyses[-1]
    doc.append(
        f"In Reversi, losing was the only top-eight reward that always paid less for a win than a loss. If the question is how well those rewards can identify the winner in either direction, reversing just the ordinary losing score increases the top-eight mean by exactly 100/8 = 12.5 percentage points, to {reversi['top']['mean'] + 12.5:.1f} ± {reversi['top']['sd']:.1f}%. The bottom-eight mean remains {reversi['bottom']['mean']:.1f} ± {reversi['bottom']['sd']:.1f}%. This describes how the rewards relate to outcomes. It does not establish what feature of training made their representations reusable."
    )
    (OUT / "rank_and_similarity.md").write_text(
        "\n\n".join(doc) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    write()
