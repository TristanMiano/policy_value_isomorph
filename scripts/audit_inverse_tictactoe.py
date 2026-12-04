"""Separate a return definition's effect from imperfect fitting with full-policy access."""

import json

import numpy as np
import torch

from report_inverse_value import adjust, stats
from run_inverse_value import Evaluation, OUT, SMALL, actors, exact_targets, finite_game
from score_inverse_value import predict


def example_boards(b, block):
    """Show count and return predictions on well-observed disagreements, without refitting."""
    with np.load(SMALL / f"block_{block:02}" / "baseline.npz") as data:
        counts = b.dense(data["fixed_0_counts"])
    split = b.split(block, 0)
    examples = []
    for label, part in (("fitted", 0), ("withheld", 2)):
        roots = np.flatnonzero((split == part) & (counts.sum(1) > 0))
        for i in sorted(roots, key=lambda row: -int(counts[row].sum())):
            board = "".join({0: ".", 1: "X", -1: "O"}[c] for c in b.states[i].board)
            seat = "X" if b.side[i] == 1 else "O"
            legal = np.flatnonzero(b.legal[i])
            frequency = predict("tictactoe", "frequency", board, seat)[legal]
            obs = counts[i, legal]
            if np.argmax(obs) != np.argmax(frequency):
                examples.append(
                    dict(
                        population=label,
                        board=board,
                        seat=seat,
                        legal=legal.tolist(),
                        counts=obs.astype(int).tolist(),
                        visits=int(obs.sum()),
                        predicted_counts=(obs.sum() * frequency).tolist(),
                        inverse_scores=predict("tictactoe", "inverse", board, seat)[
                            legal
                        ].tolist(),
                    )
                )
                break
    return examples


def main():
    torch.set_num_threads(1)
    b = finite_game()
    originals = json.loads((OUT / "design.json").read_text())["confirmation_blocks"][
        "tictactoe"
    ]
    rows = []
    for block in originals:
        _, sources, opponents = actors(block + 21100, SMALL / f"block_{block:02}")
        original = sources["fixed"]
        evaluator = Evaluation(original, opponents)
        reference = json.loads(
            (OUT / "tictactoe" / f"block_{block:02}.json").read_text()
        )["rows"]
        for method, values in exact_targets(b, original).items():
            # Resolve numerical ties at the same precision as the VNM planner.
            policy = b.greedy(values.round(12))
            held = [(b.split(block, k) == 2) & ~b.ends for k in (0, 1)]
            match = (policy * original).sum(1)
            wins, draws, losses = (
                evaluator.outcomes(policy).mean(0)[:-1].T @ evaluator.weights
            )
            row = dict(
                block=block,
                method=method,
                agreement=np.mean([match[mask].mean() for mask in held]),
                win=wins,
                draw=draws,
                loss=losses,
                all_agreement=match[b.dec].mean(),
            )
            learned = [r for r in reference if r["method"] == method]
            for key in ("agreement", "win"):
                row[key + "_minus_fitted"] = row[key] - np.mean(
                    [r[key] for r in learned]
                )
            rows.append(row)
    absolute = {}
    paired = []
    for method in ("hard", "soft", "terminal"):
        selected = [r for r in rows if r["method"] == method]
        absolute[method] = {}
        for k in (
            "agreement",
            "all_agreement",
            "win",
            "draw",
            "loss",
            "win_minus_fitted",
            "agreement_minus_fitted",
        ):
            value = stats([r[k] for r in selected], "tictactoe")
            if k.endswith("_minus_fitted"):
                paired.append(dict(method=method, metric=k, **value))
            else:
                value.pop("p")
                absolute[method][k] = value
    adjust(paired)
    data = dict(
        absolute=absolute,
        paired=paired,
        source_rows=rows,
        examples=example_boards(b, originals[0]),
    )
    (OUT / "tictactoe_exact.json").write_text(
        json.dumps(data, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
