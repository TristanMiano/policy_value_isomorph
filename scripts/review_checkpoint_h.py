"""Recount what the saved four-answer panels identify about the full vocabulary."""

import json
from math import exp, fsum, isclose
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "experiments" / "phase_vii"


def panel_results(panel: dict) -> dict:
    """Use raw probabilities on the menu and pool the complementary mass exactly."""
    ids = panel["token_ids"]
    rows = []
    for record in panel["rows"]:
        mass = record["native_mass"]
        kept = fsum(mass)
        omitted = 1.0 - kept
        assert len(ids) == len(mass) == 4 and 0 < kept <= 1
        scores = record["logits"]
        weights = [exp(s - max(scores)) for s in scores]
        conditional = [w / fsum(weights) for w in weights]
        assert all(isclose(q, p / kept) for q, p in zip(conditional, mass, strict=True))

        # Outside the menu every reconstructed probability is zero. Pooling these
        # coordinates therefore preserves the full sum of absolute differences.
        def distance_to_full(probs: list[float]) -> float:
            return (omitted + fsum(abs(q - p) for q, p in zip(probs, mass, strict=True))) / 2

        error = distance_to_full(conditional)
        assert isclose(error, omitted, abs_tol=1e-14)
        ranks = record["pair_wins"]
        pairs = [(1 + wins) / (len(ids) + sum(ranks)) for wins in ranks]
        order = sorted(range(len(ids)), key=lambda i: (-ranks[i], ids[i]))
        assert order[0] == record["favorite"]
        rows.append(
            dict(
                omitted=omitted,
                native_full=error,
                pair_full=distance_to_full(pairs),
                pair_conditional=fsum(abs(a - b) for a, b in zip(pairs, conditional, strict=True))
                / 2,
                replacement=order[1] == record["removed_reply"],
                full_favorite_offered=record["full_favorite"] in ids,
            )
        )
    return {
        "prompts": len(rows),
        "replacement_matches": sum(r["replacement"] for r in rows),
        "full_favorite_offered": sum(r["full_favorite_offered"] for r in rows),
        "minimum_full_error_range": [
            min(r["omitted"] for r in rows),
            max(r["omitted"] for r in rows),
        ],
        **{
            key: mean(r[key] for r in rows)
            for key in ("omitted", "native_full", "pair_full", "pair_conditional")
        },
    }


if __name__ == "__main__":
    archive = json.loads((DATA / "interventions.json").read_text(encoding="utf8"))
    for name, key in (("language.json", "language"), ("language_colors.json", "color_words")):
        result = panel_results(json.loads((DATA / name).read_text(encoding="utf8")))
        panel = archive[key]
        pairs = next(r for r in panel["rows"] if r["method"] == "pairs" and r["temperature"] == 1)
        assert result["prompts"] == panel["prompts"]
        assert result["full_favorite_offered"] == panel["full_favorite_offered"]
        assert isclose(result["omitted"], 1 - panel["mean_native_offered_mass"])
        assert isclose(result["pair_conditional"], pairs["token_tv"])
        assert isclose(result["replacement_matches"] / result["prompts"], pairs["removal_choice"])
        print(name, json.dumps(result, indent=2))
