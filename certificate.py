"""Exact continuous first-place certificates for the two published fixtures."""
import json
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify():
    full = json.loads((ROOT / "cases/mmlu-pro.json").read_text())
    balanced = json.loads((ROOT / "cases/mmlu-pro-balanced.json").read_text())
    assert full["scores"] == balanced["scores"]
    n = balanced["grid_denominator"]
    lower, upper = [[F(x, n) for x in balanced[k]] for k in ("lower", "upper")]
    scores = {name: list(map(F, row)) for name, row in full["scores"].items()}
    focal = full["focal"]
    baseline = [F(1, 3)] * 3
    radius = F(full["score_radius"])

    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))

    def minimum_margin_in_box(d):
        w = lower[:]
        left = 1 - sum(w)
        for j in sorted(range(3), key=d.__getitem__):
            amount = min(left, upper[j] - w[j])
            w[j] += amount
            left -= amount
        assert left == 0
        return dot(d, w), w

    result = []
    for name, s in scores.items():
        if name == focal:
            continue
        d = [a-b for a, b in zip(scores[focal], s)]
        mid = dot(d, baseline)
        swing = max(d) - min(d)
        margin, w = minimum_margin_in_box(d)
        row = {
            "competitor": name,
            "balanced_min_margin_in_percentage_points": str(margin),
            "balanced_min_margin_allowing_box_uncertainty": str(margin - 2*radius),
            "balanced_witness": list(map(str, w)),
            "loss_distance_lower_bound": str(mid / swing) if swing else None,
            "robust_loss_distance_lower_bound": str((mid + 2*radius) / swing) if swing else None,
        }
        if name == "Claude 3 Opus":
            a, b = d.index(max(d)), d.index(min(d))
            for cushion, suffix in ((F(0), "printed"), (2*radius, "rounding_robust")):
                t = (mid+cushion)/swing
                witness = baseline[:]
                witness[a] -= t
                witness[b] += t
                assert min(witness) > 0 and max(witness) < 1
                assert dot(d,witness) == -cushion
                row[f"infimum_{suffix}"] = str(t)
                row[f"boundary_weights_{suffix}"] = list(map(str,witness))
        result.append(row)
    opus = next(r for r in result if r["competitor"] == "Claude 3 Opus")
    for variant, field in (("printed", "loss_distance_lower_bound"),
                           ("rounding_robust", "robust_loss_distance_lower_bound")):
        assert min(F(r[field]) for r in result if r[field] is not None) == F(opus[f"infimum_{variant}"])
    assert min(F(r["balanced_min_margin_allowing_box_uncertainty"]) for r in result) > 0
    return {"scope": "continuous first place only, MMLU-Pro three-subject five-model slice",
            "competitors": result,
            "first_loss_distance_is_strictly_greater_than_infimum": True}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
