#!/usr/bin/env python3
"""Exact finite-grid rank bounds under one common vector of category weights."""
import argparse
from fractions import Fraction
import json
from math import lcm
from pathlib import Path


def exact(value):
    if type(value) not in (str, int):
        raise ValueError("exact numbers must be strings or integers; do not use JSON floats")
    return Fraction(value)


def audit(case):
    names = list(case["scores"])
    categories = case["categories"]
    k = len(categories)
    if not 2 <= k <= 3 or len(set(categories)) != k or not 2 <= len(names) <= 100:
        raise ValueError("require 2–3 distinct categories and 2–100 models")
    n = case["grid_denominator"]
    if type(n) is not int or not 1 <= n <= 500:
        raise ValueError("grid_denominator must be an integer 1–500")
    f = names.index(case["focal"])
    parsed = []
    for name in names:
        scores = case["scores"][name]
        if len(scores) != k or any(type(x) not in (str, int) for x in scores):
            raise ValueError("supply a complete score row per model as exact strings or integers")
        parsed.append([exact(x) for x in scores])
    tolerance = exact(case.get("score_radius", "0"))
    if tolerance < 0:
        raise ValueError("score_radius must be nonnegative")
    # One exact scale for centers and radii. Score radius is symmetric, independent
    # across entries (explicitly an input assumption), not sampling uncertainty.
    scale = lcm(tolerance.denominator, *(x.denominator for row in parsed for x in row))
    matrix = [[int(x * scale) for x in row] for row in parsed]
    radius = int(tolerance * scale)
    baseline = list(map(exact, case.get("baseline", [f"1/{k}"] * k)))
    if len(baseline) != k or sum(baseline) != 1 or min(baseline) < 0:
        raise ValueError("baseline must be a nonnegative vector summing to one")
    distance_scale = lcm(n, *(b.denominator for b in baseline))
    base = [int(b * distance_scale) for b in baseline]
    lower = case.get("lower", [0] * k)
    upper = case.get("upper", [n] * k)
    if len(lower) != k or len(upper) != k or any(
        type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= n
        for lo, hi in zip(lower, upper)
    ):
        raise ValueError("lower/upper must be integer bounds on units of 1/n")

    def grid():
        for a in range(lower[0], upper[0] + 1):
            if k == 2:
                yield (a, n-a)
            else:
                for b in range(max(lower[1], n-a-upper[2]), min(upper[1], n-a-lower[2]) + 1):
                    yield (a, b, n-a-b)

    def ranks(scores):
        return [1 + sum(y > x for y in scores) for x in scores]

    def weights(w):
        return [str(Fraction(x, n)) for x in w]

    prefactor = distance_scale // n
    def distance(w):
        return sum(abs(x*prefactor - y) for x, y in zip(w, base))

    baseline_scores = [sum(v * b for v, b in zip(row, baseline)) for row in matrix]
    baseline_ranks = ranks(baseline_scores)
    counts, winner_cells = {}, {}
    nearest = {}
    ever_above, always_above = set(), set(names) - {names[f]}
    num, possible_minimum, possible_maximum = 0, len(names), 1
    nearest_win_change, nearest_robust_loss = None, None
    for w in grid():
        if any(not a <= x <= b for x, a, b in zip(w, lower, upper)):
            continue
        num += 1
        s = [sum(v * x for v, x in zip(row, w)) for row in matrix]
        rank = 1 + sum(y > s[f] for y in s)
        counts[rank] = counts.get(rank, 0) + 1
        winners = tuple(label for label, score in zip(names, s) if score == max(s))
        winner_cells[winners] = winner_cells.get(winners, 0) + 1
        above = {label for label, score in zip(names, s) if score > s[f]}
        ever_above |= above
        always_above &= above
        # At each feasible weight, simultaneously maximize/minimize the focal
        # rank using a common extreme for focal and the opposite for all rivals.
        for_best = 1 + sum(y - s[f] > 2 * radius * n for i, y in enumerate(s) if i != f)
        for_worst = 1 + sum(y - s[f] > -2 * radius * n for i, y in enumerate(s) if i != f)
        possible_minimum = min(possible_minimum, for_best)
        possible_maximum = max(possible_maximum, for_worst)
        candidate = (distance(w), w)
        if rank not in nearest or candidate < nearest[rank]:
            nearest[rank] = candidate
        if baseline_ranks[f] == 1 and rank > 1:
            if nearest_win_change is None or candidate < nearest_win_change:
                nearest_win_change = candidate
            if for_best > 1 and (nearest_robust_loss is None or candidate < nearest_robust_loss):
                nearest_robust_loss = candidate
    if not num:
        raise ValueError("weight bounds admit no grid points")

    def record(pair):
        if pair is None:
            return None
        d, w = pair
        return {"weights": weights(w), "weight_mass_moved": str(Fraction(d, 2 * distance_scale))}

    return {
        "id": case["id"], "focal": names[f], "categories": categories,
        "grid_count": num, "grid_denominator": n,
        "baseline_weights": [str(x) for x in baseline], "baseline_focal_rank": baseline_ranks[f],
        "best_rank": min(counts), "worst_rank": max(counts),
        "ranks": [{"rank": k, "grid_count": counts[k], **record(nearest[k])}
                  for k in sorted(counts)],
        "winner_sets": [{"models": list(w), "grid_count": c} for w, c in winner_cells.items()],
        "pairwise_best_lower_bound": 1 + len(always_above),
        "pairwise_worst_upper_bound": 1 + len(ever_above),
        "nearest_loss_of_first_on_printed_scores": record(nearest_win_change),
        "nearest_loss_of_first_robust_to_score_radius": record(nearest_robust_loss),
        "score_box_radius": str(tolerance), "score_box_best_possible_rank": possible_minimum,
        "score_box_worst_possible_rank": possible_maximum,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", nargs="+", type=Path)
    args = cli.parse_args()
    try:
        print(json.dumps([audit(json.loads(p.read_text())) for p in args.cases], indent=2))
    except (OSError, ValueError, TypeError, KeyError, ZeroDivisionError) as e:
        cli.exit(2, f"Input error: {e}\n")


if __name__ == "__main__":
    main()
