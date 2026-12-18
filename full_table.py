"""Exact, bounded MMMU full-discipline replay with all eligible printed rows."""
import csv
from fractions import Fraction as F
from itertools import product, pairwise
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
N = (1163, 1428, 2426, 1752, 947, 2784)
BASE = tuple(F(n, sum(N)) for n in N)
LOW = tuple(b / 2 for b in BASE)
HIGH = tuple(b * F(3, 2) for b in BASE)


def dot(a, b):
    return sum(x*y for x,y in zip(a,b))


def vertices(lower, upper):
    """All vertices of a box intersected by the sum=1 hyperplane."""
    d = len(lower)
    seen = set()
    for pivot in range(d):
        other = [i for i in range(d) if i != pivot]
        for end in product((0,1), repeat=len(other)):
            w = [F(0)] * d
            for i,e in zip(other,end):
                w[i] = upper[i] if e else lower[i]
            w[pivot] = 1 - sum(w)
            w = tuple(w)
            if lower[pivot] <= w[pivot] <= upper[pivot] and w not in seen:
                seen.add(w)
                yield w


def transport(d, base, lower, upper):
    """Return optimum paths (mass, margin, weights) for budgets up to saturation."""
    give = sorted(range(len(d)), key=d.__getitem__, reverse=True)
    take = sorted(range(len(d)), key=d.__getitem__)
    left_give = [b-l for b,l in zip(base,lower)]
    left_take = [u-b for b,u in zip(base,upper)]
    w, t, a, b = list(base), F(0), 0, 0
    path = [(t,dot(d,w),tuple(w))]
    while a < len(give) and b < len(take):
        i,j = give[a],take[b]
        if d[i] <= d[j]:
            break
        m = min(left_give[i],left_take[j])
        if m:
            w[i] -= m
            w[j] += m
            left_give[i] -= m
            left_take[j] -= m
            t += m
            path.append((t,dot(d,w),tuple(w)))
        a += left_give[i] == 0
        b += left_take[j] == 0
    return path


def crossing(path):
    # A tie-only endpoint is not evidence of a strict reversal.
    if path[0][1] < 0:
        return (F(0),path[0][2])
    if path[-1][1] >= 0:
        return None
    for (ta,da,wa),(tb,db,wb) in pairwise(path):
        if db < 0:
            u = da / (da-db)
            return (ta+(tb-ta)*u, tuple(x+(y-x)*u for x,y in zip(wa,wb)))
    raise AssertionError("reachable strict crossover failed to bracket")


def weight_at(path, t):
    if t == path[0][0]:
        return path[0][2]
    for (ta,_,wa),(tb,_,wb) in pairwise(path):
        if ta <= t <= tb:
            u = (t-ta)/(tb-ta)
            return tuple(a+(b-a)*u for a,b in zip(wa,wb))
    raise ValueError("distance after greedy saturation")


def integer_matches(display,n):
    # All source cells use one printed decimal (nearest rounding, both ties).
    q = F(display)
    return [k for k in range(n+1) if abs(F(100*k,n)-q) <= F(1,20)]


def feasible(rows):
    compatible = {}
    for row in rows:
        overall = set(integer_matches(row[1],sum(N)))
        per_cat = [integer_matches(c,n) for c,n in zip(row[2:],N)]
        compatible[row[0]] = [tuple(F(100*k,n) for k,n in zip(ks,N))
                              for ks in product(*per_cat) if sum(ks) in overall]
    return compatible


def replay():
    with (ROOT/"cases/mmmu-full-table.tsv").open() as fh:
        rows = list(csv.reader(fh,delimiter="\t"))[1:]
    rows.sort(key=lambda r:F(r[1]),reverse=True)
    admissible = feasible(rows)
    assert all(admissible.values()), {k:len(v) for k,v in admissible.items()}
    points = list(vertices(LOW,HIGH))
    vals = {r[0]:[F(x) for x in r[2:]] for r in rows}

    def model_range(name,w):
        arr = [dot(s,w) for s in admissible[name]]
        return min(arr),max(arr)

    def comparisons(higher, lower):
        d = [a-b for a,b in zip(vals[higher],vals[lower])]
        path = transport(d,BASE,LOW,HIGH)
        bound_w = path[-1][2]
        best_margin = path[-1][1]
        assert best_margin == min(dot(d,w) for w in points), (higher,lower)
        ticket = crossing(path)
        # Baseline inferred from the overall display AND all six cells jointly.
        now1,now2 = model_range(higher,BASE),model_range(lower,BASE)
        assert now1[0] > now2[1]
        then1,then2 = model_range(higher,bound_w),model_range(lower,bound_w)
        flags = {"rounding_certified_strict_flip_at_point_min": then1[1] < then2[0]}
        lo = [min(s[j] for s in admissible[higher]) - max(s[j] for s in admissible[lower])
              for j in range(len(N))]
        hi = [max(s[j] for s in admissible[higher]) - min(s[j] for s in admissible[lower])
              for j in range(len(N))]
        p_lo, p_hi = [transport(z,BASE,LOW,HIGH) for z in (lo,hi)]
        assert all(p[-1][1] == min(dot(z,w) for w in points)
                   for p,z in zip((p_lo,p_hi),(lo,hi)))
        flags["rounding_certified_no_strict_flip"] = p_lo[-1][1] >= 0
        # At any common w, every possible actual margin >= lo·w. If a reversal
        # is possible at all, it cannot appear closer than the lo boundary.
        lower_ticket, upper_ticket = crossing(p_lo), crossing(p_hi)
        flags["possible_flip_distance_lower_bound"] = lower_ticket[0] if lower_ticket else None
        if upper_ticket:
            t = upper_ticket[0] + min(F(1,1_000_000),(p_hi[-1][0]-upper_ticket[0])/2)
            w = weight_at(p_hi,t)
            x,y = model_range(higher,w), model_range(lower,w)
            assert x[1] < y[0] and dot(hi,w)<0 and sum(w)==1
            assert sum(abs(v-b) for v,b in zip(w,BASE))/2 == t
            flags["guaranteed_flip_witness"] = {"distance":t,"weights":w,
                "higher_score_range":x,"lower_score_range":y}
        return {"higher":higher,"lower":lower,"baseline_point_margin":dot(d,BASE),
                "min_point_margin":best_margin,"min_point_margin_weights":bound_w,
                "strict_flip_infimum":ticket[0] if ticket else None,
                "tie_boundary_weights":ticket[1] if ticket else None,
                "higher_score_range_at_min":then1,"lower_score_range_at_min":then2,**flags}

    # Some adjacent comparisons reverse; this does not assert joint feasibility.
    adjacent = [comparisons(a[0],b[0]) for a,b in pairwise(rows)]
    winner = [comparisons(rows[0][0],b[0]) for b in rows[1:]]
    return {"analysis":"six-discipline MMMU and all eligible Table 2 rows",
            "question_counts":N,"baseline_weights":BASE,"lower":LOW,"upper":HIGH,
            "policy_vertices":len(points),"compatible_count_vectors":{k:len(s) for k,s in admissible.items()},
            "winner_against_all":winner,"adjacent_pairs":adjacent}


def encode(o):
    if isinstance(o,F):
        return str(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    x = replay()
    if "--json" in sys.argv:
        print(json.dumps(x,default=encode,indent=2))
    else:
        print(f"{len(x['compatible_count_vectors'])} complete rows; {x['policy_vertices']} exact policy-box vertices.")
        winner = min(x["winner_against_all"],key=lambda p:p["min_point_margin"])
        print(f"{winner['higher']} minimum margin across all rivals: {float(winner['min_point_margin']):.6f} pp.")
        for a in x["adjacent_pairs"]:
            t = a["strict_flip_infimum"]
            print(f"{a['higher']} > {a['lower']}: min margin {float(a['min_point_margin']):+.5f} pp; "
                  + ("no strict point flip" if t is None else f"strict flip infimum {100*float(t):.5f} pp weight moved")
                  + ("; robust flip verified" if a["rounding_certified_strict_flip_at_point_min"] else
                     ("; robust no-flip verified" if a.get("rounding_certified_no_strict_flip") else "; rounding unresolved at this check")))
