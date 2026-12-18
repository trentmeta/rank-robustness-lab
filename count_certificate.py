"""Exact rounding-sensitive rank witnesses using integer question counts.

Condition: each cell is a nearest-rounded micro-average over the stated number
of binary-scored test items. No membership or raw prediction claims are made.
"""
from fractions import Fraction as F
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def calculate(case, weights):
    weights = [F(w) for w in weights]
    assert sum(weights) == 1 and min(weights) >= 0
    result = {}
    for name, row in case["scores"].items():
        mid = list(map(F, row))
        radius = [F(1, 2*10**len(s.split(".")[1])) if "." in s else F(1,2) for s in row]
        counts = []
        low, high = [], []
        for v, r, n in zip(mid, radius, case["question_counts"]):
            possible = [x for x in range(n+1) if abs(F(100*x,n)-v) <= r]
            if not possible:
                raise ValueError(f"no integer count matches {name}: {v}/{n}")
            low.append(F(100*min(possible), n))
            high.append(F(100*max(possible), n))
            counts.append(possible)
        dot = lambda x: sum(a*b for a,b in zip(x,weights))
        result[name] = {"point":dot(mid), "low":dot(low), "high":dot(high), "counts":counts,
                        "box_low": dot([v-r for v,r in zip(mid,radius)]),
                        "box_high": dot([v+r for v,r in zip(mid,radius)])}
    leader = max(result, key=lambda x: result[x]["point"])
    rivals = [r for name,r in result.items() if name != leader]
    return {"weights":list(map(str,weights)), "leader_printed":leader,
            "leader_guaranteed_with_lattice":result[leader]["low"]>max(x["high"] for x in rivals),
            "leader_guaranteed_with_box_alone":result[leader]["box_low"]>max(x["box_high"] for x in rivals),
            "all_models":{n:{k: str(v) if isinstance(v,F) else v for k,v in x.items()}
                          for n,x in result.items()}}


if __name__ == "__main__":
    case = json.loads((ROOT/"cases/mmmu-balanced.json").read_text())
    print(json.dumps([calculate(case, w) for w in (("1/2","1/5","3/10"),("13/50","6/25","1/2"))],indent=2))
