import itertools
import json
from fractions import Fraction as F
from pathlib import Path
import random
import unittest
from ranklab import audit
from certificate import verify

ROOT = Path(__file__).resolve().parent

def load(stem):
    return json.loads((ROOT / "cases" / (stem + ".json")).read_text())


class RankTests(unittest.TestCase):
    def test_two_pairwise_shortcuts(self):
        a, b = map(audit, (load("shortcut-worst"), load("shortcut-best")))
        self.assertEqual((a["worst_rank"], a["pairwise_worst_upper_bound"]), (2, 3))
        self.assertEqual((b["best_rank"], b["pairwise_best_lower_bound"]), (2, 1))

    def test_competition_rank_and_box(self):
        a = audit({"id":"tie","categories":["a","b"],"focal":"f","grid_denominator":2,
                   "scores":{"f":[0,0],"a":[0,0],"b":[0,0]},"score_radius":"1/100"})
        self.assertEqual((a["best_rank"],a["worst_rank"]), (1,1))
        self.assertEqual(a["score_box_worst_possible_rank"],3)
        self.assertEqual(a["winner_sets"],[{"models":["f","a","b"],"grid_count":3}])

    def test_independent_product_enumerator(self):
        rng = random.Random(1331)
        for i in range(60):
            n, k = rng.randrange(1,8), rng.choice([2,3])
            scores = {str(i): [rng.randrange(-3,4) for _ in range(k)] for i in range(5)}
            case = {"id":str(i),"categories":list(range(k)),"focal":"0","scores":scores,
                    "grid_denominator":n}
            expected = []
            for w in itertools.product(range(n+1), repeat=k):
                if sum(w) == n:
                    values = sorted((sum(x*y for x,y in zip(w,s)),name)
                                    for name,s in scores.items())
                    f = next(v for v,name in values if name=="0")
                    expected.append(1+sum(v>f for v,name in values))
            actual = audit(case)
            self.assertEqual((actual["grid_count"],actual["best_rank"],actual["worst_rank"]),
                             (len(expected),min(expected),max(expected)))
            self.assertEqual([row["grid_count"] for row in actual["ranks"]],
                             [expected.count(r) for r in sorted(set(expected))])

    def test_mmlu_balanced_and_witness(self):
        a,b = map(audit,(load("mmlu-pro"),load("mmlu-pro-balanced")))
        self.assertEqual((a["grid_count"],a["best_rank"],a["worst_rank"]),(45451,1,3))
        self.assertEqual(a["nearest_loss_of_first_on_printed_scores"]["weight_mass_moved"],"77/300")
        self.assertEqual(a["nearest_loss_of_first_robust_to_score_radius"]["weight_mass_moved"],"27/100")
        self.assertEqual((b["grid_count"],b["worst_rank"],b["score_box_worst_possible_rank"]),(5986,1,1))

    def test_continuous_certificate(self):
        x = verify()["competitors"][0]
        self.assertEqual(x["infimum_printed"],"23/90")
        self.assertEqual(x["infimum_rounding_robust"],"4/15")
        self.assertEqual(x["balanced_min_margin_allowing_box_uncertainty"],"41/50")

    def test_empty_grid_rejected(self):
        p = load("shortcut-worst")
        p.update(lower=[10,10])
        with self.assertRaisesRegex(ValueError,"no grid points"):
            audit(p)
