from fractions import Fraction as F
import json
from pathlib import Path
import unittest
from ranklab import audit
from count_certificate import calculate

CASE = json.loads((Path(__file__).resolve().parent/"cases/mmmu-balanced.json").read_text())

class HoldoutTests(unittest.TestCase):
    def test_weights_switch_winner_under_integer_rounding(self):
        a=calculate(CASE,["1/2","1/5","3/10"])
        b=calculate(CASE,["13/50","6/25","1/2"])
        self.assertEqual(a["leader_printed"],"OpenFlamingo2-9B")
        self.assertEqual(b["leader_printed"],"MiniGPT4-Vicuna-13B")
        self.assertTrue(a["leader_guaranteed_with_lattice"])
        self.assertTrue(b["leader_guaranteed_with_lattice"])
        self.assertFalse(a["leader_guaranteed_with_box_alone"])
        self.assertEqual(a["all_models"]["OpenFlamingo2-9B"]["counts"][0],[369])
        self.assertGreater(F(a["all_models"]["OpenFlamingo2-9B"]["low"]),
                           F(a["all_models"]["MiniGPT4-Vicuna-13B"]["high"]))

    def test_balanced_grid(self):
        a=audit(CASE)
        counts={tuple(x["models"]):x["grid_count"] for x in a["winner_sets"]}
        self.assertEqual(a["grid_count"],5986)
        self.assertEqual(counts[("OpenFlamingo2-9B",)],69)
        self.assertEqual(counts[("MiniGPT4-Vicuna-13B",)],5916)
        self.assertEqual(sum(len(x)*n for x,n in counts.items())-5986,1)

    def test_exact_radius_and_baseline_only(self):
        case={"id":"edge","categories":["a","b"],"focal":"f","grid_denominator":2,
              "scores":{"f":["0.2","0.2"],"r":["0.1","0.1"]},"score_radius":"0.05"}
        self.assertEqual(audit(case)["score_box_worst_possible_rank"],1)
        for new in (dict(case,score_radius=.05),dict(case,baseline=[.5,.5]),dict(case,score_radius=False)):
            with self.assertRaisesRegex(ValueError,"exact numbers"):
                audit(new)
