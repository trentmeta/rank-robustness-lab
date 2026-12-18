from fractions import Fraction as F
import csv
import unittest
from pathlib import Path
from full_table import replay, transport, crossing, vertices, dot, feasible, BASE, N, LOW, HIGH

class FullTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = replay()

    def test_policy_and_inputs(self):
        self.assertEqual(sum(N),10500)
        self.assertEqual(self.x["policy_vertices"],60)
        self.assertEqual(len(self.x["compatible_count_vectors"]),11)
        self.assertTrue(all(self.x["compatible_count_vectors"].values()))

    def test_certified_leader_and_adjacent_reversals(self):
        self.assertTrue(all(a["rounding_certified_no_strict_flip"] for a in self.x["winner_against_all"]))
        self.assertEqual(sum(a["rounding_certified_strict_flip_at_point_min"]
                             for a in self.x["adjacent_pairs"]),6)
        self.assertEqual(sum(a["rounding_certified_no_strict_flip"]
                             for a in self.x["adjacent_pairs"]),4)

    def test_exact_three_point_transfer(self):
        p=Path(__file__).resolve().parent/"cases/mmmu-full-table.tsv"
        with p.open() as f:
            candidates=feasible(list(csv.reader(f,delimiter="\t"))[1:])
        w=list(BASE)
        w[0]-=F(3,100)
        w[4]+=F(3,100)
        self.assertTrue(all(lo<=x<=hi for lo,x,hi in zip(LOW,w,HIGH)))
        self.assertEqual(sum(abs(x-y) for x,y in zip(w,BASE))/2,F(3,100))
        maxima=max(dot(s,w) for s in candidates["LLaMA-Adapter2-7B"])
        minima=min(dot(s,w) for s in candidates["MiniGPT4-Vicuna-13B"])
        self.assertGreater(minima,maxima)
        print(f"Fixed 3-point witness: MiniGPT4 minimum {float(minima):.6f}%; LLaMA-Adapter maximum {float(maxima):.6f}%")

    def test_tie_boundary_not_a_strict_reversal(self):
        b=(F(1,2),F(1,2)); lo=(F(1,4),F(1,4)); hi=(F(3,4),F(3,4))
        d=(F(3),F(-1))
        curve=transport(d,b,lo,hi)
        self.assertEqual(curve[-1][1],0)
        self.assertIsNone(crossing(curve))
        self.assertEqual(min(dot(d,w) for w in vertices(lo,hi)),curve[-1][1])
