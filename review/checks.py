"""Run with python checks.py in the review directory."""
import json
import unittest
from copy import deepcopy

import numpy as np

from example import toy
from fidelity import fidelity_evaluator
from figures import records, subdivision
from verihyq_decision import make_trace, split_trace, split_verify
from verihyq_decision_checker import CheckError, check_split, check_trace


class Verification(unittest.TestCase):
    def setUp(self):
        self.args = toy()
        self.trace = make_trace(*self.args)

    def test_anchor_is_inconclusive(self):
        self.assertEqual(check_trace(self.trace)["verdict"], "Inconclusive")
        self.trace["steps"][2]["verdict"] = "Certified"
        with self.assertRaises(CheckError):
            check_trace(self.trace)

    def test_missing_rival(self):
        self.trace["steps"][1]["rivals"].clear()
        with self.assertRaises(CheckError):
            check_trace(self.trace)

    def test_subdivision(self):
        tree = json.loads(json.dumps(split_trace(*self.args, split_rule="widest")))
        result = check_split(tree)
        self.assertEqual(result["verdict"], "Certified")
        self.assertGreater(result["leaves"], 1)
        broken = deepcopy(tree)
        broken["nodes"][1]["lo"][0] += .01
        with self.assertRaisesRegex(CheckError, "tile"):
            check_split(broken)

    def test_root_counterexample(self):
        m, a, _, u, v, d = self.args
        result = split_verify(m, a, 1, u, v, d, max_boxes=1)
        self.assertEqual(result["outcome"], "angle_witness")
        self.assertIsNone(result["done_at"])
        self.assertNotIn("certified", result["status_at"].values())

    def test_budget(self):
        r = split_verify(*self.args, max_boxes=1)
        self.assertEqual(r["outcome"], "unresolved")
        self.assertIsNone(r["done_at"])

    def test_fidelity_grid(self):
        m, a, y, u, _, d = self.args
        bound = fidelity_evaluator(m, a, y, u, d)[0][1]
        axis = np.linspace(-d, d, 31)
        points = np.array([(i, j) for i in axis for j in axis if i*i + j*j <= d*d])
        z = m.logits(points)
        self.assertGreaterEqual((z[:, 0] - z[:, 1]).min(), bound)


class Results(unittest.TestCase):
    def test_noncertificate_at_first_box(self):
        from reproduce import accepted
        for status in ("unresolved", "angle_witness"):
            row = {"correct": "1", "outcome": status, "completed": "1"}
            self.assertFalse(accepted(row, 4096))

    def test_subdivision_counts(self):
        data = records("subdivision.csv")
        expected = {
            ("Learned", "MNIST"): ([110,185,187,187,187], [42,176,184,185,187], 187),
            ("Learned", "Fashion"): ([84,145,153,157,158], [37,129,145,149,153], 158),
            ("PCA", "MNIST"): ([290,291,303,313,318], [190,191,230,268,292], 325),
            ("PCA", "Fashion"): ([265,266,271,276,278], [174,175,198,237,256], 278),
        }
        for (encoder, task), result in expected.items():
            counts, upper = subdivision(data, encoder, task)
            self.assertEqual((counts["C"], counts["F"], upper), result)

    def test_scaling_data(self):
        data = records("scaling.csv")
        self.assertEqual(len(data), 40)
        keys = set()
        for row in data:
            key = row["task"], row["radius"], row["qubits"]
            self.assertNotIn(key, keys)
            keys.add(key)
            cases = 240 if key[-1] == "12" else 400
            self.assertEqual(int(row["cases"]), cases)
            for name in ("circuit", "fidelity"):
                self.assertTrue(0 <= int(row[name]) <= int(row["correct"]) <= cases)
        self.assertEqual(len(keys), 40)


if __name__ == "__main__":
    unittest.main(verbosity=2)
