import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

from crnmf import capacity as cp


class TestCapacity(unittest.TestCase):
    def setUp(self):
        p = Path(__file__).resolve().parents[1] / "examples" / "capacity.json"
        self.spec = json.loads(p.read_text(encoding="utf8"))
        self.W = self.spec["W"]
        self.P = self.spec["targets"][0]["P"]

    def test_example(self):
        out = cp.analyze(self.spec)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["calibrated_rank"], 3)
        a, b = out["targets"]
        self.assertEqual(a["status"], "interval")
        self.assertAlmostEqual(a["lower"], 1.5)
        self.assertAlmostEqual(a["upper"], np.sqrt(3))
        self.assertEqual(a["next_measurement"], "joint")
        self.assertAlmostEqual(a["candidates"][0]["worst_width"], np.sqrt(3)-1.5)
        self.assertAlmostEqual(a["candidates"][1]["worst_width"], .02)
        self.assertAlmostEqual(b["lower"], 0.)
        self.assertAlmostEqual(b["upper"], 1.)
        self.assertAlmostEqual(b["candidates"][1]["worst_width"], .02/(np.sqrt(3)-1.5))

    def test_raw_observation_is_not_a_calibration(self):
        self.spec.pop("calibrated")
        out = cp.analyze(self.spec)
        json.dumps(out, allow_nan=False)
        a = out["targets"][0]
        self.assertAlmostEqual(a["lower"], .8)
        self.assertEqual(a["status"], "unbounded")
        self.assertIsNone(a["upper"])
        self.assertEqual(a["next_measurement"], "joint")

    def test_intersect_observations_and_margins(self):
        spec = {"W": [[2], [3]], "targets": [{"P": [1, 0]}],
                "observed": [[.9, -.9], [-.4, .4]], "upper": [.52],
                "calibrated": [{"P": [1, 0], "value": 1., "epsilon": .2}]}
        target = cp.analyze(spec)["targets"][0]
        self.assertAlmostEqual(target["lower"], .9)
        self.assertAlmostEqual(target["upper"], 1.04)
        spec["upper"] = [.4]
        with self.assertRaises(ValueError):
            cp.analyze(spec)

    def test_scalar_no_observations(self):
        s = {"W": [[1], [2]], "targets": [{"P": [1, 0]}],
             "candidates": [{"P": [1, 0]}]}
        self.assertEqual(cp.analyze(s)["targets"][0]["next_measurement"], "0")
        s["calibrated"] = [{"P": [2, 0], "value": 4.0}]
        item = cp.analyze(s)["targets"][0]
        self.assertAlmostEqual(item["lower"], 2.)
        self.assertEqual(item["status"], "point")
        self.assertIsNone(item["next_measurement"])

    def test_known_rho_and_omissions(self):
        self.spec["rho"] = [.8, .1, .1, .1]
        self.spec["demands"] = [{"Y": [1, -1, 0]}, {"Y": [1, -1, 0], "omit": [0]}]
        out = cp.analyze(self.spec)
        self.assertAlmostEqual(out["demands"][0]["max_multiplier"], 1)
        self.assertAlmostEqual(out["demands"][1]["max_multiplier"], .2)
        self.assertAlmostEqual(out["targets"][0]["upper"], np.sqrt(3)*.8+.3)
        self.assertIsNone(out["targets"][0]["next_measurement"])

    def test_invalid(self):
        for override in ({"calibration": []}, {"observed": [[0, 1, 0]]},
                         {"rho": [0, 0, 0, 0]}, {"W": [[-1], [1]]},
                         {"targets": [{"P": [0, 1, 0], "omit": [-1]}]},
                         {"targets": [{"P": [np.nan, 0, 0]}]},
                         {"calibrated": [{"P": [0, 0, 1], "value": 1, "epsilon": -.1}]}):
            with self.subTest(fields=override), self.assertRaises(ValueError):
                cp.analyze(dict(self.spec, **override))

    @unittest.skipUnless(importlib.util.find_spec("cvxpy") and importlib.util.find_spec("clarabel"),
                         "optional conic solvers")
    def test_multichannel(self):
        P = np.array(self.P)
        Y = (P - P.mean(0)) * np.sqrt(3.)
        for t in (.2, .8):
            rho = [t] + [(1-t)/2]*3
            scale = cp.attainable(self.W, Y, rho)
            self.assertAlmostEqual(scale, t + (1-t)*np.sqrt(3.)/2, places=6)
        self.spec["observed"] = [(Y*.94).tolist()]
        a = cp.analyze(self.spec)["targets"][0]
        self.assertAlmostEqual(a["lower"], np.sqrt(3.)*.94, places=6)
        self.assertAlmostEqual(a["upper"], np.sqrt(3.), places=6)
        self.assertAlmostEqual(a["candidates"][1]["worst_width"], .02, places=6)
        coeff = cp.measurements(self.W, [[0, 0], [1, 0], [0, 1]])
        np.testing.assert_allclose(coeff[1:], [1, 1, np.sqrt(2)], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
