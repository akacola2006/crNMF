"""Regression and design checks for the donor-level API."""
import unittest
import json
import numpy as np
from scipy.stats import t
from crnmf.group21 import estimate


class TestGroup21(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1241)
        self.y = np.tile([0, 0, 1, 1], 12)
        self.block = np.repeat(np.arange(12), 4)
        self.X = rng.normal(size=(48, 2)) + self.y[:, None]*.5
        self.s = self.X[:, 1] + self.y + rng.normal(size=48)

    def test_hc3_joint(self):
        r = estimate(self.s, self.y, self.X)
        self.assertEqual(r['status'], 'estimable')
        A = np.c_[np.ones(len(self.y)), self.y, self.X]
        P = np.linalg.pinv(A)
        beta = P @ self.s
        h = np.diag(A @ P)
        se = np.linalg.norm(P[1]*(self.s-A@beta)/(1-h))
        self.assertAlmostEqual(r['estimate'], beta[1])
        self.assertAlmostEqual(r['se'], se)
        self.assertAlmostEqual(r['p'], 2*t.sf(abs(beta[1]/se), 44))
        json.dumps(r, allow_nan=False)

    def test_rank_redundancy(self):
        r = estimate(self.s, self.y, self.X)
        c = np.c_[self.X, self.X[:, 1]*1.e-8, np.full(48, .2), self.X[:, 1]*-9]
        v = estimate(self.s, self.y, c)
        for key in ['estimate', 'overlap', 'p', 'se']:
            self.assertAlmostEqual(v[key], r[key])

    def test_missing_rows_and_one_d(self):
        a = self.s.copy()
        a[3] = np.nan
        r = estimate(a, self.y, self.X[:, 1])
        i = np.isfinite(a)
        t0 = estimate(a[i], self.y[i], self.X[i, 1])
        self.assertAlmostEqual(r['estimate'], t0['estimate'])
        self.assertEqual(r['excluded'], 1)

    def test_empty_and_deterministic(self):
        for s in [np.ones(48), self.y, np.full(48, np.nan)]:
            r = estimate(s, self.y)
            self.assertEqual(r['status'], 'hold')
            self.assertIsNone(r['p'])
            json.dumps(r, allow_nan=False)
        self.assertEqual(estimate(self.s, np.zeros(48))['status'], 'hold')

    def test_non_identification(self):
        r = estimate(self.s, self.y, self.y)
        self.assertIn('contrast_not_identified', r['reasons'])
        self.assertIsNone(r['estimate'])
        r = estimate(self.s, self.y, self.y+self.X[:, 0]*.001)
        self.assertIn('insufficient_linear_overlap', r['reasons'])

    def test_disconnected(self):
        r = estimate(self.s, self.y, self.X, self.y.astype(str))
        self.assertEqual(r['mixed_wells'], 0)
        self.assertEqual(r['mixed_components'], 0)
        self.assertIsNone(r['p'])
        self.assertIn('contrast_not_identified', r['reasons'])
        self.assertIsNotNone(r['reference']['p'])

    def test_mixed_jackknife(self):
        n = len(self.y)
        r = estimate(self.s, self.y, blocks=self.block)
        self.assertEqual(r['status'], 'estimable')
        self.assertEqual(r['mixed_support'], [24, 24])
        self.assertEqual(r['mixed_components'], 12)
        diffs = self.s[self.y == 1].reshape(-1, 2).mean(1)-self.s[self.y == 0].reshape(-1, 2).mean(1)
        self.assertAlmostEqual(r['estimate'], diffs.mean())
        self.assertAlmostEqual(r['se'], diffs.std(ddof=1)/np.sqrt(12))
        self.assertEqual(r['df'], 11)
        self.assertEqual(r['n'], n)
        json.dumps(r, allow_nan=False)

    def test_well_fractions_merging_and_permutations(self):
        w = np.eye(12)[self.block]
        # Every donor appears twice in a pair of wells, inducing 6 components.
        w += .5 * w[:, np.arange(12) ^ 1]
        a = estimate(self.s, self.y, self.X, w)
        self.assertEqual(a['components'], 6)
        self.assertEqual(a['mixed_wells'], 12)
        self.assertEqual(a['mixed_support'], [24, 24])
        self.assertEqual(a['status'], 'estimable')
        b = estimate(self.s[::-1], self.y[::-1], self.X[::-1], w[::-1, ::-1]*np.arange(1, 49)[:, None])
        self.assertAlmostEqual(a['estimate'], b['estimate'])
        self.assertAlmostEqual(a['se'], b['se'])

    def test_overlap_bridge(self):
        w = np.eye(12)[self.block]
        w[0] += 1.
        a = self.s.copy()
        a[0] = np.nan
        r = estimate(a, self.y, blocks=w)
        self.assertEqual(r['mixed_wells'], 12)
        self.assertEqual(r['mixed_components'], 1)
        self.assertIn('insufficient_mixed_components', r['reasons'])
        self.assertIsNone(r['ci'])

    def test_one_mixed(self):
        y = (self.block >= 6).astype(int)
        y[0] = 1
        r = estimate(self.s, y, self.X, self.block)
        self.assertEqual(r['mixed_wells'], 1)
        self.assertEqual(r['mixed_support'], [3, 1])
        self.assertIn('insufficient_mixed_components', r['reasons'])
        self.assertIsNone(r['p'])

    def test_invalid(self):
        for kw in [dict(blocks=['a']*47), dict(blocks=[None]*48),
                   dict(blocks=np.zeros((48, 2))), dict(blocks=-np.ones((48, 2))),
                   dict(covariates=self.X[:-1]), dict(min_overlap=1.1), dict(min_mixed=1)]:
            with self.assertRaises(ValueError):
                estimate(self.s, self.y, **kw)
        with self.assertRaises(ValueError):
            estimate(self.s, self.y+1)
