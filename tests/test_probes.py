import json
import unittest

import numpy as np

from crnmf import probes


def run(x, y, b=1., eta=0., **kwargs):
    r = probes.analyze(dict(pulses=x, residuals=y, **kwargs), dict(norm_bound=b, error_bound=eta))
    json.dumps(r, allow_nan=False)
    return r


class TestProbes(unittest.TestCase):
    def test_disagreement_with_identical_first_pulse(self):
        r = run([[1,0]], [[.1]])
        self.assertAlmostEqual(r['lower'], .1)
        self.assertAlmostEqual(r['upper'], 1.)
        self.assertEqual(r['decision'], 'indeterminate')
        self.assertAlmostEqual(abs(r['suggested_direction'][1]), 1.)
        for y, decision in ((.1, 'below_limit'), (.9, 'above_limit')):
            a = run(np.eye(2), [[.1],[y]])
            self.assertAlmostEqual(a['lower'], np.hypot(.1,y))
            self.assertAlmostEqual(a['upper'], np.hypot(.1,y))
            self.assertEqual(a['decision'], decision)

    def test_exact_oblique_scalar(self):
        r = run([[1,0]], [[.8]], target=[[4,3]])
        self.assertAlmostEqual(r['lower'], .64 - .36)
        self.assertAlmostEqual(r['upper'], .64 + .36)
        self.assertAlmostEqual(r['uncovered_norm'], .6)
        self.assertEqual(r['covered_dim'], 0)

    def test_covered_redundant(self):
        r = run([[1,0],[-1,0]], [[.1,.1],[-.1,-.1]], target=[[1,0],[2,0]])
        self.assertEqual(r['covered_dim'], 1)
        self.assertEqual(r['target_dim'], 1)
        self.assertAlmostEqual(r['lower'], np.sqrt(.02))
        self.assertEqual(r['decision'], 'below_limit')

    def test_current_null_and_future_visibility(self):
        r = run(np.eye(3), [[.2],[.8],[.1]], current=[[1,0,0]], target=[[1,1,0],[1,0,0]])
        self.assertAlmostEqual(r['lower'], .8)
        self.assertEqual(r['target_dim'], 1)
        self.assertEqual(r['decision'], 'above_limit')
        e = run(np.eye(3), [[.2],[.8],[.1]], current=np.eye(3))
        self.assertEqual(e['decision'], 'no_target')
        e = run(np.eye(3), [[.2],[.8],[.1]], current=[[1,0,0]], target=[[1,0,0]])
        self.assertEqual(e['decision'], 'no_target')

    def test_measurement_error(self):
        r = run([[.5]], [[.1]], eta=.04)
        self.assertAlmostEqual(r['lower'], .12)
        self.assertAlmostEqual(r['upper'], .28)
        self.assertEqual(r['decision'], 'indeterminate')
        r = run([[1]], [[.25]])
        self.assertEqual(r['decision'], 'indeterminate')

    def test_incompatible(self):
        for x, y in [([[1],[1]], [[.5],[-.5]]), ([[.1]], [[.3]]), ([[0]], [[.5]])]:
            self.assertEqual(run(x, y, eta=.01)['decision'], 'incompatible')
        r = run([[1]], [[1.02]], eta=.03)
        self.assertEqual(r['compatibility'], 'witness')
        self.assertEqual(r['decision'], 'above_limit')

    def test_no_information(self):
        r = run([[0,0]], [[0]])
        self.assertEqual((r['lower'], r['upper']), (0.,1.))
        self.assertEqual(r['decision'], 'indeterminate')

    def test_rotations_invariant(self):
        rng = np.random.default_rng(71)
        a = rng.normal(size=(3,5))
        a /= np.linalg.norm(a,2)
        p = rng.normal(size=(4,5))
        t = rng.normal(size=(3,5))
        q, _ = np.linalg.qr(rng.normal(size=(5,5)))
        r, _ = np.linalg.qr(rng.normal(size=(3,3)))
        x = run(p,p@a.T,target=t)
        y = run(p@q,p@a.T@r,target=t@q)
        for key in ('lower','upper','uncovered_norm'):
            self.assertAlmostEqual(x[key], y[key], places=7)

    def test_noise_and_arbitrary_targets(self):
        rng = np.random.default_rng(79)
        for _ in range(100):
            d, m, n = rng.integers(1,10,size=3)
            x = rng.normal(size=(n,d))
            a = rng.normal(size=(m,d))
            a *= .97 / np.linalg.norm(a,2)
            e = rng.normal(size=(n,m)) * .01
            t = np.linalg.qr(rng.normal(size=(d,rng.integers(1,d+1))))[0]
            r = run(x,x@a.T+e,eta=np.linalg.norm(e,2),target=t.T)
            gain = np.linalg.norm(a@t,2)
            self.assertNotEqual(r['compatibility'], 'incompatible')
            self.assertLessEqual(r['lower'], gain + 1.e-8)
            self.assertGreaterEqual(r['upper'], gain - 1.e-8)

    def test_validation(self):
        for args in [dict(b=-1), dict(eta=-1), dict(b=np.inf), dict(target=[[1]]), dict(current=[[1,np.nan]])]:
            with self.assertRaises(ValueError):
                run([[1,0]], [[.5]], **args)
        with self.assertRaises(ValueError):
            probes.analyze(dict(pulses=[[1]],residuals=[[.1]]))
        with self.assertRaises(ValueError):
            run([[1,0]],[[.5],[.1]])

    def test_compare_worst_case(self):
        first = dict(pulses=[[1,0]], residuals=[[.1]])
        a = dict(pulses=np.eye(2), residuals=[[.1],[.1]])
        b = dict(pulses=np.eye(2), residuals=[[.1],[.9]])
        opts = dict(norm_bound=1.)
        for i, j, status in [(first,first,'indeterminate'),(a,a,'within_margin'),
                              (a,b,'larger_residual'),(b,a,'smaller_residual')]:
            answer = probes.compare(i,j,opts,.05)
            self.assertEqual(answer['decision'],status)
            json.dumps(answer,allow_nan=False)
        with self.assertRaises(ValueError):
            probes.compare(a,dict(b,current=[[0,1]]),opts,.05)
