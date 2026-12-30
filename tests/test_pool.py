"""Independent finite-hull, analytic range, and replacement-radius checks."""
import json
import unittest

import numpy as np

from crnmf import pooling as pool


class TestEnvelope(unittest.TestCase):
    def test_equal_endpoints_miss_interior_extrema(self):
        # Ratio is 1 at both vertices, but the mixed ratio has an interior maximum.
        rows = np.array([[9., 1., 3., 3.], [1., 9., 3., 3.]])
        m = np.stack((rows, rows[:, [2, 3, 0, 1]], np.ones_like(rows)), axis=1)
        low, high = pool.envelope(m)
        v = np.log(25 / 9)
        np.testing.assert_allclose(low, [0, -v, 0], atol=2e-13)
        np.testing.assert_allclose(high, [v, 0, 0], atol=2e-13)
        gain = np.array([2., 3., 5., 7.])
        for got, expected in zip(pool.envelope(m[::-1] * gain), (low, high)):
            np.testing.assert_allclose(got, expected + np.log(6 / 35), atol=2e-13)

    def test_disparate_scales_are_independent_of_vertex_order(self):
        # Each vertex has A*B=C*D. In positive odds s the exact maximizing
        # mixture is proportional to m0 + a^-3 m1; Rmax=(1+a)^2/(4a).
        a = .01
        m = np.array([[1., 1., 1., 1.], [a**4, a**2, a**3, a**3]])[:, None]
        expected = np.log((1+a)**2/(4*a))
        for vertices in (m, m[::-1]):
            with self.subTest(order=vertices[0, 0, 0]):
                low, high = pool.envelope(vertices)
                self.assertAlmostEqual(low[0], 0, places=10)
                self.assertAlmostEqual(high[0], expected, places=9)

    def test_hull_against_dense_edges_and_interior(self):
        rng = np.random.default_rng(22)
        m = np.exp(rng.uniform(-1, 1, size=(5, 7, 4)))
        low, high = pool.envelope(m)
        # Independent dense edge sweep checks both enclosure and attainability.
        t = np.linspace(0, 1, 4001)[:, None, None]
        grid = np.concatenate([(1-t)*m[i] + t*m[j] for i in range(len(m)) for j in range(i)])
        inside = np.einsum("iv,vqc->iqc", rng.dirichlet(np.ones(len(m)), 3000), m)
        for arr in (grid, inside):
            a, b, c, d = np.moveaxis(arr, -1, 0)
            y = np.log(a*b/(c*d))
            self.assertTrue((y >= low-1e-12).all() and (y <= high+1e-12).all())
            if arr is grid:
                np.testing.assert_allclose(y.min(0), low, atol=3e-6, rtol=0)
                np.testing.assert_allclose(y.max(0), high, atol=3e-6, rtol=0)
        extra = np.concatenate([m, m[:1], m.mean(axis=0, keepdims=True)])
        np.testing.assert_allclose(pool.envelope(extra), (low, high), atol=1e-12)

    def test_singleton_and_invalid_moments(self):
        a = np.array([[[3., 7., 1., 2.]]])
        np.testing.assert_allclose(pool.envelope(a), [[np.log(10.5)]]*2)
        for invalid in (a[0], a[..., :3], a[:0], a*0, -a, a*np.nan, a*np.inf,
                        np.concatenate((a, a*1.e-70))):
            with self.assertRaises(ValueError):
                pool.envelope(invalid)


class TestRadius(unittest.TestCase):
    def test_simultaneous_queries_and_exact_boundary(self):
        x = np.array([[9., 1., 3., 3.], [1., 9., 3., 3.]])
        m = np.stack([x, np.ones_like(x)], axis=1)
        f = 1.1
        # Moving r from the center toward either endpoint divides R by
        # a factor 1/(1-16r^2/25). The first constraint binds in the interior.
        expected = np.sqrt(25*(1-1/f)/16)
        lo, hi = pool.radius(m, [.5, .5], f, steps=28)
        self.assertLessEqual(lo[0], expected+1e-10)
        self.assertGreaterEqual(hi[0], expected-1e-10)
        self.assertLessEqual(hi[0]-lo[0], 2**-28)
        self.assertEqual((lo[1], hi[1]), (1., 1.))
        for r, within in ((expected-.001, True), (expected+.001, False)):
            edges = (1-r)*m.mean(0) + r*m
            ok = pool.envelope(edges)[0][0] >= np.log(25/9)-np.log(f)
            self.assertEqual(bool(ok), within)

    def test_target_and_restricted_hull(self):
        m = np.array([[1., 1., 1., 1.], [3., 1., 1., 1.]])[:, None]
        # Allowed interval for a 2x center and factor 1.25 is [1.6, 2.5].
        lo, hi = pool.radius(m, [.5, .5], 1.25)
        self.assertAlmostEqual(lo[0], .4, places=6)
        self.assertAlmostEqual(hi[0], .4, places=6)
        restricted = pool.radius(m, [.5, .5], 1.25, vertices=[[.4, .6], [.6, .4]])
        np.testing.assert_equal(restricted, (np.ones(1), np.ones(1)))
        out = pool.analyze(dict(moments=m[:, 0].tolist(), target_ratio=1., factor=1.25))
        self.assertEqual(out["status"], "outside_target")
        self.assertIsNone(out["replacement_fraction"])
        json.dumps(out, allow_nan=False)
        only_high = pool.analyze(dict(moments=m[:, 0].tolist(), vertices=[[0., 1.]], factor=1.25))
        np.testing.assert_allclose(only_high["range_log"], np.log([2., 3.]))
        self.assertAlmostEqual(only_high["replacement_fraction"][0], .5, places=6)

    def test_zero_weight_vertex_and_invalid_spec(self):
        m = np.array([[1., 1., 1., 1.], [3., 1., 1., 1.]])[:, None]
        lo, hi = pool.radius(m, [1., 0.], 1.5)
        self.assertAlmostEqual(lo[0], .25, places=6)
        self.assertAlmostEqual(hi[0], .25, places=6)
        for wrong in ([.4, .4], [-.1, 1.1], [1], [np.nan, 1]):
            with self.assertRaises(ValueError):
                pool.radius(m, wrong)
        for opts in (dict(factor=1.), dict(factor=np.inf), dict(steps=0), dict(steps=49),
                     dict(target=np.nan), dict(vertices=[[1., 1.]])):
            with self.assertRaises(ValueError):
                pool.radius(m, [.5, .5], **opts)
        with self.assertRaises(ValueError):
            pool.analyze(dict(moments=m[:, 0], target_ratio=0.))


if __name__ == "__main__":
    unittest.main()
