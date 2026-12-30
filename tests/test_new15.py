import json
import unittest
import numpy as np
from scipy import sparse
from crnmf import axes, dual, grid, grid_report, layers, pairs, sim15, specific, specific_report, worlds


def brute(A, B, N, link):
    """Sums over ordered pairs of different columns, written out."""
    b = dual.Blind(len(A), N)
    a, c = (b.clean(x - x.mean(1, keepdims=True)) for x in (A, B))
    p = A.shape[1]
    sym = lambda u, v: b.matrix((np.outer(u, v) + np.outer(v, u)) / 2)
    F = dict(a=[sym(a[:, i], a[:, i]) for i in range(p)], b=[sym(c[:, i], c[:, i]) for i in range(p)], x=[sym(a[:, i], c[:, i]) for i in range(p)])
    s = lambda k, l: sum((F[k][i] * F[l][j]).sum() for i in range(p) for j in range(p) if i != j)
    if link:
        return (s('a', 'x') / np.sqrt(s('a', 'a') * s('x', 'x')) + s('b', 'x') / np.sqrt(s('b', 'b') * s('x', 'x'))) / 2
    return s('a', 'b') / np.sqrt(s('a', 'a') * s('b', 'b'))


class TestPairs(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(3)
        L = r.normal(size=(2, 14))
        self.A, self.B = (r.normal(size=(8, 2)) @ L + .3 * r.normal(size=(8, 14)) for _ in range(2))
        self.B = self.B + 2 * self.A
        self.N = r.normal(size=(8, 1))

    def test_equals_every_pair_of_different_columns(self):
        for N in (None, self.N):
            got = pairs.compare(self.A, self.B, nuisance=N, blocks=5)
            self.assertAlmostEqual(got['relation']['similarity'], brute(self.A, self.B, N, False), 10)
            self.assertAlmostEqual(got['correspondence']['similarity'], brute(self.A, self.B, N, True), 10)

    def test_seed_does_not_move_the_value(self):
        v = [pairs.compare(self.A, self.B, blocks=5, seed=s) for s in range(4)]
        for k in ('relation', 'correspondence'):
            self.assertLess(np.ptp([x[k]['similarity'] for x in v]), 1e-12)

    def test_sign_flip_and_bound(self):
        for f, value in ((2., 1.), (-3., -1.)):
            r = pairs.compare(self.A, f * self.A)
            self.assertAlmostEqual(r['relation']['similarity'], 1.)
            self.assertAlmostEqual(r['correspondence']['similarity'], value)

    def test_a_split_scatters_around_the_value_without_a_split(self):
        from crnmf import splits
        x = worlds.world('left', 'kept', columns=600, rng=4)[0]
        A, B, s = x[0], x[2], dual._noise_scale(x[0], x[2])
        got = []
        for seed in range(30):
            G = splits.relation_blocks([A, B], [dual.column_folds(600, 12, seed)] * 2)
            got.append(splits.relation_similarity(G[0], G[1], None, 'columns', s)['similarity'])
        exact = pairs.compare(A, B, scale=s)['relation']['similarity']
        self.assertLess(abs(np.mean(got) - exact), 4 * np.std(got) / np.sqrt(30) + 1e-3)


class TestPath(unittest.TestCase):
    def flipped(self, sign):
        r = np.random.default_rng(1)
        x = worlds.world('kept', 'kept', columns=3000, noise=1e-9, rng=2)[0][0]
        return np.array([s * x + r.normal(size=x.shape) * .7 for s in sign])

    def test_reversal_is_not_stable(self):
        for sign, name in (((1, 1, 1, 1, 1), 'stable'), ((1, 1, -1, -1, -1), 'reversed'), ((1, -1, -1, 1, 1), 'link_lapse')):
            r = grid.analyze(dict(frames=self.flipped(sign), times=np.arange(5.)))
            self.assertEqual(list(r['counts']), [name])
            json.dumps(r, allow_nan=False)
            self.assertIn(grid.LABELS[name], grid_report.render(r))

    def test_rewired(self):
        r = np.random.default_rng(5)
        x = worlds.world('kept', 'kept', columns=3000, noise=1e-9, rng=6)[0][0]
        u, s, v = np.linalg.svd(x - x.mean(1, keepdims=True) - x.mean(0) + x.mean(), full_matrices=False)
        t = s.copy()
        t[0] *= -1
        f = np.array([(u * k) @ v + .7 * r.normal(size=x.shape) for k in (s, t, t)])
        self.assertEqual(dual.read_unit(f)['verdict'], 'rewired')

    def test_names_link_only_shared_columns(self):
        x = self.flipped((1, 1, -1))
        r = np.random.default_rng(0)
        frames, names = [], []
        for v in x:
            k = r.permutation(3000)[:2400]
            frames.append(v[:, k])
            names.append([f'g{i}' for i in k])
        out = dual.read_unit(frames, names=names, aligned=False)
        self.assertEqual((out['relation_state'], out['correspondence_end']), ('kept', 'reversed'))


class TestLayers(unittest.TestCase):
    def test_kinds(self):
        for k in ('same', 'rescaled', 'inverted', 'rewired', 'carried_over', 'relation_changed'):
            r = axes.analyze(sim15.axes(3, k))
            self.assertEqual(r['structure']['kind']['kind'], k)
            self.assertEqual(r['structure']['decision'], 'same_within_margin' if k == 'same' else 'different')
            self.assertIn(layers.NAMES[k], axes.render(r))
            json.dumps(r, allow_nan=False)

    def test_noise_terms_vanish_on_average(self):
        r = np.random.default_rng(0)
        x = r.normal(size=(4000, 1, 5, 7))
        y = np.roll(x, 2, -1) + .5 * x
        want = layers.moments(*(np.repeat(v, 2, 1) for v in (x, y)))
        sd = .2 + .4 * r.uniform(size=7)                                   # at twice this noise aa is still within 5 per cent
        for R in (2, 3):
            got = layers.moments(*(v + sd * r.normal(size=(4000, R, 5, 7)) for v in (x, y)))
            for k in ('aa', 'bb', 'ca', 'cb', 'relation', 'carriers', 'ax', 'bx'):
                d = got[k] - want[k]
                self.assertLess(abs(d.mean()), 4 * d.std() / np.sqrt(4000), f'{k} with {R} assays')

    def test_noise_alone_has_no_kind(self):
        r = np.random.default_rng(1)
        d = layers.describe(*r.normal(size=(2, 30, 3, 6, 16)), .05)
        self.assertEqual((d['kind'], d['readable']), ('undetermined', False))


class TestReserve(unittest.TestCase):
    def test_single_units_are_not_averaged_away(self):
        for f, name in ((0., 'retained'), (.05, 'lost_in_some'), (.25, 'lost_in_some')):
            r = axes.analyze(sim15.axes(2, failing=f))['reserve']
            self.assertEqual((r['decision'], r['units']['lost']), (name, round(48 * f)))
            lo, hi = r['units']['fraction_lost']
            self.assertTrue(lo <= f <= hi)

    def test_controls_replace_a_declared_error(self):
        for lost, name in ((False, 'retained'), (True, 'lost')):
            r = axes.analyze(sim15.axes(4, controls=True, lost=lost))['reserve']
            self.assertEqual((r['decision'], r['bias_source']), (name, 'negative_controls'))
        hidden = sim15.axes(4, controls=True, lost=True, shared_error=.69)
        self.assertEqual(axes.analyze(hidden)['reserve']['decision'], 'undetermined')
        blind = {k: v for k, v in hidden.items() if not k.startswith('control')}
        self.assertEqual(axes.analyze(dict(blind, trial_error=0.))['reserve']['decision'], 'retained')      # what the controls prevent
        self.assertEqual(axes.analyze(blind)['reserve']['reason'], 'uncalibrated_bias')


class TestSpecific(unittest.TestCase):
    def test_shared_is_not_specific(self):
        for mode in ('shared', 'specific'):
            r = specific.analyze(sim15.nuclei(1, mode, cohorts=2), dict(permutations=399))
            self.assertEqual(r['decision'], mode)
            self.assertLess(r['change']['target']['p'], .01)
            json.dumps(r, allow_nan=False)
            self.assertIn(r['label'], specific_report.render(r))

    def test_sparse_dense_and_streamed_agree(self):
        d = sim15.nuclei(1, donors=(1, 1))
        i = d['donor'] == 'd1'
        X, a = d['X'][i], d['anchor']
        one, two = (specific.read_group(x, a, d['stratum'][i]) for x in (X, sparse.csr_matrix(X)))
        num, den, rest = specific.weigh(X[:, a].sum(1), X.sum(1), d['stratum'][i])
        parts = [X[k::3].T @ num[k::3] for k in range(3)]
        for g in (two['num'], np.sum(parts, 0)):
            np.testing.assert_allclose(one['num'], g)
        self.assertEqual(one['var'], rest['var'])

    def test_elasticity_without_counting_noise(self):
        r = np.random.default_rng(0)
        n, lean = 60000, np.array([1., 1., 0., .3, .6, 1.])
        z = np.exp(.3 * r.normal(size=(n, 1)) - .045)
        X = r.poisson(np.exp(.4 * r.normal(size=(n, 1))) * np.array([10., 5., 2000., 1., 1., 1.]) * (1 - lean + lean * z))
        g = specific.read_group(X, np.arange(6) < 2)
        np.testing.assert_allclose(specific.pool([g])[3:], lean[3:], atol=.06)

    def test_a_missing_kind_does_not_shift_a_donor(self):
        r = np.random.default_rng(0)
        G, donor, case, kind = [], [], [], []
        for u in range(16):
            for k in range(2):
                if u < 8 and u % 2 and k:
                    continue                                               # half of the cases lack the second kind
                e = (.2 + .6 * k) * np.ones(300) + .1 * np.linspace(-1, 1, 300)
                G.append(dict(num=e * 10 + .05 * r.normal(size=300), den=np.full(300, 10.), var=1., var_den=1., n=100, mean=np.exp(np.linspace(-1, 1, 300)), depth=0., level=0.))
                donor.append(u), case.append(u < 8), kind.append(k)
        v = specific.compare(G, donor, case, np.arange(300) % 20 == 0, kind=kind, options=dict(permutations=99))
        self.assertLess(abs(v['change']['target']['difference']), .01)

    def test_bad_input(self):
        d = sim15.nuclei(0, donors=(2, 2), genes=80)
        for bad in (dict(d, X=d['X'] + .5), dict(d, target=d['anchor']), dict(d, donor=d['donor'][:-1]), dict(d, target=['x'], feature_names=[str(i) for i in range(80)])):
            with self.assertRaises(ValueError):
                specific.analyze(bad)
        with self.assertRaises(ValueError):
            specific.analyze(d, dict(neighbors=3))


if __name__ == '__main__':
    unittest.main()
