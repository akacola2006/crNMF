import json
import unittest
import numpy as np
from crnmf import budget, core, dual, grid, grid_report, interactions, pooling, worlds


class TestDual(unittest.TestCase):
    def test_same_space_as_u_centering(self):
        x = np.random.default_rng(0).normal(size=(8, 30))
        self.assertTrue(np.allclose(dual.Blind(8).matrix(x @ x.T), interactions.u_center(x @ x.T)))

    def test_four_term_relations_span_the_space(self):
        n = 6
        found = []
        for a in range(n):
            for b in range(n):
                for c in range(n):
                    for d in range(n):
                        if len({a, b, c, d}) == 4:
                            u, v = np.zeros(n), np.zeros(n)
                            u[a], u[b], v[c], v[d] = 1, -1, 1, -1
                            q = np.outer(u, v) + np.outer(v, u)
                            self.assertTrue(np.allclose(dual.Blind(n).matrix(q), q))
                            found.append(q.ravel())
        self.assertEqual(np.linalg.matrix_rank(np.array(found)), n * (n - 3) // 2)

    def test_blind_to_row_noise_and_nuisance(self):
        r = np.random.default_rng(1)
        z, h, noise = r.normal(size=(9, 2)), r.normal(size=(9, 2)), np.diag(r.uniform(1, 5, 9))
        g = r.normal(size=(9, 9))
        g = g + g.T
        b = dual.Blind(9, z)
        self.assertTrue(np.allclose(b.matrix(g + z @ h.T + h @ z.T + noise), b.matrix(g)))

    def test_large_tables_use_the_same_inverse(self):
        r = np.random.default_rng(2)
        m = 1600
        z, d = r.normal(size=(m, 1)), r.uniform(size=m)
        b = dual.Blind(m, z)
        P = np.eye(m) - b.U @ b.U.T
        self.assertTrue(np.allclose((P * P) @ b.solve(d), d))

    def test_carriers_do_not_see_a_change_of_rows_only(self):
        x, _ = worlds.world('left', 'kept', columns=3000, rng=3)
        r = dual.read_unit(x)
        self.assertEqual((r['relation_state'], r['carrier_state']), ('left', 'kept'))

    def test_scale_and_row_offsets_do_not_matter(self):
        x, _ = worlds.world('kept', 'kept', columns=2000, rng=4)
        a = dual.read_unit(x)
        depth = np.random.default_rng(0).normal(size=(5, x.shape[1], 1)) * 4
        b = dual.read_unit([v * k + s for v, k, s in zip(x, (1, 3, .2, 7, 2), depth)])
        self.assertTrue(np.allclose([e['similarity'] for e in a['relation']], [e['similarity'] for e in b['relation']]))
        self.assertTrue(np.allclose([e['similarity'] for e in a['carriers']], [e['similarity'] for e in b['carriers']]))

    def test_named_columns_may_be_reordered_or_partly_missing(self):
        x, _ = worlds.world('kept', 'kept', columns=3000, rng=5)
        r = np.random.default_rng(0)
        frames, names = [], []
        for v in x:
            k = r.permutation(3000)[:2200]
            frames.append(v[:, k])
            names.append([f'g{i}' for i in k])
        out = dual.read_unit(frames, names=names, aligned=False)
        self.assertEqual(out['relation_state'], 'kept')
        self.assertEqual(out['carrier_state'], 'unreadable')


class TestGrid(unittest.TestCase):
    def test_nine_worlds(self):
        for i, ((a, b), name) in enumerate(dual.NAMES.items()):
            x, _ = worlds.world(a, b, columns=4000, rng=[7, i])
            self.assertEqual(dual.read_unit(x)['verdict'], name)

    def test_noise_is_not_a_relation(self):
        for bad in (0, 3):
            x, _ = worlds.world(none=True, bad_rows=bad, columns=3000, rng=8 + bad)
            self.assertEqual(dual.read_unit(x)['verdict'], 'unreadable')

    def test_bad_measurement_is_not_a_departure(self):
        x, q = worlds.world(bad_rows=3, shared_artifact=3., columns=4000, rng=11)
        self.assertEqual(dual.read_unit(x, quality=q)['verdict'], 'stable')

    def test_quality_outliers_are_found_even_when_they_are_the_majority(self):
        r = np.random.default_rng(0)
        strata = np.repeat([0, 1], [8, 11])
        q = 10 + r.normal(size=(8, 1)) * .1 + r.normal(size=19) * .05 + r.normal(size=(8, 19)) * .03
        self.assertFalse(dual.outlying(q, strata).any())
        q[1, :5] += .4
        self.assertEqual(np.argwhere(dual.outlying(q, strata)).tolist(), [[1, i] for i in range(5)])

    def test_table_report_and_json(self):
        a, qa = worlds.world('kept', 'left', columns=3000, rng=12)
        b, qb = worlds.world('left', 'left', columns=3000, rng=13)
        r = grid.analyze(dict(frames=np.array([a, b]), times=np.arange(5), qc=np.array([qa, qb]), unit_ids=['<b>', 'y']))
        json.dumps(r, allow_nan=False)
        self.assertEqual(r['counts'], {'carried_over': 1, 'persistent_change': 1})
        page = grid_report.render(r)
        self.assertNotIn('単位 <b>', page)
        self.assertIn('担い手が替わっても保たれる', page)

    def test_bad_input(self):
        x, _ = worlds.world(columns=50, rng=1)
        for bad in (dict(frames=x, times=[0, 1, 1, 2, 3]), dict(frames=x[:2], times=[0, 1])):
            with self.assertRaises(ValueError):
                grid.analyze(bad)
        with self.assertRaises(ValueError):
            grid.analyze(dict(frames=x, times=range(5)), dict(limits=.5))


class TestCells(unittest.TestCase):
    def test_few_cells_are_not_fragility(self):
        r = np.random.default_rng(0)
        raw, fixed = [], []
        for _ in range(30):
            m, v = [], []
            for _ in range(6):
                h = r.poisson(np.exp(.8 * r.normal(size=(150, 4))) * 15).astype(float)
                q = h.T @ h / len(h)
                m.append([q[0, 2], q[1, 3], q[0, 3], q[1, 2]])
                v.append(pooling.ratio_variance(h, [0, 1, 2, 3]))
            m = np.array(m)
            w = np.full(6, 1 / 6)
            raw.append(pooling.radius(m[:, None], w)[0][0])
            fixed.append(pooling.radius(pooling.without_sampling(m, v)[0][:, None], w)[0][0])
        self.assertLess(np.median(raw), .6)
        self.assertGreater(np.median(fixed), np.median(raw) + .1)

    def test_groups_are_compared_at_equal_cell_numbers(self):
        r = np.random.default_rng(3)
        H, donor, kind = [], [], []
        for i in range(40):
            for k in range(4):
                n = 40 if i >= 24 else 300
                H.append(r.poisson(np.exp(.8 * r.normal(size=(n, 4))) * 15) + .1)
                donor += [i] * n
                kind += [f'k{k}'] * n
        donor = np.array(donor)
        d = dict(H=np.concatenate(H), donor=donor, kind=np.array(kind), case=donor >= 24, ref=donor < 10)
        opt = dict(permutations=999, bootstrap=100)
        plain = core.analyze(d, dict(opt, matched_draws=0), quad=[0, 1, 2, 3])[1]['decision']
        fair = core.analyze(d, opt, quad=[0, 1, 2, 3])[1]['decision']
        self.assertLess(plain['comparison']['p_maxT'][1], .05)
        self.assertGreater(fair['comparison']['p_maxT'][1], .05)
        self.assertEqual(fair['cells_per_kind_compared'], [40] * 4)

    def test_bundled_budget_finds_four_term_relation(self):
        r = np.random.default_rng(5)
        K, pairs = 6, budget.pair_basis(6)
        d, donor, kind = [], [], []
        for i in range(14):
            for k in range(6):
                A = r.normal(size=(K, K)) * .5
                L = A @ A.T
                u, v = np.eye(K)[0] - np.eye(K)[3], np.eye(K)[1] - np.eye(K)[2]
                L -= (u @ L @ v) / 4 * (np.outer(u, v) + np.outer(v, u))
                d.append(np.einsum('jab,ab->j', pairs, L))
                donor.append(i)
                kind.append(k)
        S = np.repeat(np.eye(15)[None] * 1e-3, len(d), 0)
        exact = np.array(d)
        for values in (exact, exact + r.normal(size=exact.shape) * np.sqrt(1e-3)):
            rel = budget.find_relations(values, S, np.array(donor), np.array(kind), n_null=100)
            self.assertEqual(rel['n'], 1)
            Q = budget.as_matrix(rel['q'][:, 0], pairs)
            self.assertLess(np.abs(np.diag(Q)).max(), 1e-9)
            self.assertGreater(abs(u @ Q @ v) / np.linalg.norm(Q) / 2 ** .5, .97)


if __name__ == '__main__':
    unittest.main()
