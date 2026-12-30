"""Search for shared relations: known answers, invariances, refusals."""
import json, tempfile, unittest, warnings
from pathlib import Path
import numpy as np
from crnmf import find, simfind, cli

SMALL = dict(donors=48, groups=4, genes=1200, carriers=90, size=.5, depth=2e5)
FAST = dict(relations=5, repeats=1, bins=(300,), halves=8)


def shared(r):
    return {q['id']: tuple(g['name'] for g in q['groups'] if g['shares']) for q in r['relations'] if q['found']}


class TestFind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter('ignore')
        cls.w, cls.truth = simfind.world(1, **SMALL)
        cls.r = find.analyze(**cls.w, options=FAST)

    def test_both_relations_and_their_parts(self):
        s = shared(self.r)
        self.assertEqual(sorted(s.values()), [('group0', 'group1', 'group2'), ('group0', 'group3')])
        kinds = {tuple(g['name'] for g in q['groups'] if g['shares']): {p['kind'] for p in q['parts']} for q in self.r['relations'] if q['found']}
        self.assertEqual(kinds['group0', 'group1', 'group2'], {'different'})
        self.assertNotIn('different', kinds['group0', 'group3'])
        self.assertEqual(self.r['different_parts'], 1)

    def test_true_carriers_named(self):
        q = next(q for q in self.r['relations'] if q['different_parts'])
        for rel, g, k, sign in self.truth:
            if rel == 0:
                top = [v[0] for side in ('up', 'down') for v in q['programme'][f'group{g}'][side][:20]]
                self.assertGreater(np.isin(top, self.w['features'][f'group{g}'][k]).mean(), .8)

    def test_no_feature_read_twice(self):
        for q in self.r['relations']:
            names = [v[0] for g in q['programme'].values() for side in g.values() for v in side]
            self.assertEqual(len(names), len(set(names)))

    def test_nothing_shared(self):
        w, _ = simfind.world(5, null=True, **SMALL)
        self.assertEqual(find.analyze(**w, options=FAST)['found'], 0)

    def test_leak_is_never_called_different(self):
        r = find.analyze(**simfind.leaking(1, donors=48, genes=1500, leak=.15), options=FAST)
        self.assertEqual(r['different_parts'], 0)

    def test_names_and_order_do_not_matter(self):
        rng = np.random.default_rng(0)
        new = {a: b for a, b in zip(self.w['features']['group0'], rng.permutation([f'x{i}' for i in range(1200)]))}
        w = {k: dict(v) for k, v in self.w.items()}
        for g in w['tables']:
            i, j = rng.permutation(48), rng.permutation(1200)
            w['tables'][g] = w['tables'][g][i][:, j]
            w['samples'][g], w['covariates'][g] = w['samples'][g][i], w['covariates'][g][i]
            w['features'][g] = np.array([new[f] for f in w['features'][g][j]])
        r = find.analyze(**w, options=FAST)
        self.assertEqual(sorted(shared(r).values()), sorted(shared(self.r).values()))

    def test_different_feature_sets(self):
        w = {k: dict(v) for k, v in self.w.items()}
        w['features'] = {g: np.char.add(g + '_', f) for g, f in w['features'].items()}
        r = find.analyze(**w, options=FAST)
        self.assertIn(('group0', 'group1', 'group2'), shared(r).values())
        self.assertTrue(all(p['kind'] == 'unread' for q in r['relations'] if q['found'] for p in q['parts']))

    def test_missing_samples(self):
        w = {k: dict(v) for k, v in self.w.items()}
        for k in ('tables', 'samples', 'covariates'):
            w[k]['group1'] = w[k]['group1'][6:]
        self.assertIn(('group0', 'group1', 'group2'), shared(find.analyze(**w, options=FAST)).values())

    def test_no_sample_value_in_the_result(self):
        t = json.dumps(self.r, allow_nan=False)
        self.assertFalse(any(s in t for s in self.w['samples']['group0']))

    def test_class_is_not_a_relation(self):
        """A difference of two classes that moves every group must not count as a shared relation when the class is declared."""
        w, _ = simfind.world(7, null=True, **SMALL)
        y = np.arange(48) % 2
        w['tables'] = {g: np.random.default_rng(i).poisson(c * np.exp(np.outer(y, .5 * np.random.default_rng(50 + i).normal(size=1200))))
                       for i, (g, c) in enumerate(w['tables'].items())}
        case = {s: bool(v) for s, v in zip(w['samples']['group0'], y)}
        self.assertGreater(find.analyze(**w, options=FAST)['found'], 0)
        self.assertEqual(find.analyze(**w, options=FAST, case=case)['found'], 0)

    def test_confirm(self):
        w, _ = simfind.world(1, **SMALL)
        c = find.confirm(self.r, **w, options=dict(lookalikes=60), case={s: bool(i % 2) for i, s in enumerate(w['samples']['group0'])})
        self.assertEqual(c['confirmed'], 2)
        self.assertEqual(len(c['relations'][0]['class']['r_case']), len(c['relations'][0]['groups']))
        v, _ = simfind.world(9, null=True, **SMALL)
        self.assertEqual(find.confirm(self.r, **v, options=dict(lookalikes=60))['confirmed'], 0)

    def test_bad_inputs(self):
        w = {k: dict(v) for k, v in self.w.items()}
        for key, value in [('tables', -w['tables']['group0']), ('samples', w['samples']['group0'][:-1]), ('features', np.repeat('a', 1200)),
                           ('covariates', np.full((48, 1), np.nan))]:
            bad = {k: dict(v) for k, v in w.items()}
            bad[key]['group0'] = value
            with self.assertRaises(ValueError):
                find.analyze(**bad)
        with self.assertRaises(ValueError):
            find.analyze(**w, options=dict(nothing=1))
        with self.assertRaises(ValueError):
            find.analyze(**{k: {'group0': v['group0']} for k, v in w.items()})

    def test_command_line_and_h5ad(self):
        try:
            import h5py
        except ImportError:
            self.skipTest('h5py')
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            rng = np.random.default_rng(0)
            C = np.concatenate([self.w['tables'][g] for g in self.w['tables']])
            a = rng.binomial(C.astype(int), .5)
            X = np.concatenate([a, C - a]).astype(np.float32)
            who = np.tile(np.concatenate([self.w['samples'][g] for g in self.w['samples']]), 2)
            kind = np.tile(np.repeat(list(self.w['tables']), 48), 2)
            cov = np.tile(np.concatenate([self.w['covariates'][g][:, 0] for g in self.w['tables']]), 2)
            from scipy import sparse
            S = sparse.csr_matrix(X)
            with h5py.File(t / 'x.h5ad', 'w') as f:
                x = f.create_group('X')
                x.attrs['shape'], x.attrs['encoding-type'] = S.shape, 'csr_matrix'
                for k in ('data', 'indices', 'indptr'):
                    x[k] = getattr(S, k)
                f['obs/who'], f['obs/kind'], f['obs/batch'] = who.astype('S'), kind.astype('S'), cov
                f['var/_index'] = self.w['features']['group0'].astype('S')
                f['var'].attrs['_index'] = '_index'
            d = find.bulk_h5ad(t / 'x.h5ad', 'who', 'kind', covariates=['batch'], min_cells=2, block=77)
            part = find.bulk_h5ad(t / 'x.h5ad', 'who', 'kind', kind_map={'group0': 'A', 'group1': 'A', 'group2': 'B'}, group='kind', case='group0', min_cells=2)
            self.assertEqual(sorted(part['tables']), ['A', 'B'])
            self.assertEqual(part['tables']['A'].sum(), self.w['tables']['group0'].sum() + self.w['tables']['group1'].sum())
            for g in self.w['tables']:
                o = np.argsort(self.w['samples'][g])
                self.assertTrue(np.array_equal(d['tables'][g], self.w['tables'][g][o]))
            (t / 'c.json').write_text(json.dumps(dict(donor='who', kind='kind', covariates=['batch'], min_cells=2)))
            (t / 's.json').write_text(json.dumps({**FAST, 'bins': [300]}))
            self.assertEqual(cli.main(['find', str(t / 'x.h5ad'), '--config', str(t / 'c.json'), '--settings', str(t / 's.json'), '--out', str(t / 'a')]), 0)
            r = json.loads((t / 'a/result.json').read_text())
            self.assertEqual(sorted(shared(r).values()), sorted(shared(self.r).values()))
            self.assertEqual(cli.main(['confirm', str(t / 'x.h5ad'), '--config', str(t / 'c.json'), '--model', str(t / 'a/result.json'), '--out', str(t / 'b')]), 0)
            self.assertEqual(json.loads((t / 'b/result.json').read_text())['confirmed'], 2)
            self.assertIn('別の資料での確認', (t / 'b/report.html').read_text())


if __name__ == '__main__':
    unittest.main()
