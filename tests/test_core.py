"""Deterministic end-to-end tests for frozen 1.1 readouts and donor inference."""
from copy import deepcopy
from itertools import combinations
import json
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from crnmf import core, programs, inference

OPTS = dict(min_cells=8, permutations=499, bootstrap=100, seed=7, factor=1.1)
QUAD = [0, 1, 2, 3]


def toy(effect="none"):
    # Four training donors, ten held controls, ten cases. Two equally sized kinds.
    donor = np.repeat(np.arange(24), 16)
    kind = np.tile(np.repeat([0, 1], 8), 24)
    case = donor >= 14
    h = np.ones((len(donor), 4))
    a, b = [3., 1., 3., 1.], [1., 3., 1., 3.]
    if effect == "mixing":
        h[case & (kind == 0)] = a
        h[case & (kind == 1)] = b
    elif effect in ("relation", "both"):
        selected = case if effect == "relation" else case & (kind == 0)
        h[selected] = np.tile([a, b], (selected.sum()//2, 1))
    return dict(H=h, donor=donor, case=case, ref=donor < 4, kind=kind)


def subset(data, rows):
    return {key: val[rows] for key, val in data.items()}


def counts():
    data = toy()
    data.pop("H")
    n = len(data["donor"])
    rng = np.random.default_rng(0)
    w = np.repeat(np.eye(4), 5, axis=1) + .001
    x = 1 + rng.poisson((rng.gamma(.1, size=(n, 4))*80) @ w)
    return dict(data, X=csr_matrix(x), features=np.array([f"g{i}" for i in range(20)]))


class TestCore(unittest.TestCase):
    def test_two_endpoints_can_be_separated(self):
        for effect, status in [("none", "no_detection"), ("mixing", "mixing_difference"),
                               ("relation", "relation_difference"), ("both", "both")]:
            with self.subTest(effect=effect):
                model, result = core.analyze(toy(effect), OPTS, quad=QUAD)
                json.dumps([model, result], allow_nan=False)
                self.assertEqual(result["decision"]["status"], status)
                self.assertEqual(result["excluded"], 4)
                self.assertEqual(result["groups"]["control"]["usable"], 10)
                self.assertEqual(result["groups"]["case"]["usable"], 10)
                self.assertEqual(model["reference_log"], 0.)
                group = result["groups"]["case"]
                if effect == "mixing":
                    self.assertAlmostEqual(group["maximum_deviation"]["median"], 0.)
                    self.assertAlmostEqual(group["global_drift"]["median"], np.log(25/9))
                    self.assertAlmostEqual(group["local_radius"]["median"],
                                           np.sqrt(25*(1-1/1.1)/16), places=6)
                    self.assertIsNone(group["reference_radius"]["median"])
                if effect == "relation":
                    self.assertAlmostEqual(group["maximum_deviation"]["median"], np.log(25/9))
                    self.assertEqual(group["local_radius"]["median"], 1.)

    def test_holdout_external_and_blind_fit(self):
        data = toy("mixing")
        model, result = core.analyze(data, OPTS)
        self.assertEqual((model["search_count"], model["usable_count"]), (3, 3))
        frozen = json.loads(json.dumps(model))
        other = deepcopy(data)
        other["H"][~data["ref"]] = np.arange(1, 5)*1.e4
        self.assertEqual(core.fit(other, OPTS), frozen)
        with self.assertRaisesRegex(ValueError, "overlap"):
            core.evaluate(frozen, data, external=True)
        ext = subset(data, ~data["ref"])
        res = core.evaluate(frozen, ext, external=True)
        self.assertEqual(res["excluded"], 0)
        self.assertEqual(res["decision"], result["decision"])
        self.assertEqual(res["groups"], result["groups"])
        relabel = deepcopy(data)
        relabel["case"][data["donor"] == 0] = True
        with self.assertRaisesRegex(ValueError, "overlap"):
            core.evaluate(frozen, relabel)
        with self.assertRaises(ValueError):
            core.evaluate(frozen, subset(data, data["ref"]))
        with self.assertRaises(ValueError):
            core.evaluate(frozen, dict(data, programs=["1", "0", "2", "3"]))
        other["kind"][~data["ref"]] = 9
        with self.assertRaisesRegex(ValueError, "unexpected kind"):
            core.evaluate(frozen, other)

    def test_exclusions_and_control_gate(self):
        data = toy("both")
        data["H"][data["donor"] == 4, 0] = 0.
        use = ~((data["donor"] == 14) & (data["kind"] == 1))
        _, res = core.analyze(subset(data, use), OPTS, quad=QUAD)
        self.assertEqual(res["groups"]["control"]["nonpositive"], 1)
        self.assertEqual(res["groups"]["case"]["incomplete"], 1)
        self.assertEqual(res["decision"]["n_control"], 9)
        self.assertEqual(res["decision"]["n_case"], 9)
        small = subset(data, (data["donor"] < 8) | data["case"])
        _, res = core.analyze(small, OPTS, quad=QUAD)
        self.assertEqual(res["decision"]["status"], "not_confirmed")
        self.assertIn("insufficient_evaluation", res["decision"]["reasons"])
        self.assertNotIn("comparison", res["decision"])

    def test_auto_split_is_donorwise(self):
        data = toy()
        del data["ref"]
        r = core.reference(data, seed=5)
        self.assertEqual(len(np.unique(data["donor"][r])), 7)
        self.assertFalse((data["case"] & r).any())
        self.assertFalse(set(data["donor"][r]) & set(data["donor"][~r]))
        idx = np.random.default_rng(42).permutation(len(r))
        np.testing.assert_array_equal(core.reference(subset(data, idx), seed=5), r[idx])

    def test_schema_quad_and_settings_fail_closed(self):
        d = toy()
        for edit in (dict(case=d["case"][1:]), dict(ref=d["case"]),
                     dict(ref=np.arange(len(d["ref"])) < 5), dict(case=d["case"]*2),
                     dict(donor=d["donor"].astype(float)), dict(H=d["H"][1:]),
                     dict(X=d["H"]), dict(H=d["H"]*0), dict(H=-d["H"]),
                     dict(H=d["H"]*np.nan), dict(case=np.arange(len(d["case"]))%2),
                     dict(kind=np.ones_like(d["kind"])), dict(programs=["a"]*4)):
            with self.subTest(keys=list(edit)), self.assertRaises(ValueError):
                core.fit({**d, **edit}, OPTS)
        for q in ([0, 0, 1, 2], [0, 1, 2, 4], [0, 1, 2], [0, 1, 2, 3.]):
            with self.assertRaises(ValueError):
                core.fit(d, OPTS, quad=q)
        for options in ({"bad": 2}, {"factor": 1}, {"seed": -1}, {"min_eval": 1},
                        {"base": "bad"}, {"required_fraction": 0.}, {"alpha": np.nan}):
            with self.assertRaises(ValueError):
                core.settings(options)

    def test_reference_only_kl_and_disjoint_readout(self):
        data = counts()
        opts = dict(OPTS, k=4, genes=20, panel_size=2, restarts=3, iters=45, train_cells=64)
        model, result = core.analyze(data, opts)
        read = model["readout"]
        self.assertEqual(read["training_cells"], 64)
        self.assertEqual(len(set(sum(read["panels"], []))), 8)
        np.testing.assert_allclose(np.sum(read["basis"], axis=1), 1, atol=1e-10)
        self.assertTrue(np.min(read["basis"]) >= 0)
        self.assertEqual(len(read["stability"]), 4)
        json.dumps([model, result], allow_nan=False)
        x = data["X"].toarray()
        x[~data["ref"], :] = np.arange(1, 21)*100
        refit = core.fit(dict(data, X=x), opts)
        self.assertEqual(model, refit)
        # The same frozen genes in a different column order must give identical scores.
        other = dict(data, X=data["X"][:, ::-1], features=data["features"][::-1])
        self.assertEqual(core.evaluate(model, other), result)

    def test_prespecified_panels(self):
        data = counts()
        panels = [[f"g{5*i}", f"g{5*i+1}"] for i in range(4)]
        model, result = core.analyze(data, OPTS, panels=panels)
        self.assertEqual(result["readout"], "panels")
        self.assertNotIn("basis", model["readout"])
        self.assertEqual(result["k"], 4)
        changed = data["features"].copy()
        changed[0] = "new"
        with self.assertRaisesRegex(ValueError, "missing"):
            core.evaluate(model, dict(data, features=changed))


class TestPrograms(unittest.TestCase):
    def test_panel_uses_full_depth(self):
        x = np.array([[2, 3, 4, 5, 6, 10]])
        features = list("abcdef")
        panels = [["a", "b"], ["c"], ["d"], ["e"]]
        p = programs.panel_scores(x, features, panels)
        np.testing.assert_allclose(p, np.array([[5, 4, 5, 6]])/30)
        np.testing.assert_allclose(programs.panel_scores(x, features, panels, [60]), p/2)
        for fn in (lambda: programs.panel_scores(x, features, panels, [10]),
                   lambda: programs.panel_scores(x, features, panels + [["a"]]),
                   lambda: programs.panel_scores(x, list("aacdef"), panels),
                   lambda: programs.panel_scores(x, features, panels[:3]),
                   lambda: programs.panel_scores(-x, features, panels),
                   lambda: programs.as_counts(x*np.nan),
                   lambda: programs.as_counts(-x)):
            with self.assertRaises(ValueError):
                fn()

    def test_nmf_guardrails(self):
        for changes in (dict(restarts=1), dict(train_cells=2), dict(k=3), dict(panel_size=6)):
            opts = dict(k=4, genes=20, panel_size=2, restarts=2, train_cells=8)
            opts.update(changes)
            with self.assertRaises(ValueError):
                programs.learn(np.ones((8, 20)), np.arange(8), np.arange(20), **opts)


class TestInference(unittest.TestCase):
    def test_exact_max_t_vs_direct_label_enumeration(self):
        a = np.array([[0., 5.], [2., 4.], [3., 0.]])
        b = np.array([[4., 2.], [7., 6.], [8., 7.]])
        res = inference.compare(a, b, n_perm=99, n_boot=100)
        self.assertTrue(res["exact"])
        self.assertEqual(res["permutations"], 20)
        z = np.vstack((a, b))
        observed = (b.mean(0) - a.mean(0))/z.std(0)
        null = []
        for idx in combinations(range(6), 3):
            flag = np.isin(np.arange(6), idx)
            null.append(((z[flag].mean(0)-z[~flag].mean(0))/z.std(0)).max())
        expect = (np.array(null)[:, None] >= observed-1.e-9).mean(0)
        np.testing.assert_allclose(res["p_maxT"], expect)
        np.testing.assert_allclose(res["difference"], b.mean(0)-a.mean(0))

    def test_monte_carlo_ties_and_gate(self):
        one = np.ones((12, 2))
        flags = dict(seed=3, n_perm=99, n_boot=100)
        res = inference.compare(one, 2*one, **flags)
        self.assertFalse(res["exact"])
        self.assertEqual(res["p_maxT"], [.01, .01])
        self.assertEqual(res["pointwise_ci95"], [[1., 1.], [1., 1.]])
        self.assertEqual(res, inference.compare(one, 2*one, **flags))
        self.assertEqual(inference.compare(one, one, **flags)["p_maxT"], [1., 1.])
        self.assertAlmostEqual(inference.lower_rate(9, 9), .05**(1/9))
        self.assertEqual(inference.lower_rate(0, 9), 0.)
        good = [dict(maximum_deviation=0., local_radius=1.)]*10
        bad = [dict(maximum_deviation=1., local_radius=0.)]*10
        opts = core.settings(OPTS)
        a = inference.decide(good, bad, opts, stable=False)
        self.assertEqual(a["status"], "not_confirmed")
        self.assertIn("unstable_dictionary", a["reasons"])
        b = inference.decide(good[:8], bad, opts)
        self.assertEqual(b["status"], "not_confirmed")
        self.assertIn("control_preservation_unconfirmed", b["reasons"])
        with self.assertRaises(ValueError):
            inference.compare(one[:1], one, **flags)
        with self.assertRaises(ValueError):
            inference.compare(one, one*np.nan, **flags)


if __name__ == "__main__":
    unittest.main()
