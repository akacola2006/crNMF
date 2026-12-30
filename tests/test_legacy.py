"""Check the bundled budget implementation on generated counts."""
import json
import unittest
import numpy as np
from crnmf import legacy, budget


def toy():
    rng = np.random.default_rng(812)
    w = np.repeat(np.eye(4), 6, axis=1) + rng.uniform(.002, .025, (4, 24))
    w /= w.sum(1, keepdims=True)
    rows, ids, kinds = [], [], []
    for i in range(20):
        for t in range(5):
            params = rng.uniform(.12, .9, size=3)
            a, b, c = rng.normal(size=(120, 3)).T * params[:, None]
            if i >= 16:
                b = .8 * a + .2 * b
            logits = np.column_stack((a+c, -a+c, b-c, -b-c))
            usage = np.exp(logits)
            rows.append(rng.poisson(5000 * (usage/usage.sum(1, keepdims=True)) @ w))
            ids.extend([i] * len(a))
            kinds.extend([t] * len(a))
    ids = np.asarray(ids)
    return np.vstack(rows), ids, np.asarray(kinds), ids >= 16, ids < 12


class Legacy(unittest.TestCase):
    def test_absent(self):
        with self.assertRaises(ValueError):
            legacy.run([], [], [], [], [])

    def test_external_archive_disabled(self):
        with self.assertRaisesRegex(ValueError, "External archives"):
            legacy.run([], [], [], [], [], source="example.zip")

    def test_original(self):
        x, donor, kind, case, ref = toy()
        old = budget
        f = old.fit(x, donor, kind, 4, ref, seed=0, restarts=2)
        got = legacy.run(x, donor, kind, case, ref,
                         k=4, n_perm=49, restarts=2, mode="original")
        json.dumps(got, allow_nan=False)
        rel = f["relations"]
        self.assertEqual(got["n_relations"], rel["n"])
        if rel["n"]:
            test = ~f["reference"]
            obs = {key:f["defects"][key][test] for key in ("d", "S")}
            d = f["donor"][test]
            out = old.loss_test(obs, d, d.astype(int) >= 16, rel, n=49, seed=0)
            self.assertEqual(got["p"], out["p"])
        else:
            self.assertEqual(got["status"], "no_relation")

    def test_frozen(self):
        x, donor, kind, case, ref = toy()
        opts = dict(k=4, n_perm=49, restarts=2)
        a = legacy.run(x, donor, kind, case, ref, **opts)
        x[~ref] = x[~ref, ::-1].copy()
        b = legacy.run(x, donor, kind, case, ref, **opts)
        for key in ("programs", "trace_cutoff", "discovery_p", "stability", "n_relations"):
            self.assertEqual(a[key], b[key])
        for qa, qb in zip(a["relations"], b["relations"]):
            np.testing.assert_allclose(qa["q"], qb["q"])
            self.assertEqual(qa["leak"], qb["leak"])
        self.assertIn(a["status"], ("ok", "no_relation"))
        json.dumps(a, allow_nan=False)

    def test_invalid_or_insufficient(self):
        x, donor, kind, case, ref = toy()
        opts = dict(k=4, n_perm=49, restarts=2)
        a = legacy.run(x, donor, kind, case, ref & (donor < 2), **opts)
        self.assertEqual(a["status"], "insufficient")
        self.assertIsNone(a["p"])
        ref[0] = False
        with self.assertRaisesRegex(ValueError, "donor"):
            legacy.run(x, donor, kind, case, ref, **opts)


if __name__=="__main__":
    unittest.main()
