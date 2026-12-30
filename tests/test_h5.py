"""Synthetic H5ADs only. The files are confined to a temporary directory."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse
try:
    import h5py
except ImportError:
    h5py = None

from crnmf import h5


@unittest.skipUnless(h5py is not None, "H5AD support requires h5py")
class TestH5(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "synthetic.h5ad"
        self.cfg = dict(donor="d", kind="t", group="s", control="A", case="B",
                        feature="gene", kind_map={"b": "β", "c": "β", "a": "α"},
                        max_cells=2, seed=17, block_rows=4)
        self.x = np.arange(60, dtype=np.int32).reshape(15, 4)
        self.x[:, 2] = 0
        self.d = np.array(["D1"]*7 + ["D2"]*7 + ["D3"])
        self.t = np.array(["a", "a", "a", "b", "c", "b", "x"]*2 + ["a"])

    def write(self, dense=False):
        utf = h5py.string_dtype()
        with h5py.File(self.path, "w") as f:
            obs = f.create_group("obs")
            obs.create_dataset("d", data=self.d.tolist(), dtype=utf)
            obs.create_dataset("t", data=self.t.tolist(), dtype=utf)
            status = obs.create_group("s")
            status.create_dataset("categories", data=["A", "B"], dtype=utf)
            status["codes"] = [0]*7 + [1]*7 + [-1]
            var = f.create_group("var")
            var.attrs["_index"] = "id"
            var.create_dataset("id", data=["i1", "i2", "i3", "i4"], dtype=utf)
            names = var.create_group("gene")
            names.create_dataset("categories", data=["λ", "λ__1"], dtype=utf)
            names["codes"] = [0, 0, 1, -1]
            if dense:
                f["X"] = self.x
            else:
                x = f.create_group("X")
                x.attrs["encoding-type"] = "csr_matrix"
                x.attrs["shape"] = self.x.shape
                csr = sparse.csr_matrix(self.x)
                for key in ("indices", "indptr", "data"):
                    x[key] = getattr(csr, key)

    def test_sparse_and_dense_match_order_and_metadata(self):
        rng = np.random.default_rng(17)
        wanted = np.sort(np.concatenate([
            rng.choice(start + np.arange(3), 2, replace=False)
            for start in (3, 0, 10, 7)]))
        for dense in (False, True):
            with self.subTest(dense=dense):
                self.write(dense)
                before = hashlib.sha256(self.path.read_bytes()).digest()
                batch = h5.load(self.path, dict(self.cfg, compact_counts=True))
                self.assertEqual(before, hashlib.sha256(self.path.read_bytes()).digest())
                self.assertTrue(sparse.isspmatrix_csr(batch["X"]))
                self.assertEqual(batch["X"].dtype, np.uint16)
                np.testing.assert_array_equal(batch["X"].toarray(), self.x[wanted])
                np.testing.assert_array_equal(batch["depth"], self.x[wanted].sum(axis=1))
                self.assertEqual(batch["depth"].dtype, np.float64)
                np.testing.assert_array_equal(batch["donor"], self.d[wanted])
                self.assertEqual(batch["case"].dtype, np.bool_)
                np.testing.assert_array_equal(batch["case"], wanted >= 7)
                np.testing.assert_array_equal(batch["kind"], np.where(self.t[wanted]=="a", "α", "β"))
                self.assertEqual(batch["features"].tolist(), ["λ", "λ__2", "λ__1", "i4"])
                self.assertEqual(batch["info"]["eligible_rows"], 12)
                self.assertNotIn("D1", json.dumps(batch["info"], allow_nan=False))

    def test_unmapped_unlimited_and_index(self):
        self.write()
        cfg = {k: self.cfg[k] for k in ("donor", "kind", "group", "case", "control")}
        batch = h5.load(self.path, cfg)
        self.assertEqual(batch["features"].tolist(), ["i1", "i2", "i3", "i4"])
        np.testing.assert_array_equal(batch["X"].toarray(), self.x[:-1])
        np.testing.assert_array_equal(batch["kind"], self.t[:-1])

    def test_cohort_safeguards(self):
        self.write()
        for invalid in ({"case": "A"}, {"require": {"s": "A"}}, {"max_cells": 0},
                        {"kind_map": {}}, {"block_rows": 0}):
            with self.assertRaises(ValueError):
                h5.load(self.path, dict(self.cfg, **invalid))
        self.d[7] = self.d[0]
        self.write()
        with self.assertRaisesRegex(ValueError, "both groups"):
            h5.load(self.path, self.cfg)

    def test_incompatible_expression(self):
        for dense in (True, False):
            for value in (0, -1, np.inf, np.nan, 70000):
                with self.subTest(dense=dense, value=value):
                    self.x = np.full((15, 4), value)
                    self.write(dense)
                    with self.assertRaises(ValueError):
                        h5.load(self.path, dict(self.cfg, compact_counts=(value == 70000)))

    def test_csc_rejected(self):
        self.write()
        with h5py.File(self.path, "r+") as f:
            f["X"].attrs["encoding-type"] = "csc_matrix"
        with self.assertRaisesRegex(ValueError, "CSR or dense"):
            h5.load(self.path, self.cfg)


if __name__ == "__main__":
    unittest.main()
