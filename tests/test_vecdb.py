"""
Tests for Two-level Spilled IVF-PQ16. Run:  python -m unittest discover -s tests -v
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import vec_db  # noqa: E402
from vec_db import VecDB  # noqa: E402

D = 64


def write_db(path, rows):
    np.asarray(rows, dtype=np.float32).tofile(path)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmp, "db.dat")
        self._old_k = os.environ.get("VECDB_K")

    def tearDown(self):
        shutil.rmtree(self.tmp)
        if self._old_k is None:
            os.environ.pop("VECDB_K", None)
        else:
            os.environ["VECDB_K"] = self._old_k

    def patch(self, **kw):
        for name, val in kw.items():
            old = getattr(vec_db, name)
            setattr(vec_db, name, val)
            self.addCleanup(setattr, vec_db, name, old)


class TestRandomDB(Base):
    """3,000 random unit rows, 16 lists: enough for RAIR to spill many rows."""

    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(0)
        x = rng.normal(size=(3000, D))
        self.x = x / np.linalg.norm(x, axis=1, keepdims=True)
        write_db(self.db_path, self.x)
        os.environ["VECDB_K"] = "16"
        self.db = VecDB(self.db_path, new_db=True)

    def test_init_stores_only_simple_values(self):
        for obj in (VecDB(self.db_path, new_db=False), self.db):
            for name, val in vars(obj).items():
                self.assertIsInstance(val, (str, int, bool, type(None)), name)

    def test_no_module_level_arrays(self):
        for name, val in vars(vec_db).items():
            self.assertNotIsInstance(val, np.ndarray, name)

    def test_same_query_same_nonzero_counters(self):
        q = np.random.default_rng(1).normal(size=D).astype(np.float32)
        r1, b1, d1 = self.db.retrieve_one(q, 30, 10)
        r2, b2, d2 = self.db.retrieve_one(q, 30, 10)
        self.assertEqual(r1, r2)
        self.assertEqual((b1, d1), (b2, d2))
        self.assertGreater(b1, 0)
        self.assertGreater(d1, 0)
        _, b4, d4 = self.db.retrieve(np.stack([q] * 4), 30, 10)
        self.assertEqual((b4, d4), (4 * b1, 4 * d1))

    def test_index_must_be_on_disk(self):
        q = np.ones(D, dtype=np.float32)
        self.db.retrieve_one(q, 30, 10)
        shutil.move(self.db.index_path, self.db.index_path + ".moved")
        with self.assertRaises(FileNotFoundError):
            self.db.retrieve_one(q, 30, 10)

    def test_rows_are_spilled(self):
        ids = np.fromfile(os.path.join(self.db.index_path, "ids.i32"), np.int32)
        self.assertGreater(len(ids), 3000)                 # some rows stored twice
        self.assertEqual(len(np.unique(ids)), 3000)        # every row at least once
        self.assertLessEqual(np.bincount(ids).max(), 2)    # never more than twice

    def test_no_duplicate_ids_in_results(self):
        rng = np.random.default_rng(5)
        for knob in (0, 10, 50, 1000):
            for _ in range(10):
                res, _, _ = self.db.retrieve_one(rng.normal(size=D).astype(np.float32), knob, 10)
                self.assertEqual(len(res), len(set(res)))

    def test_knob_opens_more(self):
        q = np.random.default_rng(2).normal(size=D).astype(np.float32)
        costs = [self.db.retrieve_one(q, k, 10)[1] for k in (0, 20, 200)]
        self.assertLess(costs[0], costs[1])
        self.assertLess(costs[1], costs[2])

    def test_everything_opened_equals_brute_force(self):
        self.patch(P_MAX=10 ** 6, RERANK_MIN=10 ** 6, BRANCH_MIN=10 ** 6)
        rng = np.random.default_rng(3)
        for _ in range(5):
            q = rng.normal(size=D)
            s = self.x @ unit(q)
            truth = list(np.lexsort((np.arange(len(s)), -s))[:10])
            res, _, _ = self.db.retrieve_one(q.astype(np.float32), 10 ** 6, 10)
            self.assertEqual(res, truth)

    def test_query_stats_match_counters(self):
        """The per-file tally used by eval.py adds up to the code's counters."""
        tally = {}
        orig = VecDB.__dict__["_read"].__func__

        def wrapped(ctr, path, *a):
            before = ctr.bytes_read
            out = orig(ctr, path, *a)
            name = "__db__" if os.path.abspath(path) == os.path.abspath(self.db_path) else os.path.basename(path)
            tally[name] = tally.get(name, 0) + ctr.bytes_read - before
            return out
        VecDB._read = staticmethod(wrapped)
        self.addCleanup(setattr, VecDB, "_read", staticmethod(orig))
        _, b, d = self.db.retrieve_one(np.ones(D, np.float32), 40, 10)
        st = VecDB.query_stats(tally)
        self.assertEqual((st["bytes_read"], st["dist_bytes"]), (b, d))


class TestCountersByHand(Base):
    """
    8 rows, two obvious groups, K = 2 centres, T = 2 top centres (one branch per
    centre), no row spilled.  group A (ids 0, 3, 6) ~ e0, group B (1, 2, 4, 5, 7) ~ e1.
    Fixed sizes: meta 5*8 = 40; top 2*256 = 512 (scored: 512 dist bytes); top_norm 8;
    cent_cb and data_cb 4096 each (lookup tables: 4096 dist bytes each).

    Query e0, knob 0, B = min(T, max(16, 0)) = 2 branches:
      branch_off 2*16, cent_codes 2*16, cent_norm 2*4, re-check min(2, 4) = 2 centres
      bytes_read = 40 + 512 + 8 + 32 + 4096 + 32 + 8 + 512 + list_range 16 + 4096
                 + codes 3*16 + ids 3*4 + rows 3*256                          = 10180
      dist_bytes = 512 + 4096 + 32 + 512 + 4096 + 48 + 768                    = 10064
    Same with BRANCH_MIN = 1 (only branch A: 1 centre scored, 1 re-checked):
      bytes_read = 40 + 512 + 8 + 16 + 4096 + 16 + 4 + 256 + 16 + 4096 + 48 + 12 + 768 = 9888
      dist_bytes = 512 + 4096 + 16 + 256 + 4096 + 48 + 768                    = 9792
    Query (e0 + 0.5 e1) normalised, knob 1000: both lists open (d_B / d_A ~ 5.2 < 11)
      bytes_read = 40 + 512 + 8 + 32 + 4096 + 32 + 8 + 512 + 32 + 4096 + 8*16 + 8*4 + 8*256 = 11576
      dist_bytes = 512 + 4096 + 32 + 512 + 4096 + 128 + 2048                 = 11424
    Same with R forced to 2 (pool 4 entries: 4 ids, 2 rows):
      bytes_read = 11576 - 8*4 - 8*256 + 4*4 + 2*256 = 10024
      dist_bytes = 11424 - 8*256 + 2*256             = 9888
    """

    def setUp(self):
        super().setUp()
        e = np.eye(D)
        rows = [unit((e[0] if i in (0, 3, 6) else e[1]) + 0.01 * (i + 1) * e[2 + i]) for i in range(8)]
        write_db(self.db_path, rows)
        os.environ["VECDB_K"] = "2"
        self.db = VecDB(self.db_path, new_db=True)

    def test_no_spill_in_this_example(self):
        ids = np.fromfile(os.path.join(self.db.index_path, "ids.i32"), np.int32)
        self.assertEqual(len(ids), 8)

    def test_counters_one_list(self):
        res, b, d = self.db.retrieve_one(np.eye(D)[0].astype(np.float32), 0, 10)
        self.assertEqual(sorted(res), [0, 3, 6])
        self.assertEqual(b, 10180)
        self.assertEqual(d, 10064)

    def test_counters_one_branch(self):
        self.patch(BRANCH_MIN=1)
        res, b, d = self.db.retrieve_one(np.eye(D)[0].astype(np.float32), 0, 10)
        self.assertEqual(sorted(res), [0, 3, 6])
        self.assertEqual(b, 9888)
        self.assertEqual(d, 9792)

    def test_counters_both_lists(self):
        q = unit(np.eye(D)[0] + 0.5 * np.eye(D)[1]).astype(np.float32)
        res, b, d = self.db.retrieve_one(q, 1000, 10)
        self.assertEqual(len(res), 8)
        self.assertEqual(sorted(res[:3]), [0, 3, 6])
        self.assertEqual(b, 11576)
        self.assertEqual(d, 11424)

    def test_counters_rerank_limited(self):
        self.patch(RERANK_MIN=2, RERANK_FRAC=0.0)
        q = unit(np.eye(D)[0] + 0.5 * np.eye(D)[1]).astype(np.float32)
        res, b, d = self.db.retrieve_one(q, 1000, 10)
        self.assertEqual(len(res), 2)
        self.assertEqual(b, 10024)
        self.assertEqual(d, 9888)

    def test_query_is_normalized(self):
        a = self.db.retrieve_one(np.eye(D)[0].astype(np.float32), 1000, 10)
        b = self.db.retrieve_one(7.5 * np.eye(D)[0].astype(np.float32), 1000, 10)
        self.assertEqual(a, b)


class TestTies(Base):
    def test_lower_id_wins_ties(self):
        e = np.eye(D)
        write_db(self.db_path, [e[1], e[0], e[2], e[0], e[3], e[0]])   # ids 1, 3, 5 tie
        os.environ["VECDB_K"] = "1"
        db = VecDB(self.db_path, new_db=True)
        res, _, _ = db.retrieve_one(e[0].astype(np.float32), 0, 3)
        self.assertEqual(res, [1, 3, 5])


class TestBranchRule(unittest.TestCase):
    def test_branches_grow_with_knob(self):
        b = [vec_db.branch_count(k) for k in range(0, 1000, 7)]
        self.assertEqual(b, sorted(b))
        self.assertGreater(b[-1], b[0])


class TestRerankFormula(unittest.TestCase):
    def test_formula(self):
        self.assertEqual(vec_db.rerank_count(0), vec_db.RERANK_MIN)
        big = 10 ** 7
        self.assertEqual(vec_db.rerank_count(big), int(np.ceil(vec_db.RERANK_FRAC * big)))


if __name__ == "__main__":
    unittest.main()
