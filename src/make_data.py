"""
make_data.py -- builds the evaluation data used by eval.py (run once).

For a database file it produces, in --data-dir:
  db_<tag>.dat           (only with --subset N) random N-row subset of the 20M file
  db_<tag>_rowids.npy    row ids of the subset in the 20M file (sorted)
  queries_<tag>[_<set>].npy   the test queries, normalized, float32 (500, 64)
  gt_<tag>[_<set>].npy        (500, 10) int64 exact top-10 ids (dot product, float64,
                              ties -> lower id), computed by brute force in chunks
  gt_scores_<tag>[_<set>].npy (500, 10) float64 exact top-10 similarities
With --set NAME the files get the suffix _NAME (several query sets side by side).

The queries are the held-out test sentences produced by the official
generator (test_1234_500_emb_64.dat): real English sentences that are not rows
of the database, embedded with the same model.

Usage
  python src/make_data.py --subset 1000000            # 1M random subset, tag "1M"
  python src/make_data.py --tag 20M                   # full 20M file, tag "20M"
  python src/make_data.py --tag 20M --set B --queries test_5_500_emb_64.dat
"""

import argparse
import os
import time

import numpy as np

DIM = 64
ROW_BYTES = DIM * 4
FULL_DB = "OpenSubtitles_en_20M_emb_64.dat"
TEST_QUERIES = "test_1234_500_emb_64.dat"


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def make_subset(full_db, n, out_path, ids_path, seed=0, chunk=1_000_000):
    total = os.path.getsize(full_db) // ROW_BYTES
    rng = np.random.default_rng(seed)
    ids = np.sort(rng.choice(total, n, replace=False)).astype(np.int64)
    src = np.memmap(full_db, dtype=np.float32, mode="r", shape=(total, DIM))
    dst = np.memmap(out_path, dtype=np.float32, mode="w+", shape=(n, DIM))
    for s in range(0, n, chunk):
        dst[s:s + chunk] = src[ids[s:s + chunk]]
    dst.flush()
    del dst
    np.save(ids_path, ids)


def ground_truth(db_path, queries, top_k=10, chunk=100_000):
    """Exact top-k by dot product in float64; ties -> lower id."""
    n_db = os.path.getsize(db_path) // ROW_BYTES
    db = np.memmap(db_path, dtype=np.float32, mode="r", shape=(n_db, DIM))
    q = np.asarray(queries, dtype=np.float64)
    nq = q.shape[0]
    best_s = np.full((nq, top_k), -np.inf)
    best_i = np.full((nq, top_k), -1, dtype=np.int64)
    rows_idx = np.arange(nq)[:, None]
    for s in range(0, n_db, chunk):
        x = np.asarray(db[s:s + chunk], dtype=np.float64)
        sc = q @ x.T
        k = min(top_k, sc.shape[1])
        part = np.argpartition(-sc, k - 1, axis=1)[:, :k]
        all_s = np.concatenate([best_s, sc[rows_idx, part]], axis=1)
        all_i = np.concatenate([best_i, part + s], axis=1)
        # sort by (-score, id) per row
        new_s = np.empty_like(best_s)
        new_i = np.empty_like(best_i)
        for r in range(nq):
            o = np.lexsort((all_i[r], -all_s[r]))[:top_k]
            new_s[r] = all_s[r, o]
            new_i[r] = all_i[r, o]
        best_s, best_i = new_s, new_i
    return best_i, best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-db", default=FULL_DB)
    ap.add_argument("--subset", type=int, default=0, help="rows in random subset (0 = use full db)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--queries", default=TEST_QUERIES)
    ap.add_argument("--set", default="", help="query-set name; adds _<set> to the output files")
    args = ap.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)

    if args.subset:
        tag = args.tag or f"{args.subset // 1_000_000}M"
        db_path = os.path.join(args.data_dir, f"db_{tag}.dat")
        if not os.path.exists(db_path):
            t = time.time()
            make_subset(args.full_db, args.subset, db_path,
                        os.path.join(args.data_dir, f"db_{tag}_rowids.npy"))
            print(f"subset written: {db_path} ({time.time() - t:.1f}s)")
    else:
        tag = args.tag or "20M"
        db_path = args.full_db

    n_q = os.path.getsize(args.queries) // ROW_BYTES
    queries = normalize(np.fromfile(args.queries, dtype=np.float32).reshape(n_q, DIM))

    t = time.time()
    gt_i, gt_s = ground_truth(db_path, queries)
    n_db = os.path.getsize(db_path) // ROW_BYTES
    print(f"ground truth for {n_q} queries over {n_db:,} rows: {time.time() - t:.1f}s")
    suffix = f"_{args.set}" if args.set else ""
    np.save(os.path.join(args.data_dir, f"queries_{tag}{suffix}.npy"), queries)
    np.save(os.path.join(args.data_dir, f"gt_{tag}{suffix}.npy"), gt_i)
    np.save(os.path.join(args.data_dir, f"gt_scores_{tag}{suffix}.npy"), gt_s)
    print(f"top1 sim mean={gt_s[:, 0].mean():.3f}  top10 sim mean={gt_s[:, 9].mean():.3f}")


if __name__ == "__main__":
    main()
