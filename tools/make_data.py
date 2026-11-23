"""Normalized queries and exact top-10 ids for one query set, saved in data/.

    python tools/make_data.py --set 1234 --queries test_1234_500_emb_64.dat
"""

import argparse
import os
import time

import numpy as np

DIM = 64
ROW_BYTES = DIM * 4


def ground_truth(db_path, queries, top_k=10, chunk=100_000):
    n_db = os.path.getsize(db_path) // ROW_BYTES
    db = np.memmap(db_path, dtype=np.float32, mode="r", shape=(n_db, DIM))
    q = np.asarray(queries, dtype=np.float64)
    nq = len(q)
    best_s = np.full((nq, top_k), -np.inf)
    best_i = np.full((nq, top_k), -1, dtype=np.int64)
    for s in range(0, n_db, chunk):
        scores = q @ np.asarray(db[s:s + chunk], dtype=np.float64).T
        k = min(top_k, scores.shape[1])
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        all_s = np.concatenate([best_s, np.take_along_axis(scores, part, 1)], axis=1)
        all_i = np.concatenate([best_i, part + s], axis=1)
        for r in range(nq):
            order = np.lexsort((all_i[r], -all_s[r]))[:top_k]     # by score, then lower id
            best_s[r], best_i[r] = all_s[r, order], all_i[r, order]
    return best_i, best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="OpenSubtitles_en_20M_emb_64.dat")
    ap.add_argument("--queries", required=True, help="query file from the official generator")
    ap.add_argument("--set", required=True, help="name of the query set, used in the file names")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)

    queries = np.fromfile(args.queries, dtype=np.float32).reshape(-1, DIM).astype(np.float64)
    queries = (queries / np.linalg.norm(queries, axis=1, keepdims=True)).astype(np.float32)
    t = time.time()
    gt_ids, gt_scores = ground_truth(args.db, queries)
    print(f"ground truth for {len(queries)} queries: {time.time() - t:.1f}s, "
          f"mean top-1 similarity {gt_scores[:, 0].mean():.3f}")
    np.save(os.path.join(args.data_dir, f"queries_{args.set}.npy"), queries)
    np.save(os.path.join(args.data_dir, f"gt_{args.set}.npy"), gt_ids)


if __name__ == "__main__":
    main()
