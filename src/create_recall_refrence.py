import numpy as np
from vec_db import DIMENSION, ROW_BYTES
import os

DB_PATH = "OpenSubtitles_en_20M_emb_64.dat"
Q_PATH = "test_1234_500_emb_64.dat"
OUT_PATH = "truth_top10.npy"
TOP_K = 10
CHUNK = 50_000

n_rows = os.path.getsize(DB_PATH) // ROW_BYTES
n_q = os.path.getsize(Q_PATH) // ROW_BYTES

queries = (
    np.fromfile(Q_PATH, dtype=np.float32).reshape(n_q, DIMENSION).astype(np.float64)
)

db = np.memmap(DB_PATH, dtype=np.float32, mode="r", shape=(n_rows, DIMENSION))

best_scores = np.full((n_q, TOP_K), -np.inf)
best_ids = np.full((n_q, TOP_K), -1, dtype=np.int64)

for start in range(0, n_rows, CHUNK):
    # chunck here will be 2d array of size (CHUNCK,64)
    chunk = np.asarray(db[start : start + CHUNK], dtype=np.float64)  # (c, 64)
    # scores = (500,64) @ (64,CHUNCK) = (500,chunck)
    # so now scores[0] returns the scores of n = chunck vectors related to the first vector
    # scors[1] for the second vector, ...
    scores = queries @ chunk.T  # (500, c)

    k = min(TOP_K, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[
        :, :k
    ]  # top-k per query in this chunk
    part_scores = np.take_along_axis(scores, part, axis=1)
    part_ids = part + start

    # merge with running best
    all_scores = np.concatenate([best_scores, part_scores], axis=1)
    all_ids = np.concatenate([best_ids, part_ids], axis=1)
    order = np.argsort(-all_scores, axis=1, kind="stable")[:, :TOP_K]
    best_scores = np.take_along_axis(all_scores, order, axis=1)
    best_ids = np.take_along_axis(all_ids, order, axis=1)

np.save(OUT_PATH, best_ids.astype(np.int32))  # shape (500, 10)
