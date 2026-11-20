"""Cold-cache timing without root.

Before EVERY query, every file of the index and the database file is evicted from the
OS page cache with posix_fadvise(POSIX_FADV_DONTNEED) (allowed for any file the user
can open; it drops the file's clean cached pages). The query then has to read
everything it touches from the SSD. Pages still mapped by another process are not
dropped, so run this when nothing else uses the index.

usage: cold_time.py <worktree> <db> <index> <tag> <qset> <knob> <nq>
"""
import os
import sys
import time

import numpy as np

wt, db_path, idx, tag, qset, knob, nq = sys.argv[1:8]
knob, nq = int(knob), int(nq)
sys.path.insert(0, os.path.join(wt, "src"))
from vec_db import VecDB  # noqa: E402

D = os.environ.get("VECDB_DATA", "data")
files = [os.path.join(idx, f) for f in os.listdir(idx)] + [db_path]


def evict():
    for p in files:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


db = VecDB(db_path, index_file_path=idx, new_db=False)
Q = np.load(os.path.join(D, f"queries_{tag}_{qset}.npy"))[:nq]
cold, warm = [], []
for q in Q:
    evict()
    t = time.perf_counter()
    db.retrieve_one(q, knob, 10)
    cold.append(time.perf_counter() - t)
    t = time.perf_counter()
    db.retrieve_one(q, knob, 10)          # same query again, now warm
    warm.append(time.perf_counter() - t)
cold, warm = 1000 * np.array(cold), 1000 * np.array(warm)
print(f"knob {knob}, {nq} queries, set {qset}: cold mean {cold.mean():.0f} ms, median {np.median(cold):.0f}, "
      f"max {cold.max():.0f} | warm (repeat) mean {warm.mean():.0f} ms, max {warm.max():.0f}")
