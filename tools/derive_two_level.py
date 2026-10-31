"""Derive a Two-level Spilled IVF-PQ16 index from a Spilled IVF-PQ16 index of the same
database, without re-encoding: codes.u8 and ids.i32 are hard-linked (identical bytes),
and the small files are written by the same write_two_level() that _build_index uses.
usage: derive_two_level.py <worktree> <spilled_idx> <out_idx> [T]"""
import os
import sys
import time

import numpy as np

wt, src, out = sys.argv[1:4]
T = int(sys.argv[4]) if len(sys.argv) > 4 else None
sys.path.insert(0, os.path.join(wt, "src"))
import vec_db as V  # noqa: E402

f = lambda n: os.path.join(src, n)
t0 = time.time()
K, M, KSUB, E = (int(v) for v in np.fromfile(f("meta.i64"), np.int64))
ds = 64 // M
C = np.fromfile(f("centroids.f32"), np.float32).reshape(K, 64)
cent_cb = np.fromfile(f("cent_cb.f32"), np.float32).reshape(M, KSUB, ds)
cent_codes = np.fromfile(f("cent_codes.u8"), np.uint8).reshape(K, M // 2)
offsets = np.fromfile(f("offsets.i64"), np.int64)
data_cb = np.fromfile(f("data_cb.f32"), np.float32).reshape(M, KSUB, ds)
os.makedirs(out, exist_ok=True)
for name in ("codes.u8", "ids.i32"):
    dst = os.path.join(out, name)
    if os.path.exists(dst):
        os.remove(dst)
    os.link(f(name), dst)
V.write_two_level(out, C, cent_cb, cent_codes, offsets, data_cb, E, t=T)
print(f"derived {out} from {src} (T={T or V.TOP_T}) in {time.time() - t0:.1f}s")
