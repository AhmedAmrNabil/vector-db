"""Offline rank grid for Spilled IVF-PQ16 (analysis only; never used by retrieval).

For every query and every knob value eps_pct in 0..EPS_MAX it records what
retrieve_one would do (same routing rule, same ADC arithmetic, imported from
src/vec_db.py):
  p      lists opened, rechk  centres re-checked, n  entries scanned,
  dist   distinct rows among the n entries (only needed when n is small),
  rank   0-based position of each true neighbour among the distinct rows sorted
         by their best ADC score (BIG if not in the opened lists or beyond LMAX).
With that, recall and cost for ANY re-rank rule R(n) are exact (tools/spill_pick.py).

It also records the same quantities under the trial log's original opening rule
("count": p = number of the first 320 routed lists within (1+eps)*d1, charged 4p
re-checks), for the reproduction check.

usage: spill_grid.py <worktree> <index> <tag> <qset> <out.npz> [start:end]
"""
import os
import sys
import time

import numpy as np

wt, idx, tag, qset, out = sys.argv[1:6]
QR = sys.argv[6] if len(sys.argv) > 6 else None
sys.path.insert(0, os.path.join(wt, "src"))
import vec_db as V  # noqa: E402

D = os.environ.get("VECDB_DATA", "data")
EPS_MAX = int(os.environ.get("EPS_MAX", "200"))
LMAX = 6000
BIG = 10 ** 9
f = lambda n: os.path.join(idx, n)
K, M, KSUB, E = (int(v) for v in np.fromfile(f("meta.i64"), np.int64))
ds = 64 // M
cn2 = np.fromfile(f("cent_norm.f32"), np.float32)
ccb = np.fromfile(f("cent_cb.f32"), np.float32).reshape(M, KSUB, ds)
ccodes = np.fromfile(f("cent_codes.u8"), np.uint8).reshape(K, M // 2)
C = np.fromfile(f("centroids.f32"), np.float32).reshape(K, 64)
offs = np.fromfile(f("offsets.i64"), np.int64)
dcb = np.fromfile(f("data_cb.f32"), np.float32).reshape(M, KSUB, ds)
codes = np.memmap(f("codes.u8"), np.uint8, "r", shape=(E, M // 2))
ids = np.memmap(f("ids.i32"), np.int32, "r", shape=(E,))
Q = np.load(os.path.join(D, f"queries_{tag}_{qset}.npy")).astype(np.float64)
GT = np.load(os.path.join(D, f"gt_{tag}_{qset}.npy"))
q0, q1 = (int(x) for x in QR.split(":")) if QR else (0, len(Q))
Q, GT = Q[q0:q1], GT[q0:q1]
nq = len(Q)
P_MAX = min(V.P_MAX, K)
KNOBS = np.arange(EPS_MAX + 1)
RULES = ("code", "count")


def route_full(q):
    """The routing sequence up to P_MAX lists, exactly as _route builds it, ignoring eps:
    returns opened lists, their exact distance, their q.c, and how many centres had
    to be re-checked to choose each one."""
    lut = np.einsum("mkd,md->mk", ccb.astype(np.float64), q.reshape(M, ds))
    approx = cn2 - 2 * V._adc(V._byte_table(lut), ccodes)
    order = np.argsort(approx, kind="stable")
    nchk = min(K, V.RECHECK_PER_LIST * (P_MAX + 1))
    qc = C[order[:nchk]].astype(np.float64) @ q
    ex = 1.0 + cn2[order[:nchk]] - 2.0 * qc
    taken = np.zeros(nchk, bool)
    opened, dists, qcs = [], [], []
    for i in range(P_MAX):
        w = min(K, V.RECHECK_PER_LIST * (i + 1))
        free = np.flatnonzero(~taken[:w])
        if len(free) == 0:
            break
        j = free[np.argmin(ex[:w][free])]
        taken[j] = True
        opened.append(order[j]); dists.append(ex[j]); qcs.append(qc[j])
    # the distance of the candidate that would be chosen after the last one (for the stop test)
    return np.array(opened), np.array(dists), np.array(qcs)


res = {r: {k: np.zeros((nq, len(KNOBS)), np.int64) for k in ("p", "rechk", "n", "dist")} for r in RULES}
for r in RULES:
    res[r]["rank"] = np.full((nq, len(KNOBS), 10), BIG, np.int64)
t0 = time.time()
for qi in range(nq):
    q = Q[qi] / np.linalg.norm(Q[qi])
    lists, dists, qcs = route_full(q)
    d1 = dists[0]
    eps = KNOBS / 100.0
    # rule "code": stop at the first list beyond the threshold (it was re-checked: 4(p+1))
    beyond = dists[None, 1:] > ((1.0 + eps)[:, None] * d1)
    first_beyond = np.where(beyond.any(1), beyond.argmax(1) + 1, len(lists))
    p_code = first_beyond
    rechk_code = np.where(p_code < P_MAX, np.minimum(K, V.RECHECK_PER_LIST * (p_code + 1)),
                          np.minimum(K, V.RECHECK_PER_LIST * P_MAX))
    # rule "count": number of routed lists within the threshold, charged 4p
    p_count = np.maximum(1, (dists[None, :] <= ((1.0 + eps)[:, None] * d1)).sum(1))
    rechk_count = np.minimum(K, V.RECHECK_PER_LIST * p_count)
    # scores of the entries of the routed lists, in routing order
    lut = np.einsum("mkd,md->mk", dcb.astype(np.float64), q.reshape(M, ds))
    table = V._byte_table(lut)
    sizes = offs[lists + 1] - offs[lists]
    cum = np.concatenate([[0], np.cumsum(sizes)])
    pmax_needed = int(max(p_code.max(), p_count.max()))
    sc = np.concatenate([V._adc(table, np.asarray(codes[offs[c]:offs[c + 1]])) + np.float32(qc)
                         for c, qc in zip(lists[:pmax_needed], qcs[:pmax_needed])])
    pos = np.concatenate([np.arange(offs[c], offs[c + 1]) for c in lists[:pmax_needed]])
    eid = np.asarray(ids[pos]).astype(np.int64)
    gts = GT[qi]
    cache = {}
    for rule, pp, rc in (("code", p_code, rechk_code), ("count", p_count, rechk_count)):
        for ki, p in enumerate(pp):
            p = int(p)
            n = int(cum[p])
            if p not in cache:
                s, e = sc[:n], eid[:n]
                L = min(n, 2 * LMAX)
                top = np.argpartition(-s, L - 1)[:L] if L < n else np.arange(n)
                top = top[np.lexsort((pos[:n][top], -s[top]))]
                u, first = np.unique(e[top], return_index=True)
                distinct_sorted = e[top][np.sort(first)]
                where = {int(v): i for i, v in enumerate(distinct_sorted[:LMAX])}
                rk = np.array([where.get(int(g), BIG) for g in gts])
                ndist = len(np.unique(e)) if n < 2 * LMAX else BIG
                cache[p] = (rk, ndist)
            rk, ndist = cache[p]
            R_ = res[rule]
            R_["p"][qi, ki], R_["rechk"][qi, ki], R_["n"][qi, ki], R_["dist"][qi, ki] = p, rc[ki], n, ndist
            R_["rank"][qi, ki] = rk
    if qi % 50 == 49:
        print(f"{qi + 1}/{nq}  {time.time() - t0:.0f}s", flush=True)
np.savez_compressed(out, K=K, M=M, E=E, knobs=KNOBS, qrange=np.array([q0, q1]),
                    **{f"{r}_{k}": v for r in RULES for k, v in res[r].items()})
print("saved", out, f"{time.time() - t0:.0f}s")
