"""Offline rank grid for Two-level Spilled IVF-PQ16 (analysis only).

Same output as spill_grid.py (rule "code" only), for a given branch rule
B(knob) = min(T, max(BMIN, ceil(knob * BPK))) (env BMIN, BPK; default: the
constants in src/vec_db.py). Routing, ADC and ranking use the functions of
src/vec_db.py, so recall and cost equal what retrieve_one does.
Also stores, per query and knob, B (branches opened) and nf (centres scored).

usage: two_grid.py <worktree> <index> <tag> <qset> <out.npz> [start:end]
"""
import math
import os
import sys
import time

import numpy as np

wt, idx, tag, qset, out = sys.argv[1:6]
QR = sys.argv[6] if len(sys.argv) > 6 else None
sys.path.insert(0, os.path.join(wt, "src"))
import vec_db as V  # noqa: E402

BMIN = int(os.environ.get("BMIN", V.BRANCH_MIN))
BPK = float(os.environ.get("BPK", V.BRANCH_PER_KNOB))
D = os.environ.get("VECDB_DATA", "data")
EPS_MAX = int(os.environ.get("EPS_MAX", "200"))
LMAX = 6000
BIG = 10 ** 9
f = lambda n: os.path.join(idx, n)
T, K, M, KSUB, E = (int(v) for v in np.fromfile(f("meta.i64"), np.int64))
ds = 64 // M
top = np.fromfile(f("top.f32"), np.float32).reshape(T, 64)
tn = np.fromfile(f("top_norm.f32"), np.float32)
boff = np.fromfile(f("branch_off.i64"), np.int64)
ccb = np.fromfile(f("cent_cb.f32"), np.float32).reshape(M, KSUB, ds)
ccodes = np.fromfile(f("cent_codes.u8"), np.uint8).reshape(K, M // 2)
cn2 = np.fromfile(f("cent_norm.f32"), np.float32)
C = np.fromfile(f("centroids.f32"), np.float32).reshape(K, 64)
lr = np.fromfile(f("list_range.i64"), np.int64).reshape(K, 2)
dcb = np.fromfile(f("data_cb.f32"), np.float32).reshape(M, KSUB, ds)
codes = np.memmap(f("codes.u8"), np.uint8, "r", shape=(E, M // 2))
ids = np.memmap(f("ids.i32"), np.int32, "r", shape=(E,))
Q = np.load(os.path.join(D, f"queries_{tag}_{qset}.npy")).astype(np.float64)
GT = np.load(os.path.join(D, f"gt_{tag}_{qset}.npy"))
q0, q1 = (int(x) for x in QR.split(":")) if QR else (0, len(Q))
Q, GT = Q[q0:q1], GT[q0:q1]
nq = len(Q)
KNOBS = np.arange(EPS_MAX + 1)
B_OF = np.array([min(T, max(BMIN, math.ceil(k * BPK))) for k in KNOBS])

keys = ("p", "rechk", "n", "dist", "rb", "rd", "B", "nf")
res = {k: np.zeros((nq, len(KNOBS)), np.int64) for k in keys}
res["rank"] = np.full((nq, len(KNOBS), 10), BIG, np.int64)
t0 = time.time()
for qi in range(nq):
    q = Q[qi] / np.linalg.norm(Q[qi])
    dt = 1.0 + tn - 2.0 * (top.astype(np.float64) @ q)
    brs = np.argsort(dt, kind="stable")
    table_c = V._byte_table(np.einsum("mkd,md->mk", ccb.astype(np.float64), q.reshape(M, ds)))
    approx_all = cn2 - 2 * V._adc(table_c, ccodes)
    qc_all = C.astype(np.float64) @ q
    ex_all = 1.0 + cn2 - 2.0 * qc_all
    table = V._byte_table(np.einsum("mkd,md->mk", dcb.astype(np.float64), q.reshape(M, ds)))
    list_cache = {}
    route_cache = {}
    rank_cache = {}

    def route(b_n):
        br = brs[:b_n]
        cand = np.concatenate([np.arange(boff[b], boff[b + 1]) for b in br])
        o = np.argsort(approx_all[cand], kind="stable")
        order = cand[o]
        kc = len(order)
        p_max = min(V.P_MAX, kc)
        nchk = min(kc, V.RECHECK_PER_LIST * (p_max + 1))
        ex = ex_all[order[:nchk]]
        taken = np.zeros(nchk, bool)
        seq, dists = [], []
        for i in range(p_max):
            w = min(kc, V.RECHECK_PER_LIST * (i + 1))
            free = np.flatnonzero(~taken[:w])
            if len(free) == 0:
                break
            j = free[np.argmin(ex[:w][free])]
            taken[j] = True
            seq.append(order[j]); dists.append(ex[j])
        return np.array(seq), np.array(dists), kc, p_max

    gts = GT[qi]
    for ki, k in enumerate(KNOBS):
        b_n = int(B_OF[ki])
        if b_n not in route_cache:
            route_cache[b_n] = route(b_n)
        seq, dists, kc, p_max = route_cache[b_n]
        thr = (1.0 + k / 100.0) * dists[0]
        beyond = np.flatnonzero(dists[1:] > thr)
        p = int(beyond[0] + 1) if len(beyond) else len(seq)
        rechk = min(kc, V.RECHECK_PER_LIST * (p + 1)) if p < p_max else min(kc, V.RECHECK_PER_LIST * p_max)
        key = (b_n, p)
        if key not in rank_cache:
            lists = seq[:p]
            for c in lists:
                if c not in list_cache:
                    a, b = lr[c]
                    list_cache[c] = (V._adc(table, np.asarray(codes[a:b])) + np.float32(qc_all[c]),
                                     np.arange(a, b), np.asarray(ids[a:b]).astype(np.int64))
            sc = np.concatenate([list_cache[c][0] for c in lists])
            pos = np.concatenate([list_cache[c][1] for c in lists])
            eid = np.concatenate([list_cache[c][2] for c in lists])
            n = len(sc)
            L = min(n, 2 * LMAX)
            top_i = np.argpartition(-sc, L - 1)[:L] if L < n else np.arange(n)
            top_i = top_i[np.lexsort((pos[top_i], -sc[top_i]))]
            _, first = np.unique(eid[top_i], return_index=True)
            ds_ = eid[top_i][np.sort(first)]
            where = {int(v): i for i, v in enumerate(ds_[:LMAX])}
            rk = np.array([where.get(int(g), BIG) for g in gts])
            ndist = len(np.unique(eid)) if n < 2 * LMAX else BIG
            rank_cache[key] = (rk, n, ndist)
        rk, n, ndist = rank_cache[key]
        b_real = min(T, b_n)
        nf = int(sum(boff[b + 1] - boff[b] for b in brs[:b_real]))
        res["p"][qi, ki], res["rechk"][qi, ki], res["n"][qi, ki], res["dist"][qi, ki] = p, rechk, n, ndist
        res["B"][qi, ki], res["nf"][qi, ki] = b_real, nf
        res["rank"][qi, ki] = rk
        # routing + small files, as retrieve_one reads them
        res["rb"][qi, ki] = (40 + 256 * T + 4 * T + 16 * b_real + 4096 + 16 * nf + 4 * nf
                             + 256 * rechk + 16 * p)
        res["rd"][qi, ki] = 256 * T + 4096 + 16 * nf + 256 * rechk
    if qi % 50 == 49:
        print(f"{qi + 1}/{nq}  {time.time() - t0:.0f}s", flush=True)
np.savez_compressed(out, K=K, M=M, E=E, T=T, knobs=KNOBS, qrange=np.array([q0, q1]),
                    bmin=BMIN, bpk=BPK, **{f"code_{k}": v for k, v in res.items()})
print("saved", out, f"{time.time() - t0:.0f}s")
