"""Gate for a two-stage scan code: before encoding 31M entries, measure how deep the true answers
sit when the scanned entries are ranked by a cheap first-stage code.

For each query the nearest p lists are opened (exact routing). Every scanned entry is ranked by
  full     the 16-byte anisotropic 4-bit PQ of the final design
  pre6/8   its first 6 or 8 bytes (what 15_prefix_scan.py uses; covers only the first 24/32 dims)
  A4       4-bit PQ with 8 pieces of 8 dims (4 bytes, covers all 64 dims), codebook 4 KB
  A8       4-bit PQ with 16 pieces of 4 dims (8 bytes, covers all 64 dims), codebook 4 KB
and we record the rank (as a share of the scanned entries) of each true top-10 answer that is in
the opened lists. A first stage is good if it keeps nearly all of them in a small top share g:
then only g of the entries need their second part read.
Codes A4/A8 are trained on 200k residuals and computed only for the entries the queries scan.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from utils import *
from index import ground_truth, centroids, build_lists
from codes import get_code, kmeans

K = 16384
PS = (20, 60, 150)
GS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3)
NQS = min(NQ, 200)


def train_pq(R, M):
    ds = DIM // M
    return np.stack([kmeans(R[:, m * ds:(m + 1) * ds], 16, 15, seed=m) for m in range(M)])


def encode(cb, r):
    M, _, ds = cb.shape
    out = np.empty((len(r), M), np.uint8)
    for m in range(M):
        c = cb[m]
        out[:, m] = np.argmin((c * c).sum(1)[None] - 2 * r[:, m * ds:(m + 1) * ds] @ c.T, 1)
    return out


def lut_score(cb, codes, q):
    M, _, ds = cb.shape
    lut = np.einsum("mkd,md->mk", cb, q.reshape(M, ds))
    return lut[np.arange(M)[None], codes].sum(1)


def compute():
    X = db_memmap()
    Cn = centroids(K)
    cn2 = (Cn * Cn).sum(1)
    e_id, e_cl, offs = build_lists(K, "rair")
    code = get_code("aniso32x4", K, "rair", X, Cn, e_id, e_cl)
    s = np.sort(np.random.default_rng(2).choice(len(e_id), 200_000, replace=False))
    Rs = np.asarray(X[e_id[s]]) - Cn[e_cl[s]]
    cbs = {"A4": train_pq(Rs, 8), "A8": train_pq(Rs, 16)}
    Qs, gt = load_queries()[:NQS], ground_truth(tag=QSET_TAG)[0][:NQS, :10]
    ranks = {(p, k): [] for p in PS for k in ("full", "pre6", "pre8", "A4", "A8")}
    for qi, q in enumerate(Qs):
        q = q / np.linalg.norm(q)
        order = np.argsort(cn2 - 2 * Cn @ q)[: max(PS)]
        ent_all = np.concatenate([np.arange(offs[c], offs[c + 1]) for c in order])
        own_all = np.repeat(order, offs[order + 1] - offs[order])
        r = np.asarray(X[e_id[ent_all]]) - Cn[e_cl[ent_all]]
        qc = Cn[own_all] @ q
        lut = np.einsum("mkd,md->mk", code.cb, q.reshape(32, 2))
        part = lut[np.arange(32)[None], code.codes[ent_all]]
        cum = np.cumsum(part, 1)
        sc_all = {
            "full": qc + cum[:, 31],
            "pre6": qc + cum[:, 11],
            "pre8": qc + cum[:, 15],
            "A4": qc + lut_score(cbs["A4"], encode(cbs["A4"], r), q),
            "A8": qc + lut_score(cbs["A8"], encode(cbs["A8"], r), q),
        }
        truth = set(gt[qi].tolist())
        sizes = offs[order + 1] - offs[order]
        bnd = np.cumsum(sizes)
        for p in PS:
            n = int(bnd[p - 1])
            ids = e_id[ent_all[:n]]
            is_t = np.isin(ids, list(truth))
            for k, sc in sc_all.items():
                sc = sc[:n]
                rk = np.empty(n)
                rk[np.argsort(-sc, kind="stable")] = np.arange(n) / n
                best = {}
                for i in np.where(is_t)[0]:
                    best[ids[i]] = min(best.get(ids[i], 1.0), rk[i])
                ranks[(p, k)].extend(best.values())
        if qi % 25 == 0:
            print("  query", qi, flush=True)
    return {f"{p}|{k}": v for (p, k), v in ranks.items()}


tag = (f"_q{NQS}" if NQS != 200 else "") + QSET_TAG.replace("_", "_b")
res = cached_json("two_stage_gate" + tag, compute)
print("share of in-list true answers kept in the top g of the scanned entries")
print(f"{'p':>4s} {'code':6s} " + " ".join(f"{g:>6.0%}" for g in GS) + "   median rank")
for p in PS:
    for k in ("full", "pre6", "pre8", "A4", "A8"):
        v = np.array(res[f"{p}|{k}"])
        print(f"{p:4d} {k:6s} " + " ".join(f"{(v <= g).mean():6.3f}" for g in GS) + f"   {np.median(v):.4f}")
