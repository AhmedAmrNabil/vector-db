"""Methods without an index: brute force, the skip-scan from vec_db.py, and flat scans of
SimHash bits and PCA-16 vectors followed by an exact re-rank."""

import numpy as np
import matplotlib.pyplot as plt
from utils import *
from index import ground_truth

RERANKS = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]


def flat_scan(name, encode, encode_q, code_bytes, Qs, gt):
    """Score every row with a cheap code, keep the best few thousand, re-rank them exactly."""
    mm = db_memmap()
    top = max(RERANKS)
    best_s = np.full((len(Qs), top), -np.inf, np.float32)
    best_i = np.full((len(Qs), top), -1, np.int64)
    qe = encode_q(Qs)
    with timer(f"flat scan {name}"):
        for a in range(0, N, 1_000_000):
            sc = qe @ encode(np.array(mm[a : a + 1_000_000])).T
            p = np.argpartition(-sc, top, 1)[:, :top]
            s2 = np.concatenate([best_s, np.take_along_axis(sc, p, 1)], 1)
            i2 = np.concatenate([best_i, p + a], 1)
            o = np.argpartition(-s2, top, 1)[:, :top]
            best_s, best_i = np.take_along_axis(s2, o, 1), np.take_along_axis(i2, o, 1)
    best_i = np.take_along_axis(best_i, np.argsort(-best_s, 1), 1)
    rows = []
    for R in RERANKS:
        rec = []
        for qi in range(len(Qs)):
            c = np.sort(best_i[qi, :R])
            ex = np.array(mm[c]) @ Qs[qi]
            rec.append(
                len(set(gt[qi]) & set(c[np.lexsort((c, -ex))[:10]].tolist())) / 10
            )
        rows.append(
            dict(
                method=name,
                R=R,
                recall=float(np.mean(rec)),
                cost=N * code_bytes * UNIT + R * RERANK,
            )
        )
    return rows


def compute():
    Qs = load_queries()
    gt = ground_truth()[0][:, :10]
    rows = [dict(method="brute force", recall=1.0, cost=BRUTE_FORCE_COST)]
    for skip in (1, 3, 7, 15, 31, 63):
        # the skip-scan only ever sees rows whose id is a multiple of skip + 1
        rec = float(np.mean([(g % (skip + 1) == 0).sum() / 10 for g in gt]))
        n = N // (skip + 1)
        rows.append(
            dict(method="skip-scan", skip=skip, recall=rec, cost=n * ROW_BYTES * UNIT)
        )

    rng = np.random.default_rng(0)
    P = np.linalg.qr(rng.standard_normal((DIM, DIM)))[0].astype(
        np.float32
    )  # 64 random planes
    sample = np.array(db_memmap()[np.sort(rng.choice(N, 500_000, replace=False))])
    mu = sample.mean(0)
    _, V = np.linalg.eigh(np.cov((sample - mu).T))
    V = V[:, ::-1][:, :16].astype(np.float32)
    rows += flat_scan(
        "SimHash 64 bits", lambda x: np.sign(x @ P), lambda q: q @ P, 8, Qs, gt
    )
    rows += flat_scan(
        "PCA 16 dims", lambda x: (x - mu) @ V, lambda q: (q - mu) @ V, 64, Qs, gt
    )
    return rows


rows = cached_json("baselines", compute)
for m in ("brute force", "skip-scan", "SimHash 64 bits", "PCA 16 dims"):
    rr = [r for r in rows if r["method"] == m]
    report(m, rr)
    print(f"{'':45s} best recall {max(r['recall'] for r in rr):.3f}")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
for m, st in (("skip-scan", "o-"), ("SimHash 64 bits", "s-"), ("PCA 16 dims", "^-")):
    rr = sorted([r for r in rows if r["method"] == m], key=lambda r: r["cost"])
    ax.plot([r["cost"] for r in rr], [r["recall"] for r in rr], st, ms=4, label=m)
ax.plot(BRUTE_FORCE_COST, 1.0, "k*", ms=10, label="brute force")
for t in (TARGETS[0], TARGETS[-1]):
    ax.axhline(t, color="grey", ls="--", lw=0.7)
ax.set_xscale("log")
ax.set_xlabel("cost per query")
ax.set_ylabel("recall@10")
ax.legend()
save_fig(fig, "02_baselines")
