"""Bound-based re-ranking (the "minimal re-ranking" idea in BBC, arXiv 2604.01960, built on
RaBitQ's error bounds). The final design re-ranks a fixed R candidates. Here a query reads the
real vectors in the order of their code score and stops as soon as the next candidate cannot
beat the current 10th best even if its code score is off by delta:
        stop at i  when  est[i] + delta < 10th best exact score among the first i
So easy queries read few vectors and hard ones read more. The knob is (eps, delta).
delta is picked on the second query set and tested on the usual one."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from utils import *
from index import ground_truth, centroids, build_lists
from codes import get_code
from search import PQRouter, EPS

K, MAXP, RMAX = 16384, 320, 3000
DELTAS = [
    0.005,
    0.0075,
    0.01,
    0.0125,
    0.015,
    0.0175,
    0.02,
    0.025,
    0.03,
    0.035,
    0.04,
    0.05,
    0.06,
    0.08,
]
RMIN = [10, 20, 30, 50]  # always read at least this many


def stop_index(est, ex, delta, rmin):
    """First i >= rmin where est[i] + delta < 10th best of ex[:i]. est falls and the 10th best
    rises with i, so the condition stays true once true and a binary search finds it."""
    n = len(est)

    def done(i):
        return i >= n or est[i] + delta < np.partition(ex[:i], i - 10)[i - 10]

    lo, hi = max(rmin, 10), n
    if done(lo):
        return lo
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if done(mid):
            hi = mid
        else:
            lo = mid
    return hi


def sweep_bound(X, Qs, gt, Cn, e_id, offs, code, router):
    cn2 = (Cn * Cn).sum(1)
    acc = {}
    for qi in range(len(Qs)):
        q = Qs[qi]
        qcent = Cn @ q
        chosen = router.adaptive(q, EPS, MAXP)
        opened = np.unique(np.concatenate([c for _, _, c in chosen]))
        sizes = offs[opened + 1] - offs[opened]
        ent_all = np.concatenate(
            [np.arange(offs[c], offs[c + 1]) for c in opened[sizes > 0]]
        )
        owner = np.repeat(opened, sizes)
        s_all = code.score(q, qcent[owner], ent_all)
        truth = set(gt[qi])
        for e, route_cost, lists in chosen:
            mine = np.isin(owner, lists)
            s, ent = s_all[mine], ent_all[mine]
            p, n = len(lists), len(s)
            k = min(n, 3 * RMAX)
            top = np.argpartition(-s, k - 1)[:k] if k < n else np.arange(n)
            top = top[np.argsort(-s[top], kind="stable")]
            ids = e_id[ent[top]]
            _, first = np.unique(ids, return_index=True)
            keep = np.sort(first)[:RMAX]
            cand, est = ids[keep], s[top][keep]
            ex = X[cand] @ q
            base = route_cost + p * 16 + n * code.bytes * UNIT + code.fixed
            for rmin in RMIN:
                for d in DELTAS:
                    R = stop_index(est, ex, d, rmin)
                    c, x = cand[:R], ex[:R]
                    best10 = c[np.lexsort((c, -x))[:10]]
                    a = acc.setdefault((e, d, rmin), [0.0, 0.0, 0.0])
                    a[0] += len(truth & set(best10.tolist())) / 10
                    a[1] += base + R * RERANK
                    a[2] += R
    nq = len(Qs)
    return [
        dict(
            nprobe=k[0],
            delta=k[1],
            rmin=k[2],
            recall=v[0] / nq,
            cost=v[1] / nq,
            R=v[2] / nq,
        )
        for k, v in acc.items()
    ]


def compute():
    X = load_db()
    Cn = centroids(K)
    e_id, e_cl, offs = build_lists(K, "rair")
    code = get_code("aniso32x4", K, "rair", X, Cn, e_id, e_cl)
    with timer("sweep bound re-rank"):
        return sweep_bound(
            X,
            load_queries()[:NQ],
            ground_truth(tag=QSET_TAG)[0][:NQ, :10],
            Cn,
            e_id,
            offs,
            code,
            PQRouter(Cn, 32, 4),
        )


tag = (f"_q{NQ}" if NQ != 500 else "") + QSET_TAG.replace("_", "_b")
rows = cached_json("ivf16384_rair_aniso32x4_pq4_bound_paid" + tag, compute)
final = load_result("ivf16384_rair_aniso32x4_pq4_fine_paid" + tag)
report("fixed R (final design)", final)
report("bound re-rank, all deltas", rows)
for d in DELTAS:
    report(f"  delta {d}", [r for r in rows if r["delta"] == d])

if not QSET:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for lab, rr in (("fixed R", final), ("stop by bound", rows)):
        pr = pareto(rr)
        ax.plot(
            [r["cost"] for r in pr],
            [r["recall"] for r in pr],
            marker=".",
            ms=3,
            label=lab,
        )
    ax.set_xscale("log")
    ax.set_ylim(0.7, 1.0)
    ax.set_xlabel("mean cost per query")
    ax.set_ylabel("recall@10")
    ax.legend()
    save_fig(fig, "explore_05_bound_rerank")
