"""Before building anything for the scan, measure the best it could do at each target.
(1) Duplicates (RAIRS 'SEIL' layout): how many scanned entries are copies of a vector whose other
    list was already scanned, and how big a per-list table of partner lists would be.
(2) Slices (TRIM, relaxed CLIP): sort each list by the entry's distance to the centre. Do the true
    answers sit in a narrow part of that order? If they do, a query could read only a slice.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from utils import *
from index import ground_truth, centroids, assignments, rair, build_lists
from search import make_router

K = 16384
PLAN = dict(zip(TARGETS, [0.10, 0.15, 0.22, 0.27, 0.40, 0.50, 0.62]))
NQS = min(NQ, 200)


def compute():
    X = load_db()
    Cn = centroids(K)
    cn2 = (Cn * Cn).sum(1)
    e_id, e_cl, offs = build_lists(K, "rair")
    own = np.asarray(assignments(K)[0][:, 0])
    sec = rair(K)[0]
    other = np.where(
        e_cl == own[e_id], sec[e_id], own[e_id]
    )  # the other list of each entry, -1 if none
    # per-list partner table: one row per distinct partner list
    pairs = np.unique(e_cl[other >= 0].astype(np.int64) * K + other[other >= 0])
    partners = np.bincount(pairs // K, minlength=K)
    print(
        f"  partners per list: mean {partners.mean():.0f}, max {partners.max()}",
        flush=True,
    )
    # distance of each entry to its centre, as a rank inside its list (0 = closest)
    d2 = 1 + cn2[e_cl] - 2 * ((X[e_id] * Cn[e_cl]).sum(1))
    rank = np.empty(len(e_id), np.float32)
    for c in range(K):
        a, b = offs[c], offs[c + 1]
        rank[a:b] = np.argsort(np.argsort(d2[a:b])) / max(b - a - 1, 1)
    entry_of = {}
    router = make_router("pM32r8n1", Cn)
    Qs, gt = load_queries()[:NQS], ground_truth()[0][:NQS, :10]
    out = {str(t): dict(dup=[], table=[], ranks=[]) for t in TARGETS}
    for q, truth in zip(Qs, gt):
        order = router(q, 320)
        dq = 1 + cn2[order] - 2 * (Cn[order] @ q)
        pos = np.full(K, 10**6)
        pos[order] = np.arange(len(order))
        for t in TARGETS:
            p = int((dq <= (1 + PLAN[t]) * dq[0]).sum())
            ent = np.concatenate([np.arange(offs[c], offs[c + 1]) for c in order[:p]])
            mine, oth = pos[e_cl[ent]], other[ent]
            dup = (oth >= 0) & (pos[np.maximum(oth, 0)] < mine)
            hits = ent[np.isin(e_id[ent], truth)]
            r = out[str(t)]
            r["dup"].append(float(dup.mean()))
            r["table"].append(float(partners[order[:p]].sum()))
            r["ranks"] += rank[hits].tolist()
    res = {}
    for t, r in out.items():
        rk = np.array(r["ranks"])
        res[t] = dict(
            dup=float(np.mean(r["dup"])),
            table_rows=float(np.mean(r["table"])),
            q=[float(x) for x in np.quantile(rk, [0.05, 0.25, 0.5, 0.75, 0.95])],
            hist=np.histogram(rk, 20, (0, 1))[0].tolist(),
        )
    return res


res = cached_json("scan_bestcase", compute)
print("target  duplicates  points saved  answer rank in its list: 5% 25% 50% 75% 95%")
for t, r in res.items():
    print(
        f"{t:6s}  {100 * r['dup']:6.1f}%    {-10 * np.log10(1 - r['dup']):5.2f}       {[round(x, 2) for x in r['q']]}   "
        f"table rows {r['table_rows']:.0f}"
    )
fig, ax = plt.subplots(figsize=(5.5, 3.2))
for t in ("0.75", "0.95"):
    h = np.array(res[t]["hist"], float)
    ax.plot(
        (np.arange(20) + 0.5) / 20, h / h.sum(), marker="o", ms=3, label=f"target {t}"
    )
ax.axhline(0.05, color="k", lw=0.8, ls="--", label="no pattern")
ax.set_xlabel("place in the list, 0 = closest to the centre")
ax.set_ylabel("share of true answers")
ax.legend()
save_fig(fig, "explore_07_answer_rank")
