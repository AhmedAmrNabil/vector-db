"""Two ways to scan less, on the lists of the final design with the better router (1-byte norms, 8p).
Slices: store each list sorted by distance to its centre and read only the closest fraction f,
        because true answers sit near the centre (07_scan_bestcase.py). Costs nothing to store.
Prefix: split the codes (the idea of RaBitQ-SSD). Score everything with the first m sub-codes, then
        read the other sub-codes only for the best share g of the entries.
Knob = (eps, f, m, g, R). Run with --queryset 1234 for the second set."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from utils import *
from index import ground_truth, centroids, build_lists
from codes import get_code
from search import make_router

K = 16384
EPS = [
    0.06,
    0.08,
    0.10,
    0.12,
    0.15,
    0.18,
    0.22,
    0.27,
    0.33,
    0.40,
    0.50,
    0.62,
    0.75,
    0.90,
    1.10,
    1.35,
]
FRACS = [1.0] if "--router" in sys.argv else [0.65, 0.8, 0.9, 1.0]
SPLITS = [
    (32, 1.0),
    (24, 0.2),
    (24, 0.3),
    (24, 0.5),
    (16, 0.1),
    (16, 0.15),
    (16, 0.2),
    (16, 0.3),
    (16, 0.4),
    (12, 0.2),
    (12, 0.3),
    (8, 0.3),
]
RS = [30, 50, 75, 100, 150, 200, 300, 500, 750, 1000]
ROUTER = (
    sys.argv[sys.argv.index("--router") + 1] if "--router" in sys.argv else "pM32r8n1"
)


def list_ranks(X, Cn, e_id, e_cl, offs):
    """Place of each entry in its list when sorted by distance to the centre: 0 closest, 1 farthest."""

    def compute():
        cn2 = (Cn * Cn).sum(1)
        d2 = np.empty(len(e_id), np.float32)
        for a in range(0, len(e_id), 2_000_000):
            b = a + 2_000_000
            d2[a:b] = 1 + cn2[e_cl[a:b]] - 2 * (X[e_id[a:b]] * Cn[e_cl[a:b]]).sum(1)
        rank = np.empty(len(e_id), np.float32)
        for c in range(K):
            a, b = offs[c], offs[c + 1]
            rank[a:b] = np.argsort(np.argsort(d2[a:b])) / max(b - a - 1, 1)
        return rank

    return cached_npy("rank_16384_rair", compute)


def compute():
    X = load_db()
    Cn = centroids(K)
    cn2 = (Cn * Cn).sum(1)
    e_id, e_cl, offs = build_lists(K, "rair")
    code = get_code("aniso32x4", K, "rair", X, Cn, e_id, e_cl)
    rank = list_ranks(X, Cn, e_id, e_cl, offs)
    router = make_router(ROUTER, Cn)
    Qs, gt = load_queries()[:NQ], ground_truth(tag=QSET_TAG)[0][:NQ, :10]
    M, ds, bytes_per_sub = code.M, DIM // code.M, code.bytes / code.M
    acc = {}
    for qi, q in enumerate(Qs):
        qcent = Cn @ q
        chosen = router.adaptive(q, EPS, 320)
        opened = np.unique(np.concatenate([c for _, _, c in chosen]))
        sizes_all = offs[opened + 1] - offs[opened]
        ent_all = np.concatenate([np.arange(offs[c], offs[c + 1]) for c in opened])
        owner = np.repeat(opened, sizes_all)
        qc_all = qcent[owner]
        part_all = lut_all = None
        lut = np.einsum("mkd,md->mk", code.cb, q.reshape(M, ds))
        truth = set(gt[qi].tolist())
        part_all = lut[
            np.arange(M)[None], code.codes[ent_all]
        ]  # one column per sub-code
        for e, route_cost, lists in chosen:
            p = len(lists)
            mine = np.isin(owner, lists)
            ent, qc, part = ent_all[mine], qc_all[mine], part_all[mine]
            sums = {m: part[:, :m].sum(1) for m, _ in SPLITS if m < M}
            full = part.sum(1) + qc
            base = route_cost + p * 16 + code.fixed
            for f in FRACS:
                keep = rank[ent] <= f
                n = int(keep.sum())
                idx = np.where(keep)[0]
                for m, g in SPLITS:
                    if m == 32:
                        s, scan = full[idx], n * code.bytes * UNIT
                    else:
                        pre = sums[m][idx] * (M / m) + qc[idx]
                        w = max(1, int(g * n))
                        top = (
                            np.argpartition(-pre, w - 1)[:w] if w < n else np.arange(n)
                        )
                        s = np.full(n, -np.inf, np.float32)
                        s[top] = full[idx[top]]
                        scan = (n * m + w * (M - m)) * bytes_per_sub * UNIT
                    k = min(n, 3 * RS[-1])
                    top = np.argpartition(-s, k - 1)[:k] if k < n else np.arange(n)
                    top = top[np.argsort(-s[top], kind="stable")]
                    top = top[np.isfinite(s[top])]
                    ids = e_id[ent[idx[top]]]
                    _, u = np.unique(ids, return_index=True)
                    cand = ids[np.sort(u)][: RS[-1]]
                    ex = X[cand] @ q
                    for R in RS:
                        c, x = cand[:R], ex[:R]
                        best = c[np.lexsort((c, -x))[:10]]
                        a = acc.setdefault((e, f, m, g, R), [0.0, 0.0, 0.0, 0.0])
                        a[0] += len(truth & set(best.tolist())) / 10
                        a[1] += base + scan + len(c) * RERANK
                        a[2] += n
                        a[3] += p
        if qi % 50 == 0:
            print(f"  query {qi}", flush=True)
    nq = len(Qs)
    return [
        dict(
            nprobe=k[0],
            f=k[1],
            m=k[2],
            g=k[3],
            R=k[4],
            recall=v[0] / nq,
            cost=v[1] / nq,
            scanned=v[2] / nq,
            lists=v[3] / nq,
        )
        for k, v in acc.items()
    ]


tag = (
    ("" if ROUTER == "pM32r8n1" else "_" + ROUTER)
    + (f"_q{NQ}" if NQ != 500 else "")
    + QSET_TAG.replace("_", "_b")
)
rows = cached_json("slice_prefix_paid" + tag, compute)
report("eps and R only", [r for r in rows if r["f"] == 1.0 and r["m"] == 32])
report("+ slices", [r for r in rows if r["m"] == 32])
report("+ prefix codes", [r for r in rows if r["f"] == 1.0])
report("+ both", rows)
for m, g in SPLITS:
    report(
        f"   slices with m={m} g={g}", [r for r in rows if r["m"] == m and r["g"] == g]
    )
for f in FRACS:
    report(f"   f={f} with any split", [r for r in rows if r["f"] == f])
for t, r in zip(TARGETS, best_runs(rows)):
    print(
        t,
        r
        and {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in r.items()
            if k != "scanned"
        },
    )
