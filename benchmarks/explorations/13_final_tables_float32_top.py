"""Every table the documents need, from the saved runs of ../12_two_level.py, 10_all_paid.py and
12_two_level_grid.py. Also how many entries each query of
the final runs really scans, and the measured peak of the two ways of scoring its worst query.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tracemalloc
import numpy as np
from utils import *
from index import centroids, build_lists
from codes import get_code
from search import TwoLevelRouter, open_lists

P = "ivf16384_rair_aniso32x4_"
SETS = ("", "_b1234", "_b77", "_b2024")
NAMES = {"": "test_5", "_b1234": "test_1234", "_b77": "test_77", "_b2024": "test_2024"}
T = {s: {r["nprobe"]: r for r in load_result("two_level" + s)} for s in SETS}
M = 0.004


def pooled(s1, knob):
    return np.mean([T[s][knob]["recall"] for s in s1]), np.mean(
        [T[s][knob]["cost"] for s in s1]
    )


plan = []
for t in TARGETS:
    ok = [k for k in T[""] if pooled(SETS[:2], k)[0] >= t + M]
    plan.append(min(ok, key=lambda k: pooled(SETS[:2], k)[1]))
print("final knobs", plan)
tab = {}
for t, k in zip(TARGETS, plan):
    r = T[""][k]
    keep = 2 * r["R"]
    scan = r["scanned"] * 16 * UNIT + 4096 * UNIT
    rerank = keep * 4 + r["R"] * (ROW_BYTES + C)
    route = r["cost"] - scan - rerank
    tab[str(t)] = dict(
        knob=k,
        B=r["branches"],
        lists=r["lists"],
        scanned=r["scanned"],
        rechecked=r["rechecked"],
        centres=r["centres_scored"],
        R=r["R"],
        bytes_read=r["bytes_read"],
        dist_bytes=r["dist_bytes"],
        recalls={NAMES[s]: T[s][k]["recall"] for s in SETS},
        costs={NAMES[s]: T[s][k]["cost"] for s in SETS},
        cost_norms=r["cost_norms"],
        route=100 * route / r["cost"],
        scan=100 * scan / r["cost"],
        rerank=100 * rerank / r["cost"],
    )
    print(
        t,
        k,
        {n: round(v, 4) for n, v in tab[str(t)]["recalls"].items()},
        round(r["cost"]),
        f"lists {r['lists']:.1f} n {r['scanned']:.0f} R {r['R']:.0f} route {tab[str(t)]['route']:.1f} scan {tab[str(t)]['scan']:.1f} rr {tab[str(t)]['rerank']:.1f}",
    )
scores = {}
for s in SETS:
    rows = [T[s][k] for k in plan]
    v, pts = score(rows)
    v2 = score([dict(r, cost=r["cost_norms"]) for r in rows])[0]
    scores[NAMES[s]] = dict(score=v, points=[float(x) for x in pts], with_norms=v2)
    print(
        NAMES[s],
        round(v, 3),
        [round(float(x), 2) for x in pts],
        "with norms",
        round(v2, 3),
    )

# recall against cost of the final design (usual set)
pf = pareto(list(T[""].values()))
print(
    "frontier",
    " ".join(
        f"({r['cost']:.3e},{r['recall']:.4f})" for r in pf[:: max(1, len(pf) // 18)]
    ),
)


# honest check: pick on one set, score on the other, in the two directions
def tbl(name, b):
    return {
        (name, r["nprobe"], r["R"]): r
        for r in load_result(P + name + "_fine_paid" + ("_b1234" if b else ""))
    }


def check(cfgs, margin, show=False):
    res = []
    for pick_b in (True, False):
        src, dst = {}, {}
        for c in cfgs:
            src.update(tbl(c, pick_b))
            dst.update(tbl(c, not pick_b))
        keys = []
        for t in TARGETS:
            ok = [k for k, r in src.items() if r["recall"] >= t + margin]
            if ok:
                keys.append(min(ok, key=lambda k: src[k]["cost"]))
        res.append(score([dst[k] for k in keys]))
        if show and pick_b:
            for t, k in zip(TARGETS, keys):
                print(
                    "    ",
                    t,
                    k,
                    f"recall usual {dst[k]['recall']:.3f}  cost {dst[k]['cost'] / 1e3:.0f}k",
                )
    return [round(x[0], 2) for x in res]


print("honest pq4 margin 0", check(["pq4"], 0), "margin .005", check(["pq4"], 0.005))
print("honest two routers .005", check(["pM32r8n1", "hier128x32pM32r8n1"], 0.005, True))
print("honest two-level 8p .005", check(["two256r8n1"], 0.005))

# per-query entries of the final runs, and memory of the worst query
Cn = centroids(16384)
e_id, e_cl, offs = build_lists(16384, "rair")
router = TwoLevelRouter(Cn)
ns = {k: [] for k in plan}
worst = (0, None, None)
top = router.top.astype(np.float64)
for q0 in load_queries():
    q = q0.astype(np.float64)
    order = np.argsort(1 + router.t2 - 2 * top @ q, kind="stable")
    lut = np.einsum("mkd,md->mk", router.cb, q.reshape(32, 2))
    approx = router.cn2q - 2 * lut[np.arange(32)[None], router.codes].sum(1)
    for k in plan:
        pool = np.concatenate([router.members[i] for i in order[: router.branches(k)]])
        cand = pool[np.argsort(approx[pool], kind="stable")][:1280]
        _, pos = open_lists(
            1 + router.cn2[cand] - 2 * (Cn[cand].astype(np.float64) @ q),
            4,
            k / 100,
            320,
        )
        lists = cand[pos]
        n = int((offs[lists + 1] - offs[lists]).sum())
        ns[k].append(n)
        if n > worst[0]:
            worst = (n, q0, lists)
mem = {}
for t, k in zip(TARGETS, plan):
    n = np.array(ns[k])
    mem[str(t)] = dict(
        mean=float(n.mean()), p99=float(np.quantile(n, 0.99)), max=int(n.max())
    )
    print(
        t,
        k,
        "entries mean",
        round(n.mean()),
        "p99",
        round(np.quantile(n, 0.99)),
        "max",
        n.max(),
    )
code = get_code("aniso32x4", 16384, "rair", db_memmap(), Cn, e_id, e_cl)
n0, q, lists = worst
ent = np.concatenate([np.arange(offs[c], offs[c + 1]) for c in lists])
codes = np.array(code.codes[ent])
lut = np.einsum("mkd,md->mk", code.cb, q.reshape(32, 2)).astype(np.float32)
tracemalloc.start()
s1 = lut[np.arange(32)[None], codes].sum(1)
simple = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
del s1
tracemalloc.start()
for c in lists:
    x = np.array(code.codes[offs[c] : offs[c + 1]])
    s = lut[np.arange(32)[None], x].sum(1)
    del x, s
by_list = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print(
    "worst entries",
    n0,
    "one line MB",
    round(simple / 1e6, 1),
    "one list at a time MB",
    round(by_list / 1e6, 2),
)
with open(os.path.join(RESULTS, "final_tables.json"), "w") as f:
    json.dump(
        dict(
            plan=plan,
            table=tab,
            scores=scores,
            memory=mem,
            worst=dict(n=n0, simple_mb=simple / 1e6, by_list_mb=by_list / 1e6),
            entries_099=ns[plan[-1]],
        ),
        f,
        indent=1,
    )
