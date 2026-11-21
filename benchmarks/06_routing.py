"""Routing (comparing the query with every list centre) was more than half of the bill.
Compress the centres and re-check only the best few exactly. Shows the cost of each option,
whether it loses recall, and the scores."""

import numpy as np
import matplotlib.pyplot as plt
from utils import *
from index import ground_truth, centroids, assignments, rair
from search import ExactRouter, Int8Router, NestedRouter, PQRouter, run

K = 16384
Cn = centroids(K)

# ---- cost of routing alone, 16,384 lists, 8 lists opened ----
#   float32: K * 256 * 1.39
#   int8:    K * 64 * 1.39 + 4K + 512 + 2p * 356
#   PQ 16 B: K * 16 * 1.39 + 4K + 4096 * 1.39 + 4p * 356
p = 8
costs = {
    "float32 centres": ExactRouter(Cn).cost(p),
    "int8 centres": Int8Router(Cn, 2).cost(p),
    "16-byte PQ centres": K * 16 * UNIT + 4 * K + 4096 * UNIT + 4 * p * (ROW_BYTES + C),
}
for k, v in costs.items():
    print(f"  routing cost, {k:20s} {v / 1e6:.2f} M")
fig, ax = plt.subplots(figsize=(6, 2.2))
ax.barh(list(costs)[::-1], np.array(list(costs.values()))[::-1] / 1e6, color="C0")
for i, v in enumerate(np.array(list(costs.values()))[::-1] / 1e6):
    ax.text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=8)
ax.set_xlabel(f"routing cost per query (millions), {K} lists")
save_fig(fig, "06_routing_cost")


# ---- does it lose recall? share of the true top 10 inside the opened lists ----
def route_recall():
    Q = load_queries()
    gt = ground_truth()[0][:, :10]
    own = np.asarray(assignments(K)[0][:, 0])
    second = rair(K)[0]
    L1, L2 = own[gt], second[gt]
    size = np.bincount(own, minlength=K) + np.bincount(second[second >= 0], minlength=K)
    cn2 = (Cn * Cn).sum(1)
    P = [1, 2, 4, 8, 16, 32, 64, 128]
    pq = PQRouter(Cn, 32, 4)
    routers = {
        "float32 (exact)": None,
        "int8 + re-check 2p": NestedRouter(Cn, 2),
        "PQ 16 B, no re-check": PQRouter.__new__(PQRouter),
        "PQ 16 B + re-check 2p": PQRouter.__new__(PQRouter),
        "PQ 16 B + re-check 4p": pq,
    }
    for name, mult in (("PQ 16 B, no re-check", 1), ("PQ 16 B + re-check 2p", 2)):
        routers[name].__dict__.update(
            pq.__dict__, mult=mult
        )  # same codebook, different re-check
    out = {}
    for name, r in routers.items():
        cov, scan = np.zeros(len(P)), np.zeros(len(P))
        for i, q in enumerate(Q):
            exact = np.argsort(cn2 - 2 * (Cn @ q))[: max(P)]
            order = exact if r is None else r(q, max(P))
            for j, pp in enumerate(P):
                opened = set(order[:pp].tolist())
                cov[j] += np.mean(
                    [(a in opened) or (b in opened) for a, b in zip(L1[i], L2[i])]
                )
                scan[j] += size[order[:pp]].sum() * 16 * UNIT
        out[name] = dict(
            p=P,
            coverage=(cov / len(Q)).tolist(),
            scan=(scan / len(Q)).tolist(),
            route=[ExactRouter(Cn).cost(pp) if r is None else r.cost(pp) for pp in P],
        )
    return out


rr = cached_json("route_recall", route_recall)
style = {
    "float32 (exact)": ("k", "o", "-"),
    "int8 + re-check 2p": ("C1", "s", "--"),
    "PQ 16 B, no re-check": ("grey", "x", ":"),
    "PQ 16 B + re-check 2p": ("C2", "^", "-"),
    "PQ 16 B + re-check 4p": ("C0", "D", "-"),
}
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.3))
for name, v in rr.items():
    col, m, ls = style[name]
    print(
        f"  {name:24s} top 10 inside the opened lists {[round(c, 3) for c in v['coverage']]}"
    )
    a.plot(v["p"], v["coverage"], ls, marker=m, ms=4, color=col, label=name)
    b.plot(np.add(v["route"], v["scan"]), v["coverage"], ls, marker=m, ms=4, color=col)
a.set_xscale("log", base=2)
a.set_xticks(rr["float32 (exact)"]["p"])
a.set_xticklabels(rr["float32 (exact)"]["p"])
a.set_xlabel("lists opened (p)")
a.set_ylabel("true top 10 inside the opened lists")
a.legend(fontsize=7)
b.set_xscale("log")
b.set_xlabel("routing + scanning cost per query")
save_fig(fig, "06_route_recall")

# ---- the scores ----
results = [
    ("4096, SOAR, PQ 16 B, float32 centres", run(4096, "soar", "pq16")),
    ("4096, SOAR, PQ 16 B, int8 centres", run(4096, "soar", "pq16", "int8")),
    (
        "4096, SOAR, 4-bit PQ, int8, finer knob grid",
        run(4096, "soar", "pq32x4", "int8", fine=True),
    ),
    (
        "16384, SOAR, 4-bit PQ, int8 centres",
        run(16384, "soar", "pq32x4", "int8", fine=True),
    ),
    (
        "16384, SOAR, 4-bit PQ, PQ centres",
        run(16384, "soar", "pq32x4", "pq4", fine=True),
    ),
]
bar_scores(
    [n for n, _ in results],
    [score(r)[0] for _, r in results],
    "cheaper routing",
    "06_routing_scores",
)
