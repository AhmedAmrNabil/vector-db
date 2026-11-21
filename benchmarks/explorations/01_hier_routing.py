"""Two-level routing (hierarchical k-means over the centres, as in hierarchical IVF / SPANN's
centroid search): the query compares with 128 group centres and only scores the centres of its
best g groups, instead of all 16,384. Everything else is the final design."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from utils import *
from search import run

final = run(16384, "rair", "aniso32x4", "pq4", fine=True, adaptive=True)
groups = (2, 4, 8, 16, 32)
runs = {
    g: run(16384, "rair", "aniso32x4", f"hier128x{g}", fine=True, adaptive=True)
    for g in groups
}

# g can also be part of the knob: for each target take the best g
pooled = [dict(r, groups=g) for g, rr in runs.items() for r in rr]
report("hierarchical routing, best g per target", pooled)
plan = best_runs(pooled)
print("  groups chosen per target:", [r["groups"] if r else None for r in plan])

summary = {
    f"g={g}": dict(
        score=score(rr)[0],
        points=[float(p) for p in score(rr)[1]],
        max_recall=max(r["recall"] for r in rr),
    )
    for g, rr in runs.items()
}
summary["best g per target"] = dict(
    score=score(pooled)[0],
    points=[float(p) for p in score(pooled)[1]],
    groups=[r["groups"] if r else None for r in plan],
)
summary["final design (PQ centres, all 16,384)"] = dict(
    score=score(final)[0], points=[float(p) for p in score(final)[1]]
)
with open(os.path.join(RESULTS, "hier_routing.json"), "w") as f:
    json.dump(summary, f, indent=1)

fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.4))
x = range(len(TARGETS))
a.plot(x, score(final)[1], "ko-", ms=4, label=f"all centres ({score(final)[0]:.2f})")
for g in groups:
    a.plot(
        x,
        score(runs[g])[1],
        ".-",
        ms=4,
        label=f"best {g} of 128 groups ({score(runs[g])[0]:.2f})",
    )
a.set_xticks(list(x))
a.set_xticklabels([f"{t:.2f}" for t in TARGETS])
a.set_xlabel("recall target")
a.set_ylabel("points = 10 log10(cost)")
a.legend(fontsize=7)
for name, rr in [("all centres", final)] + [(f"g={g}", runs[g]) for g in groups]:
    pf = pareto(rr)
    b.plot([r["cost"] for r in pf], [r["recall"] for r in pf], ".-", ms=2, label=name)
b.set_xscale("log")
b.set_ylim(0.7, 1.0)
b.set_xlabel("cost per query")
b.set_ylabel("recall@10")
save_fig(fig, "explore_01_hier_routing")
