"""Scalar quantisation (int8, int4) against the PQ codes: first in the plain IVF comparison from 03,
then swapped into the final design, where only the list code changes."""

import numpy as np
import matplotlib.pyplot as plt
from utils import *
from search import run

for K in (1024, 4096):
    print(f"\n{K} lists, float32 centres, no spilling")
    for c in ("sq8", "sq4", "pq16", "pq32x4"):
        run(K, "none", c)

print("\nsingle-level design: 16384 lists, RAIR, PQ centres, adaptive probing")
final_codes = [
    ("int8 64 B", "sq8"),
    ("int4 32 B", "sq4"),
    ("PQ 16 B", "pq32x4"),
    ("anisotropic PQ 16 B", "aniso32x4"),
]
rows = {
    label: run(16384, "rair", c, "pq4", fine=True, adaptive=True)
    for label, c in final_codes
}

# the other place the final design uses PQ: the list centres
print("\nsame, but int8 centres (re-check 2p) instead of PQ centres")
centres = [
    ("anisotropic PQ lists, int8 centres", "aniso32x4"),
    ("int8 lists, int8 centres", "sq8"),
    ("int4 lists, int8 centres", "sq4"),
]
all_rows = dict(rows)
for label, c in centres:
    all_rows[label] = run(16384, "rair", c, "int8n", fine=True, adaptive=True)

summary = {}
for label, rr in all_rows.items():
    s, pts = score(rr)
    summary[label] = dict(
        score=s, points=[float(p) for p in pts], max_recall=max(r["recall"] for r in rr)
    )
with open(os.path.join(RESULTS, "scalar_quant.json"), "w") as f:
    json.dump(summary, f, indent=1)

fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.4))
x = range(len(TARGETS))
for (label, rr), m in zip(rows.items(), ("s", "^", "D", "o")):
    s, pts = score(rr)
    a.plot(x, pts, marker=m, ms=4, label=f"{label} ({s:.2f})")
    pf = pareto(rr)
    b.plot([r["cost"] for r in pf], [r["recall"] for r in pf], ".-", ms=3, label=label)
a.set_xticks(list(x))
a.set_xticklabels([f"{t:.2f}" for t in TARGETS])
a.set_xlabel("recall target")
a.set_ylabel("points = 10 log10(cost)")
a.legend()
b.set_xscale("log")
b.set_ylim(0.7, 1.0)
b.set_xlabel("cost per query")
b.set_ylabel("recall@10")
save_fig(fig, "11_scalar_quant")
