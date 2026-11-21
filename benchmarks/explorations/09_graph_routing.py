"""Routing through a graph over the list centres instead of reading all of them (the IVF + HNSW idea,
Baranchuk et al., ECCV 2018). The final design reads 16,384 codes per query; the walk reads about
500 to 5,000. Graphs failed on the 20M vectors themselves (Step 4), but here the graph only has to
connect 16,384 centres. Run with --queryset 1234 for the second set."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from utils import *
from search import run

K = 16384
KINDS = [
    f"graphD24e{e}G32r8"
    for e in (16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
]
KINDS += [f"graphD{d}e128G32r8" for d in (16, 32)] + [
    f"graphD24e128G{g}r8" for g in (8, 128)
]
KINDS += [f"graphD24e{e}G32r{r}" for e in (64, 256) for r in (4, 16)]
out = {}
for kind in KINDS:
    rows = run(K, "rair", "aniso32x4", kind, fine=True, adaptive=True)
    s, pts = score(rows)
    out[kind] = dict(score=s, points=[float(p) for p in pts])
with open(os.path.join(RESULTS, f"graph_routing{QSET_TAG}.json"), "w") as f:
    json.dump(out, f, indent=1)
