"""Where the cost goes: at recall 0.75-0.85 routing is 45-67 % of the query cost (16,384 PQ codes
of 16 B each, times 1 + 100/256, plus 4 B norms), while scanning dominates only from 0.90 up.
So this tries cheaper routing: smaller centre codes (M sub-vectors of 4 bits = M/2 bytes),
1-byte norms, and a deeper exact re-check (r * p) to make up for the coarser first pass,
both flat and inside the hierarchical groups. Run with --queryset 1234 for the second set.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from utils import *
from search import run

K = 16384
FLAT = [
    "pM32r4n1",
    "pM16r4n1",
    "pM16r8n1",
    "pM16r16n1",
    "pM8r8n1",
    "pM8r16n1",
    "pM8r32n1",
]
HIER = [f"hier128x{g}pM{m}r{r}n1" for g in (32, 48, 64) for m, r in ((16, 8), (8, 16))]

out = {}
for kind in ["pq4"] + FLAT + HIER:
    rows = run(K, "rair", "aniso32x4", kind, fine=True, adaptive=True)
    s, pts = score(rows)
    out[kind] = dict(score=s, points=[float(p) for p in pts])
with open(os.path.join(RESULTS, f"cheap_routing{QSET_TAG}.json"), "w") as f:
    json.dump(out, f, indent=1)
