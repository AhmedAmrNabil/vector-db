"""SPANN closure assignment with the RNG rule (NeurIPS 2021) instead of RAIR: copy a vector into
every nearby list (up to 4) within (1 + eps) of its nearest one, skipping lists that an already
chosen list "covers". Everything else is the final design."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from utils import *
from index import spann
from search import run

K = 16384
final = run(K, "rair", "aniso32x4", "pq4", fine=True, adaptive=True)
out = {
    "RAIR (final design)": dict(
        score=score(final)[0],
        points=[float(p) for p in score(final)[1]],
        entries_per_vector=1.5576,
    )
}
for eps in (0.1, 0.3):
    a = spann(K, eps)
    copies = float((a >= 0).sum(1).mean())
    print(
        f"  SPANN eps={eps}: {copies:.2f} lists per vector on average, "
        f"share with 1/2/3/4 lists: {[round(float(((a >= 0).sum(1) == k).mean()), 3) for k in (1, 2, 3, 4)]}"
    )
    rr = run(K, f"spann{eps:g}", "aniso32x4", "pq4", fine=True, adaptive=True)
    out[f"SPANN closure eps={eps}"] = dict(
        score=score(rr)[0],
        points=[float(p) for p in score(rr)[1]],
        entries_per_vector=copies,
    )
with open(os.path.join(RESULTS, "spann_closure.json"), "w") as f:
    json.dump(out, f, indent=1)
