"""Learned routing score (in the spirit of learning-to-rank routing, SIGIR 2024, and learned
cluster representatives, arXiv 2412.05921): rank lists by beta * ||c||^2 - 2 q.c. beta = 1 is the
plain distance we use now, beta = 0 pure inner product. One number, so it is picked on the second
query set and checked on the usual one."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import subprocess
import sys
from utils import *
from search import run

BETAS = (0.0, 0.5, 0.75, 1.0, 1.25)
if QSET:  # called by the main script for the second query set
    for b in BETAS:
        run(16384, "rair", "aniso32x4", f"beta{b:g}", fine=True, adaptive=True)
    sys.exit()

subprocess.check_call([sys.executable, __file__, "--queryset", "1234"])
picked = {
    b: score(load_result(f"ivf16384_rair_aniso32x4_beta{b:g}_fine_paid_b1234"))[0]
    for b in BETAS
}
best = min(picked, key=picked.get)
print(
    "  scores on the second query set:",
    {b: round(s, 2) for b, s in picked.items()},
    "-> picked beta",
    best,
)
test = {
    b: score(run(16384, "rair", "aniso32x4", f"beta{b:g}", fine=True, adaptive=True))[0]
    for b in BETAS
}
print("  scores on the usual query set: ", {b: round(s, 2) for b, s in test.items()})
with open(os.path.join(RESULTS, "routing_score.json"), "w") as f:
    json.dump(
        {"second set": picked, "usual set": test, "picked beta": best}, f, indent=1
    )
