"""Two-level routing under the same sweep as every other design, so R is free per run: with 4p re-checks and
4-byte norms, and with 8p re-checks and 1-byte norms. Run with --queryset N for the other query sets.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import *
from search import run

for kind in ("two256", "two256r8n1"):
    rows = run(16384, "rair", "aniso32x4", kind, fine=True, adaptive=True)
    print(
        kind,
        QSET or "5",
        round(score(rows)[0], 2),
        [round(float(x), 1) for x in score(rows)[1]],
        flush=True,
    )
