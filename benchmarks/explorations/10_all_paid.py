"""Every design again with the adaptive rule that pays for each centre it looks at. The earlier runs
picked the number of lists from exact distances to up to 320 centres and charged only 4p re-checks.
Results are saved under new names (_paid), so the old files stay as they were.
Run once per query set: with no argument, then --queryset 1234. --queryset 77 and 2024 run only the
designs needed for the held-out check."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import *
from search import run

K = 16384
HELD_OUT = ["pq4", "pM32r8n1", "hier128x32pM32r8n1"]
ROUTERS = [
    "pq4",
    "pM32r4n1",
    "pM32r2n1",
    "pM32r8n1",
    "pM16r8n1",
    "pM16r16n1",
    "pM8r32n1",
    "hier128x2",
    "hier128x4",
    "hier128x8",
    "hier128x16",
    "hier128x32",
    "hier128x48",
    "hier128x64",
    "hier256x64",
    "hier128x64pM32r4n1",
    "hier128x32pM32r8n1",
    "beta0",
    "beta0.5",
    "beta0.75",
    "beta1",
    "beta1.25",
]


def go(*a, **k):
    rows = run(*a, fine=True, **k)
    print(
        a,
        k,
        QSET or "5",
        round(score(rows)[0], 2),
        [round(float(x), 1) for x in score(rows)[1]],
        flush=True,
    )


if QSET in ("77", "2024"):
    for r in HELD_OUT:
        go(K, "rair", "aniso32x4", r, adaptive=True)
    go(K, "rair", "aniso32x4", "pq4")
    sys.exit()

for r in ROUTERS:
    go(K, "rair", "aniso32x4", r, adaptive=True)
for s in ("spann0.3", "spann0.1"):
    go(K, s, "aniso32x4", "pq4", adaptive=True)
if not QSET:
    go(4096, "rair", "aniso32x4", "int8", adaptive=True)
    for c in ("sq8", "sq4", "pq32x4"):
        go(K, "rair", c, "pq4", adaptive=True)
    for c in ("aniso32x4", "sq8", "sq4"):
        go(K, "rair", c, "int8n", adaptive=True)
