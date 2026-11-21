"""The final numbers. Picks the seven runs of the final design on two query sets pooled, then scores them on
two query sets nothing was tuned on. Every design goes through the same check. Needs ../12_two_level.py and 10_all_paid.py on all sets.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from utils import *

P = "ivf16384_rair_aniso32x4_"
PICK, TEST = ("", "_b1234"), ("_b77", "_b2024")
SETS = PICK + TEST


def two(s):
    return {("two", r["nprobe"]): r for r in load_result("two_level" + s)}


def plain(name, s):
    return {(name, r["nprobe"], r["R"]): r for r in load_result(P + name + s)}


def merged(*parts):
    out = {}
    for p in parts:
        out.update(p)
    return out


DESIGNS = {
    "Two-level Spilled, R = formula": two,
    "Two-level Spilled, R free": lambda s: plain("two256_fine_paid", s),
    "Two-level Spilled, R free, 1-byte norm, 8p": lambda s: plain(
        "two256r8n1_fine_paid", s
    ),
    "Two-level + full routing, 8p": lambda s: merged(
        plain("pM32r8n1_fine_paid", s), plain("two256r8n1_fine_paid", s)
    ),
    "Spilled, adaptive": lambda s: plain("pq4_fine_paid", s),
    "Spilled, adaptive, 1-byte norm, 8p": lambda s: plain("pM32r8n1_fine_paid", s),
    "Two routers": lambda s: merged(
        plain("pM32r8n1_fine_paid", s), plain("hier128x32pM32r8n1_fine_paid", s)
    ),
    "Spilled, fixed p": lambda s: plain("pq4_fine", s),
}


def pool(tables):
    keys = set(tables[0])
    for t in tables[1:]:
        keys &= set(t)
    return {
        k: dict(
            recall=np.mean([t[k]["recall"] for t in tables]),
            worst=min(t[k]["recall"] for t in tables),
            cost=np.mean([t[k]["cost"] for t in tables]),
        )
        for k in keys
    }


def plan(src, margin):
    keys = []
    for t in TARGETS:
        ok = [k for k, r in src.items() if r["recall"] >= t + margin]
        keys.append(
            min(ok, key=lambda k: src[k]["cost"])
            if ok
            else max(src, key=lambda k: src[k]["recall"])
        )
    return keys


out = {}
print(
    f"{'design':44s} margin  picking sets        held out: set 77   set 2024   mean   misses"
)
for name, f in DESIGNS.items():
    tables = {s: f(s) for s in SETS}
    src = pool([tables[s] for s in PICK])
    out[name] = {}
    for m in (0.0, 0.002, 0.004, 0.006, 0.008, 0.01):
        p = plan(src, m)
        sc = {s: score([tables[s][k] for k in p]) for s in SETS}
        miss = sum(int(x >= 98) for s in TEST for x in sc[s][1])
        h = [sc[s][0] for s in TEST]
        print(
            f"{name:44s} {m:.3f}  {sc[''][0]:6.2f} {sc['_b1234'][0]:6.2f}      {h[0]:6.2f}   {h[1]:6.2f}   {np.mean(h):6.2f}   {miss}"
        )
        out[name][str(m)] = dict(
            picks=[list(k) for k in p],
            scores={s or "_b5": sc[s][0] for s in SETS},
            points={s or "_b5": [float(x) for x in sc[s][1]] for s in SETS},
        )

print("\ntwo-level, knob by knob")
T = {s: {k[1]: v for k, v in two(s).items()} for s in SETS}
HERS = {
    11: (0.7620, 404571),
    12: (0.7730, 414877),
    15: (0.8046, 486325),
    16: (0.8142, 515516),
    21: (0.8548, 693679),
    22: (0.8628, 741555),
    28: (0.8992, 1128214),
    30: (0.9088, 1288146),
    41: (0.9508, 2512378),
    43: (0.9550, 2748612),
    56: (0.9730, 4514053),
    70: (0.9850, 6310572),
    82: (0.9914, 7625206),
    92: (0.9942, 8508016),
}
print(
    "costs equal her real code on all 14 knobs:",
    all(round(T["_b1234"][k]["cost"]) == v[1] for k, v in HERS.items()),
)
print(
    "largest recall difference:",
    max(abs(T["_b1234"][k]["recall"] - v[0]) for k, v in HERS.items()),
)
for k in (10, 11, 15, 21, 30, 43, 70, 92):
    print(
        k,
        [round(T[s][k]["recall"], 4) for s in SETS],
        round(T[""][k]["cost"]),
        round(T[""][k]["lists"], 1),
        round(T[""][k]["R"]),
    )
with open(os.path.join(RESULTS, "final_numbers.json"), "w") as f:
    json.dump(out, f, indent=1)
