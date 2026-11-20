"""Pick the 7 knob values from an eval.py knob sweep and score them on each set.

Rule (the one used for the submitted knobs): for each recall target t, among the knobs
measured on both tuning sets, keep those whose MEAN recall over the two sets is
>= t + MARGIN, and take the one with the lowest summed cost. The 7 knobs are then
scored on each set with the spec formula (eval.score). For comparison it also prints
the knobs tuned on each set alone.

Input: the eval.py logs of the sweep (results/sweep/eval_20M_<set>_p*.log; the rows
"knob recall cost/q ..." are read from them).

usage: pick_eval.py <sweep_dir> [set1 set2]      (default sets: A B; env MARGIN, default 0.004)
"""
import glob
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from eval import TARGETS, score  # noqa: E402

MARGIN = float(os.environ.get("MARGIN", "0.004"))
d = sys.argv[1]
sets = sys.argv[2:4] if len(sys.argv) > 3 else ["A", "B"]
ROW = re.compile(r"^\s+(\d+)\s+([\d.]+)\s+([\d.e+]+)")

rows = {}
for s in sets:
    for p in sorted(glob.glob(os.path.join(d, f"eval_20M_{s}_p*.log"))):
        for line in open(p):
            m = ROW.match(line)
            if m:
                rows.setdefault(s, {})[int(m[1])] = (float(m[2]), float(m[3]))
common = sorted(set(rows[sets[0]]) & set(rows[sets[1]]))
print(f"knobs measured on both sets: {common[0]}..{common[-1]} ({len(common)})")


def pick(ok_fn, cost_fn):
    plan = []
    for t in TARGETS:
        ok = [k for k in common if ok_fn(k, t)]
        plan.append(min(ok, key=cost_fn) if ok else None)
    return plan


def show(name, plan):
    print(f"{name}: knobs {plan}")
    for s in sets:
        pts = [rows[s][k] for k in plan if k is not None]
        print(f"   on {s}: score {score(pts)[0]:.3f}   recalls "
              + " ".join(f"{rows[s][k][0]:.4f}" for k in plan if k is not None))


a, b = sets
joint = pick(lambda k, t: (rows[a][k][0] + rows[b][k][0]) / 2 >= t + MARGIN,
             lambda k: rows[a][k][1] + rows[b][k][1])
show(f"joint rule (mean recall of {a} and {b} >= target + {MARGIN})", joint)
for s in sets:
    show(f"tuned on {s} alone", pick(lambda k, t, s=s: rows[s][k][0] >= t + MARGIN, lambda k, s=s: rows[s][k][1]))
