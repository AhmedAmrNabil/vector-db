"""Score grids (any design) with a fixed re-rank rule: tune knobs on one set with a margin,
report on the other set, both directions. Also the recall reached at the largest knob.
usage: compare_rules.py <label> <gridsA> <gridsB> [RMIN FRAC MARGIN]"""
import sys

import numpy as np

import spill_pick as P

label, ga, gb = sys.argv[1:4]
rmin = int(sys.argv[4]) if len(sys.argv) > 4 else 200
frac = float(sys.argv[5]) if len(sys.argv) > 5 else 0.003
margin = float(sys.argv[6]) if len(sys.argv) > 6 else 0.004
gA, gB = P.load(ga), P.load(gb)
kn = gA["knobs"]
rA, cA, xA = P.curves(gA, "code", rmin, frac)
rB, cB, xB = P.curves(gB, "code", rmin, frac)
print(f"## {label}  (R = max({rmin}, ceil({frac} n)), margin {margin})")
print(f"max recall (knob {kn[-1]}): A {rA[-1]:.4f}  B {rB[-1]:.4f};  highest recall over knobs: A {rA.max():.4f}  B {rB.max():.4f}")
for name, (rt, ct), (ro, co) in (("tune A -> B", (rA, cA), (rB, cB)), ("tune B -> A", (rB, cB), (rA, cA))):
    ks = P.pick(rt, ct, margin, kn)
    st, vt, mt = P.score(rt, ct, ks, kn)
    so, vo, mo = P.score(ro, co, ks, kn)
    fm = lambda ms: [("MISS" if m is None else f"{m:+.4f}") for m in ms]
    print(f"{name}: knobs {ks}  tuned-set {st:.3f}  other-set {so:.3f}")
    print(f"   per target (tuned): {[round(v, 2) for v in vt]}  margins {fm(mt)}")
    print(f"   per target (other): {[round(v, 2) for v in vo]}  margins {fm(mo)}")
