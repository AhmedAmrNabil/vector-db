"""Markdown tables for RESULTS.md from eval.py JSON files of the two query sets.
usage: fmt_hybrid.py <eval_A.json> <eval_B.json> <knobs tuned on A> <knobs tuned on B>
(knob lists comma separated)."""
import json
import sys

import numpy as np

TARGETS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
oa, ob = (json.load(open(p)) for p in sys.argv[1:3])
ka, kb = ([int(x) for x in s.split(",")] for s in sys.argv[3:5])
ra = {r["knob"]: r for r in oa["rows"]}
rb = {r["knob"]: r for r in ob["rows"]}
knobs = sorted(set(ka) | set(kb))

print("| knob | eps | recall A | recall B | cost A | bytes_read A | dist_bytes A | ms mean / max (A) "
      "| peak KB (A) | lists mean / median / max (A) | centres re-checked (A) | entries scanned (A) | rows re-ranked (A) |")
print("|" + "---|" * 13)
for k in knobs:
    a, b = ra[k], rb[k]
    L = a["lists"]
    extra = ""
    print(f"| {k} | {k / 100:.2f} | {a['recall']:.4f} | {b['recall']:.4f} | {a['cost']:,.0f} | {a['bytes_read']:,.0f} "
          f"| {a['dist_bytes']:,.0f} | {a['time_mean_ms']:.1f} / {a['time_max_ms']:.0f} | {a['peak_mem_kb']:,.0f} "
          f"| {L['mean']:.1f} / {L['median']:.0f} / {L['max']:.0f} | {a['rechecked']['mean']:.0f} "
          f"| {a['scanned']['mean']:,.0f} | {a['reranked']['mean']:.0f} |")

if "branches" in oa["rows"][0]:
    print()
    print("| knob | branches opened (A) | centres scored from codes (A) |")
    print("|---|---|---|")
    for k in knobs:
        a = ra[k]
        print(f"| {k} | {a['branches']['mean']:.0f} | {a['centres_scored']['mean']:,.0f} |")

print()
print("Cost per stage (set A, mean per query; routing = centres, scanning = codes + lookup table, "
      "re-rank = ids + raw rows, small = meta + list offsets):")
print()
print("| knob | routing | scanning | re-rank | small files | total |")
print("|---|---|---|---|---|---|")
for k in knobs:
    a = ra[k]
    parts = [a["cost_routing"], a["cost_scanning"], a["cost_rerank"], a["cost_small"]]
    tot = sum(parts)
    print(f"| {k} | " + " | ".join(f"{p:,.0f} ({100 * p / tot:.0f}%)" for p in parts) + f" | {tot:,.0f} |")


def score(rows, ks):
    v, per = [], []
    for t in TARGETS:
        ok = [rows[k] for k in ks if rows[k]["recall"] >= t]
        if ok:
            r = min(ok, key=lambda r: r["cost"])
            v.append(10 * np.log10(r["cost"]))
            per.append(f"{v[-1]:.2f} (k={r['knob']}, {r['recall'] - t:+.4f})")
        else:
            v.append(10 * np.log10(7.12e9))
            per.append("98.52 (miss)")
    return float(np.mean(v)), per


print()
print("| knobs chosen on | scored on | score | " + " | ".join(str(t) for t in TARGETS) + " |")
print("|" + "---|" * (3 + len(TARGETS)))
for name, ks in (("A", ka), ("B", kb)):
    for sname, rows in (("A", ra), ("B", rb)):
        s, per = score(rows, ks)
        print(f"| {name}: {ks} | {sname} | **{s:.3f}** | " + " | ".join(per) + " |")
