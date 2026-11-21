"""The single-level design (the best before two-level routing): 16,384 lists, RAIR spilling, anisotropic 4-bit PQ, PQ-compressed centres,
adaptive probing. Re-uses every saved run, so it is quick once 02-08 have been run.
Prints the seven runs to submit and draws the summary figures."""

import numpy as np
import matplotlib.pyplot as plt
from utils import *
from search import run

final = run(16384, "rair", "aniso32x4", "pq4", fine=True, adaptive=True)

# ---- the seven runs the evaluator would pick ----
plan = best_runs(final)
print("\n  target   eps   lists   re-ranked   recall   cost")
for t, r in zip(TARGETS, plan):
    print(
        f"  {t:.2f}    {r['nprobe']:.2f}  {r['lists']:6.1f}   {r['R']:6d}     {r['recall']:.4f}   {r['cost']:.3g}"
    )
with open(os.path.join(RESULTS, "final_plan.json"), "w") as f:
    json.dump([dict(target=t, **r) for t, r in zip(TARGETS, plan)], f, indent=1)

# ---- progress, one change at a time ----
steps = [
    ("IVF 1024, PQ 16 B", run(1024, "none", "pq16")),
    ("4,096 lists", run(4096, "none", "pq16")),
    ("+ SOAR spilling", run(4096, "soar", "pq16")),
    ("+ int8 centre routing", run(4096, "soar", "pq16", "int8")),
    ("4-bit PQ, finer knob grid", run(4096, "soar", "pq32x4", "int8", fine=True)),
    ("16,384 lists, PQ centres", run(16384, "soar", "pq32x4", "pq4", fine=True)),
    ("+ RAIR + anisotropic PQ", run(16384, "rair", "aniso32x4", "pq4", fine=True)),
    ("+ adaptive probing", final),
]
sc = [score(r)[0] for _, r in steps]
fig, ax = plt.subplots(figsize=(6.5, 3.6))
y = np.arange(len(steps))[::-1]
ax.barh(y, sc, color="C0")
for yi, s in zip(y, sc):
    ax.text(s + 0.2, yi, f"{s:.2f}", va="center", fontsize=8)
ax.set_yticks(y)
ax.set_yticklabels([n for n, _ in steps])
ax.set_xlim(58, 80)
ax.set_xlabel("score (lower is better)")
save_fig(fig, "09_progress")

# ---- points at each target ----
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for (name, rows), m in zip([steps[0], steps[3], steps[-1]], ("^", "s", "o")):
    s, pts = score(rows)
    ax.plot(range(len(TARGETS)), pts, marker=m, ms=4, label=f"{name} ({s:.1f})")
ax.axhline(
    10 * np.log10(BRUTE_FORCE_COST),
    color="grey",
    ls="--",
    lw=0.8,
    label="missed target (brute force)",
)
ax.set_xticks(range(len(TARGETS)))
ax.set_xticklabels([f"{t:.2f}" for t in TARGETS])
ax.set_xlabel("recall target")
ax.set_ylabel("points = 10 log10(cost)")
ax.legend()
save_fig(fig, "09_per_target")

# ---- where the cost goes, per target ----
K = 16384
route = lambda p: K * 16 * UNIT + 4 * K + 4096 * UNIT + 4 * p * (ROW_BYTES + C)
parts = []
for r in plan:
    rt = route(r["lists"])
    scan = r["scanned"] * 16 * UNIT + 4096 * UNIT + r["lists"] * 16
    parts.append([rt, scan, r["cost"] - rt - scan])
parts = np.array(parts) / np.array(parts).sum(1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(6.4, 3.2))
left = np.zeros(len(TARGETS))
for i, (lab, col) in enumerate(
    (("routing", "C4"), ("scanning", "C0"), ("re-ranking", "C1"))
):
    ax.barh([str(t) for t in TARGETS], parts[:, i], left=left, color=col, label=lab)
    left += parts[:, i]
ax.set_xlabel("share of the query cost (%)")
ax.set_ylabel("recall target")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
save_fig(fig, "09_cost_breakdown")

# ---- re-ranking more vs opening more lists ----
fixed = run(16384, "rair", "aniso32x4", "pq4", fine=True)
fig, ax = plt.subplots(figsize=(6, 3.2))
for p, m in ((8, "o"), (32, "s")):
    rr = sorted(
        [r for r in fixed if r["nprobe"] == p and 50 <= r["R"] <= 750],
        key=lambda r: r["R"],
    )
    ax.plot(
        [r["R"] for r in rr],
        [r["recall"] for r in rr],
        marker=m,
        ms=4,
        label=f"{p} lists opened",
    )
ax.set_xscale("log")
ax.set_xlabel("candidates re-ranked with real vectors")
ax.set_ylabel("recall@10")
ax.legend()
save_fig(fig, "09_rerank")

# ---- every method on one picture ----
base = load_result("baselines")
curves = [
    ("final design", final),
    ("4096 + SOAR + 4-bit PQ", steps[4][1]),
    ("IVF 1024 + PQ", steps[0][1]),
    ("flat SimHash", [r for r in base if r["method"] == "SimHash 64 bits"]),
]
fig, ax = plt.subplots(figsize=(6.6, 3.8))
for name, rows in curves:
    pf = pareto(rows)
    s = score(rows)[0]
    ax.plot(
        [r["cost"] for r in pf],
        [r["recall"] for r in pf],
        ".-",
        ms=3,
        label=f"{name} ({s:.1f})",
    )
for t in (TARGETS[0], TARGETS[-1]):
    ax.axhline(t, color="grey", ls="--", lw=0.7)
ax.axvline(BRUTE_FORCE_COST, color="grey", ls="--", lw=0.7)
ax.set_xscale("log")
ax.set_ylim(0.3, 1.0)
ax.set_xlabel("cost per query")
ax.set_ylabel("recall@10")
ax.legend(loc="lower right")
save_fig(fig, "09_frontier")
