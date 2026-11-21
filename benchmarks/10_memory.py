"""Does one query of the final design fit in 200 MB? Counts the lists and entries every test
query really opens (average is not enough: the worst query matters), then measures the peak
memory NumPy needs to score that many entries, written the simple way and the careful way.
"""

import tracemalloc
import numpy as np
import matplotlib.pyplot as plt
from utils import *
from index import centroids, assignments, rair
from search import PQRouter

K = 16384
PLAN = [
    (0.10, 150),
    (0.15, 75),
    (0.22, 75),
    (0.27, 150),
    (0.40, 150),
    (0.50, 500),
    (0.62, 750),
]  # final_plan


def per_query():
    Cn = centroids(K)
    cn2 = (Cn * Cn).sum(1)
    own = np.asarray(assignments(K)[0][:, 0])
    second = rair(K)[0]
    size = np.bincount(own, minlength=K) + np.bincount(second[second >= 0], minlength=K)
    router = PQRouter(Cn, 32, 4)
    lists, entries = [], []
    for q in load_queries():
        o = router(q, 320)
        dq = 1 + cn2[o] - 2 * (Cn[o] @ q)
        total = np.cumsum(size[o])
        p = [int(max(1, (dq <= (1 + e) * dq[0]).sum())) for e, _ in PLAN]
        lists.append(p)
        entries.append([int(total[x - 1]) for x in p])
    return {"lists": lists, "entries": entries}


pq = cached_json("memory_per_query", per_query)
lists, entries = np.array(pq["lists"]), np.array(pq["entries"])
for j, (e, _) in enumerate(PLAN):
    print(
        f"  eps {e:.2f}: lists mean {lists[:, j].mean():6.1f} max {lists[:, j].max():3d}   "
        f"entries mean {entries[:, j].mean():8.0f}  99th pct {np.percentile(entries[:, j], 99):8.0f}  max {entries[:, j].max():8d}"
    )


def peak_mb(f):
    tracemalloc.start()
    f()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1e6


def measure():
    n, M = int(entries.max()), 32
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 16, (n, M), dtype=np.uint8)
    lut = rng.random((M, 16), dtype=np.float32)
    s = rng.random(n, dtype=np.float32)

    def per_piece():
        out = np.zeros(n, np.float32)
        for m in range(M):
            out += lut[m][codes[:, m]]

    return {
        "entries": n,
        "codes packed (16 B each)": n * 16 / 1e6,
        "codes unpacked (32 B each)": codes.nbytes / 1e6,
        "scores (float32)": n * 4 / 1e6,
        "score in one line": peak_mb(lambda: lut[np.arange(M)[None], codes].sum(1)),
        "score one piece at a time": peak_mb(per_piece),
        "keep the best 2250 (argpartition)": peak_mb(
            lambda: np.argpartition(-s, 2249)[:2250]
        ),
    }


mem = cached_json("memory_peaks", measure)
for k, v in mem.items():
    print(f"  {k:36s} {v:.1f}" + (" MB" if k != "entries" else ""))

# the budget of the worst query, both ways (MB)
python_numpy = 31.3  # interpreter + numpy, measured with psutil at start-up
routing = (
    K * 16 + K * 4 + K * 32 * 4 + 4 * 320 * 256
) / 1e6  # centre codes, norms, lookup, re-check
rerank = 750 * (256 + 4) / 1e6
simple = [
    python_numpy,
    routing,
    mem["codes packed (16 B each)"] + mem["codes unpacked (32 B each)"],
    mem["score in one line"],
    mem["scores (float32)"],
    rerank,
]
careful = [
    python_numpy,
    routing,
    mem["codes packed (16 B each)"],
    mem["score one piece at a time"],
    mem["scores (float32)"] + mem["keep the best 2250 (argpartition)"],
    rerank,
]
labels = [
    "Python + NumPy",
    "routing",
    "list codes",
    "scoring temporaries",
    "scores + top-k",
    "re-rank",
]
print(
    f"  worst query, simple code:  {sum(simple):.0f} MB    careful code: {sum(careful):.0f} MB"
)
with open(os.path.join(RESULTS, "memory_budget.json"), "w") as f:
    json.dump({"labels": labels, "simple": simple, "careful": careful}, f, indent=1)

fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.2))
j = len(PLAN) - 1
a.hist(entries[:, j] / 1e3, bins=40, color="C0")
a.axvline(
    entries[:, j].mean() / 1e3,
    color="k",
    ls="--",
    lw=0.8,
    label=f"mean {entries[:, j].mean() / 1e3:.0f}k",
)
a.axvline(
    entries[:, j].max() / 1e3,
    color="C3",
    ls="--",
    lw=0.8,
    label=f"max {entries[:, j].max() / 1e3:.0f}k",
)
a.set_xlabel("list entries scanned per query (thousands), 0.99 run")
a.set_ylabel("number of queries")
a.legend()
left = np.zeros(2)
for i, lab in enumerate(labels):
    vals = np.array([simple[i], careful[i]])
    b.barh(["simple code", "careful code"], vals, left=left, label=lab, color=f"C{i}")
    left += vals
b.axvline(200, color="k", ls="--", lw=1)
b.text(198, 1.42, "200 MB limit", ha="right", fontsize=8)
b.set_xlim(0, 210)
b.set_xlabel("peak memory of the worst query (MB)")
b.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
if os.path.isdir(os.path.join(ROOT, "docs", "figs")):  # copy for the LaTeX report
    fig.savefig(os.path.join(ROOT, "docs", "figs", "memory.pdf"), bbox_inches="tight")
save_fig(fig, "10_memory")
