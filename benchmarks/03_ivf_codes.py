"""A normal IVF index (1024 and 4096 lists, exact float32 routing) with every kind of code,
plus how many true neighbours are even inside the opened lists."""

import numpy as np
import matplotlib.pyplot as plt
from utils import *
from index import ground_truth, centroids, assignments
from search import run

CODES = [
    ("pq16", "PQ 16 B"),
    ("pq32x4", "4-bit PQ 16 B"),
    ("sq4", "int4 32 B"),
    ("rabitq1", "RaBitQ 12 B"),
    ("pq8", "PQ 8 B"),
    ("pq16x4", "4-bit PQ 8 B"),
]

scores = {K: [score(run(K, "none", c))[0] for c, _ in CODES] for K in (1024, 4096)}

fig, ax = plt.subplots(figsize=(7.5, 3.4))
x = np.arange(len(CODES))
for i, (K, col) in enumerate(((1024, "C1"), (4096, "C0"))):
    b = ax.bar(x + (i - 0.5) * 0.38, scores[K], 0.38, color=col, label=f"{K} lists")
    ax.bar_label(b, fmt="%.1f", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels([label for _, label in CODES], fontsize=8)
ax.set_ylim(60, 90)
ax.set_ylabel("score (lower is better)")
ax.legend()
save_fig(fig, "03_ivf_codes")


def coverage(K, nprobes):
    """Share of the true top 10 whose list is among the nprobe closest centres."""

    def compute():
        Q = load_queries()
        gt = ground_truth()[0][:, :10]
        C = centroids(K)
        own = assignments(K)[0][:, 0]
        lists_of_answers = own[gt]
        order = np.argsort((C * C).sum(1)[None] - 2 * Q @ C.T, 1)[:, : max(nprobes)]
        return [
            float(
                np.mean(
                    [
                        np.isin(lists_of_answers[i], order[i, :p]).mean()
                        for i in range(len(Q))
                    ]
                )
            )
            for p in nprobes
        ]

    return cached_json(f"coverage_{K}", compute)


nprobes = [1, 2, 4, 8, 16, 32, 64, 128]
fig, ax = plt.subplots(figsize=(5.5, 3.2))
for K in (1024, 4096):
    cov = coverage(K, nprobes)
    print(
        f"K={K}: true neighbours inside the opened lists",
        dict(zip(nprobes, [round(c, 3) for c in cov])),
    )
    ax.plot(nprobes, cov, "o-", ms=4, label=f"{K} lists")
ax.set_xscale("log", base=2)
ax.set_xticks(nprobes)
ax.set_xticklabels(nprobes)
ax.set_xlabel("lists opened (nprobe)")
ax.set_ylabel("true top 10 inside the opened lists")
ax.legend()
save_fig(fig, "03_coverage")
