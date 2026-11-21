"""What the data looks like: exact ground truth, how close the 10th and 11th answers are,
and how much variance the first PCA directions hold."""

import numpy as np
import matplotlib.pyplot as plt
from utils import *
from index import ground_truth

ids, s = ground_truth()  # (500, 100) exact top 100, sorted best first
print("ground truth:", ids.shape)

# ---- the tie at rank 10 ----
gap = s[:, 9] - s[:, 10]
others = lambda w: (s[:, 10:] >= s[:, 9:10] - w).sum(
    1
)  # non-answers close to the 10th answer
stats = {
    "mean sim of 1st / 10th / 11th / 100th": [
        round(float(s[:, k].mean()), 4) for k in (0, 9, 10, 99)
    ],
    "gap 1st-2nd median": float(np.median(s[:, 0] - s[:, 1])),
    "gap 10th-11th median": float(np.median(gap)),
    "gap 10th-11th mean": float(gap.mean()),
    "share of queries with gap below": {
        t: float((gap < t).mean()) for t in (0.0005, 0.001, 0.002, 0.005)
    },
    "non-answers within w of the 10th (median)": {
        w: float(np.median(others(w))) for w in (0.005, 0.01, 0.02)
    },
    "share of the total gap from the top 10% of queries": float(
        np.sort(gap)[-50:].sum() / gap.sum()
    ),
}
with open(os.path.join(RESULTS, "tie_stats.json"), "w") as f:
    json.dump(stats, f, indent=1)
for k, v in stats.items():
    print(f"  {k}: {v}")

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.0))
r = np.arange(1, 31)
lo, hi = np.percentile(s[:, :30], [10, 90], 0)
a.fill_between(r, lo, hi, color="C0", alpha=0.2, label="10th-90th percentile")
a.plot(r, np.median(s[:, :30], 0), ".-", color="C0", label="median")
a.axvline(10.5, color="k", ls="--", lw=0.8)
a.set_xlabel("rank")
a.set_ylabel("cosine similarity")
a.legend()
b.hist(gap, bins=np.linspace(0, 0.02, 41), color="C0")
b.axvline(gap.mean(), color="k", ls="--", lw=0.8, label=f"mean = {gap.mean():.4f}")
b.axvline(
    np.median(gap), color="C3", ls=":", lw=1, label=f"median = {np.median(gap):.4f}"
)
b.set_xticks([0, 0.005, 0.01, 0.015, 0.02])
b.set_xlabel("sim(10th) - sim(11th)")
b.set_ylabel("number of queries")
b.legend()
save_fig(fig, "01_neighbour_gap")

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.0))
gk = s[:, :30] - s[:, 1:31]
a.plot(r, np.median(gk, 0), ".-", color="C0", label="median")
a.fill_between(
    r,
    np.percentile(gk, 25, 0),
    np.percentile(gk, 75, 0),
    color="C0",
    alpha=0.2,
    label="25th-75th percentile",
)
a.plot(
    10,
    np.median(gk[:, 9]),
    "o",
    color="C3",
    label=f"10th to 11th: {np.median(gk[:, 9]):.4f}",
)
a.set_yscale("log")
a.set_xlabel("rank k")
a.set_ylabel("sim(k) - sim(k+1)")
a.legend()
for w, col in ((0.005, "C0"), (0.01, "C1")):
    b.hist(
        others(w),
        bins=np.arange(0, 41) - 0.5,
        histtype="step",
        lw=1.5,
        color=col,
        label=f"within {w} of the 10th (median {np.median(others(w)):.0f})",
    )
b.set_xlabel("non-answers (rank 11-100) close to the 10th answer")
b.set_ylabel("number of queries")
b.legend()
save_fig(fig, "01_tie_gaps")

# what a small estimation error does to recall: true scores + noise, pick the top 10
rng = np.random.default_rng(0)
noise = np.geomspace(1e-4, 0.08, 25)
rec = [
    np.mean(
        [
            (
                (np.argsort(-(s + rng.normal(0, sd, s.shape)), 1)[:, :10] < 10).sum(1)
                / 10
            ).mean()
            for _ in range(5)
        ]
    )
    for sd in noise
]
with open(os.path.join(RESULTS, "tie_noise.json"), "w") as f:
    json.dump({"noise": noise.tolist(), "recall": [float(x) for x in rec]}, f)
for sd in (0.0005, 0.002, 0.015):
    print(f"  error {sd}: recall {np.interp(np.log(sd), np.log(noise), rec):.3f}")


# ---- PCA ----
def pca_eigenvalues():
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(N, 200_000, replace=False))
    x = np.asarray(db_memmap()[idx], dtype=np.float64)
    x -= x.mean(0)
    return np.linalg.eigvalsh(x.T @ x)[::-1]


ev = cached_npy("pca_eigenvalues", pca_eigenvalues)
cum = np.cumsum(ev) / ev.sum()
print(f"  PCA: 16 directions keep {cum[15]:.2f}, 32 keep {cum[31]:.2f}")
fig, ax = plt.subplots(figsize=(6, 3.2))
k = np.arange(1, DIM + 1)
ax.plot(k, cum, color="C0", label="our data")
ax.plot(k, k / DIM, color="grey", ls="--", lw=1, label="uniform")
for kk in (16, 32):
    ax.plot(kk, cum[kk - 1], "o", color="C3", ms=4)
    ax.annotate(
        f"{cum[kk - 1]:.2f}",
        (kk, cum[kk - 1]),
        xytext=(3, -10),
        textcoords="offset points",
        fontsize=8,
    )
ax.set_xlim(1, 64)
ax.set_ylim(0, 1.02)
ax.set_xlabel("number of principal components")
ax.set_ylabel("cumulative explained variance")
ax.legend(loc="lower right")
save_fig(fig, "01_pca_variance")
