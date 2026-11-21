"""Methods from recent papers, each swapped into the same design: 4096 lists, SOAR spilling,
4-bit PQ 16 B, int8 centres, finer knob grid (score 65.66). One change at a time."""

import numpy as np
import matplotlib.pyplot as plt
from utils import *
from index import assignments, rair
from search import run

base = score(run(4096, "soar", "pq32x4", "int8", fine=True))[0]
tries = [
    ("RAIR spilling", run(4096, "rair", "pq32x4", "int8", fine=True)),
    ("Strict RAIR", run(4096, "srair", "pq32x4", "int8", fine=True)),
    ("Anisotropic PQ", run(4096, "soar", "aniso32x4", "int8", fine=True)),
    ("OPQ", run(4096, "soar", "opq32x4", "int8", fine=True)),
    ("Extended RaBitQ 2-bit", run(4096, "soar", "erabitq2", "int8", fine=True)),
    ("TurboQuant-mse", run(4096, "soar", "turboM2", "int8", fine=True)),
    ("TurboQuant-prod", run(4096, "soar", "turboP2", "int8", fine=True)),
    ("Inverted multi-index", run(65536, "none", "pq32x4", fine=True)),
]
names = [n for n, _ in tries]
scores = [score(r)[0] for _, r in tries]
bar_scores(
    names,
    scores,
    "one change at a time, against 4096 lists + SOAR + 4-bit PQ",
    "07_papers",
    ref=base,
)

# what RAIR does to the lists at K = 16384
K = 16384
own = np.asarray(assignments(K)[0][:, 0])
second = rair(K)[0]
size1 = np.bincount(own, minlength=K)
size2 = size1 + np.bincount(second[second >= 0], minlength=K)
print(
    f"  RAIR gives a second copy to {np.mean(second >= 0) * 100:.0f}% of the vectors;"
    f" list size mean {size2.mean():.0f}, min {size2.min()}, max {size2.max()}"
)
fig, ax = plt.subplots(figsize=(6, 3.2))
bins = np.linspace(0, np.percentile(size2, 99.5), 60)
ax.hist(size1, bins=bins, color="C0", alpha=0.6, label="no spilling")
ax.hist(size2, bins=bins, color="C1", alpha=0.6, label="RAIR spilling")
ax.axvline(
    N / K, color="k", ls="--", lw=0.8, label=f"{N // 10**6}M / {K} = {N / K:.0f}"
)
ax.set_xlabel("list size (vectors)")
ax.set_ylabel("number of lists")
ax.legend()
save_fig(fig, "07_list_sizes")


# ---- is the multi-index right to treat the two halves separately? ----
# If the left and right half were independent, cell (i, j) would get about N * p(i) * p(j)
# vectors. Compare the real cell sizes with that, and measure how much knowing the left
# half tells about the right one (mutual information, out of a maximum of 8 bits).
def imi_cells():
    from search import MultiIndex

    return np.diff(MultiIndex(load_db()).offs)


sizes = cached_npy("imi_cell_sizes", imi_cells).reshape(256, 256).astype(np.float64)
p = sizes / sizes.sum()
pl, pr = p.sum(1), p.sum(0)
expected = N * np.outer(pl, pr)
nz = p > 0
mi = float((p[nz] * np.log2(p[nz] / np.outer(pl, pr)[nz])).sum())
empty_real = float((sizes == 0).mean())
empty_indep = float(
    np.exp(-expected).mean()
)  # chance a cell is empty if the halves were independent
top = np.sort(sizes.ravel())[::-1]
stats = {
    "mutual information (bits, max 8)": mi,
    "empty cells, real": empty_real,
    "empty cells if independent": empty_indep,
    "share of vectors in the fullest 1% of cells, real": float(top[:655].sum() / N),
    "same, if independent": float(np.sort(expected.ravel())[::-1][:655].sum() / N),
}
with open(os.path.join(RESULTS, "imi_independence.json"), "w") as f:
    json.dump(stats, f, indent=1)
for k, v in stats.items():
    print(f"  {k}: {v:.3f}")

fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.3))
bins = np.concatenate([[0, 1], np.geomspace(1, sizes.max() + 1, 40)[1:]])
a.hist(
    sizes.ravel(), bins=bins, histtype="step", lw=1.5, color="C0", label="real cells"
)
a.hist(
    expected.ravel(),
    bins=bins,
    histtype="step",
    lw=1.5,
    color="C1",
    label="if the halves were independent",
)
a.set_xscale("symlog", linthresh=1)
a.set_yscale("log")
a.set_xlabel("vectors in one cell (65,536 cells)")
a.set_ylabel("number of cells")
a.legend(loc="upper left")
im = b.imshow(np.log10(sizes[:64, :64] + 1), cmap="viridis", interpolation="nearest")
b.set_xlabel("right-half centre (first 64)")
b.set_ylabel("left-half centre (first 64)")
b.grid(False)
fig.colorbar(im, ax=b, label="log10(vectors + 1)")
save_fig(fig, "07_imi_cells")
