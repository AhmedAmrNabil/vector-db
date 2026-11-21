"""Adaptive probing: open every list whose centre is within (1 + eps) of the nearest one,
so easy queries open a few lists and hard ones open many. eps * 100 becomes the knob."""

import numpy as np
import matplotlib.pyplot as plt
from utils import *
from index import centroids
from search import run

pairs = [
    (
        "4096 lists, RAIR, anisotropic PQ, int8 centres",
        run(4096, "rair", "aniso32x4", "int8", fine=True),
        run(4096, "rair", "aniso32x4", "int8", fine=True, adaptive=True),
    ),
    (
        "16384 lists, RAIR, anisotropic PQ, PQ centres",
        run(16384, "rair", "aniso32x4", "pq4", fine=True),
        run(16384, "rair", "aniso32x4", "pq4", fine=True, adaptive=True),
    ),
]
for name, fixed, adaptive in pairs:
    print(
        f"  {name}: fixed nprobe {score(fixed)[0]:.2f} -> adaptive {score(adaptive)[0]:.2f}"
    )


# how many lists would each query open? (exact centre distances, capped at 320)
def counts():
    q = load_queries()
    C = centroids(16384).astype(np.float32)
    d = np.maximum((q * q).sum(1)[:, None] - 2 * q @ C.T + (C * C).sum(1)[None], 0)
    d.sort(1)
    ratio = d / d[:, :1]
    return {
        str(e): np.minimum((ratio <= 1 + e).sum(1), 320).tolist()
        for e in (0.10, 0.27, 0.50)
    }


cnt = cached_json("adaptive_counts", counts)
fig, ax = plt.subplots(figsize=(6, 3.2))
for (e, n), col in zip(cnt.items(), ("C0", "C1", "C2")):
    n = np.array(n)
    print(f"  eps {e}: median {np.median(n):.0f} lists, mean {n.mean():.1f}")
    ax.hist(
        n,
        bins=np.unique(np.geomspace(1, 330, 30).astype(int)),
        histtype="step",
        lw=1.5,
        color=col,
        label=f"eps = {float(e):.2f} (mean {n.mean():.1f})",
    )
ax.set_xscale("log")
ax.set_xlabel("lists opened per query")
ax.set_ylabel("number of queries")
ax.legend()
save_fig(fig, "08_adaptive_counts")
