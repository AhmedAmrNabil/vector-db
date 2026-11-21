"""Store border vectors in a second list. 4096 lists, PQ 16 B, exact routing:
no spilling vs second-nearest centre (SPANN) vs SOAR. Also a 2-D toy picture of how
SPANN, SOAR and RAIR pick the second list."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from utils import *
from search import run

runs = [("none", "no spilling"), ("second", "2nd nearest (SPANN)"), ("soar", "SOAR")]
scores = [score(run(4096, spill, "pq16"))[0] for spill, _ in runs]
bar_scores([label for _, label in runs], scores, "4096 lists, PQ 16 B", "04_spilling")


# ---- 2-D toy example of the three rules (same formulas as index.py) ----
rng = np.random.default_rng(3)
g = np.stack(np.meshgrid(np.arange(5), np.arange(5)), -1).reshape(-1, 2).astype(float)
C2 = g + rng.normal(0, 0.28, g.shape)  # 25 centres on a jittered grid


def d2(x):
    return ((C2 - x) ** 2).sum(1)


def spann(x):
    o = np.argsort(d2(x))
    return o[0], o[1]


def soar(x, lam=1.0):
    o = np.argsort(d2(x))
    r = x - C2[o[0]]
    loss = d2(x) + lam * ((C2 - x) @ r) ** 2 / (r @ r)
    loss[o[0]] = np.inf
    return o[0], int(np.argmin(loss))


def rair(x, lam=0.5):
    o = np.argsort(d2(x))[:10]
    r = C2[o[0]] - x
    R = C2[o] - x
    a = int(np.argmin((R * R).sum(1) + lam * (R @ r)))
    return o[0], (None if a == 0 else int(o[a]))


xs = np.linspace(-0.6, 4.6, 420)
X, Y = np.meshgrid(xs, xs)
P = np.stack([X.ravel(), Y.ravel()], 1)
cell = np.argmin(((P[:, None] - C2[None]) ** 2).sum(2), 1).reshape(X.shape)
RAD = 0.45


def coverage(x, lists):
    """Share of queries near x (inside the circle) that would find x opening one list."""
    near = ((P - x) ** 2).sum(1) <= RAD**2
    ok = np.isin(cell.ravel(), [l for l in lists if l is not None])
    return (ok & near).sum() / near.sum()


# a border vector where the three rules disagree, and an inner one where RAIR makes no copy
best = None
for _ in range(20000):
    x = rng.uniform(0.8, 3.2, 2)
    picks = [spann(x)[1], soar(x)[1], rair(x)[1]]
    dd = np.sort(np.sqrt(d2(x)))
    if picks[2] is None or len(set(picks)) < 3 or dd[1] - dd[0] > 0.12:
        continue
    cov = [coverage(x, f(x)) for f in (spann, soar, rair)]
    if cov[0] < cov[1] <= cov[2] and (best is None or cov[2] - cov[0] > best[1]):
        best = (x, cov[2] - cov[0])
x = best[0]
for _ in range(20000):
    xi = rng.uniform(0.8, 3.2, 2)
    if (
        rair(xi)[1] is None
        and spann(xi)[0] == spann(x)[0]
        and coverage(xi, rair(xi)) > 0.97
    ):
        break

fig, axs = plt.subplots(1, 4, figsize=(11, 3.2))
for ax, (title, v, f) in zip(
    axs,
    [
        ("SPANN: 2nd nearest", x, spann),
        ("SOAR", x, soar),
        ("RAIR", x, rair),
        ("RAIR, inner vector", xi, rair),
    ],
):
    first, second = f(v)
    ax.imshow(
        cell % 2,
        origin="lower",
        extent=(xs[0], xs[-1], xs[0], xs[-1]),
        cmap=ListedColormap(["#f4f4f4", "#e6e6e6"]),
        interpolation="nearest",
    )
    ax.contour(
        X, Y, cell, levels=np.arange(len(C2) + 1) - 0.5, colors="grey", linewidths=0.5
    )
    ok = np.isin(cell, [l for l in (first, second) if l is not None])
    ax.contourf(X, Y, ok.astype(float), levels=[0.5, 1.5], colors=["C2"], alpha=0.25)
    ax.plot(C2[:, 0], C2[:, 1], "kx", ms=5)
    ax.plot(*C2[first], "kx", ms=9, mew=2)
    ax.annotate("", v, C2[first], arrowprops=dict(arrowstyle="->", lw=1.2))
    if second is not None:
        ax.plot(*C2[second], "x", color="C3", ms=9, mew=2)
        ax.plot([v[0], C2[second][0]], [v[1], C2[second][1]], "--", color="C3", lw=1)
    ax.add_patch(plt.Circle(v, RAD, fill=False, ls=":", lw=1))
    ax.plot(*v, "o", color="C3", ms=5)
    ax.set_title(title, fontsize=9)
    ax.text(
        0.03,
        0.03,
        f"covered: {coverage(v, (first, second)) * 100:.0f}%"
        + ("" if second is not None else "\n(no copy)"),
        transform=ax.transAxes,
        fontsize=8,
        bbox=dict(fc="white", ec="grey", lw=0.5),
    )
    m = (C2[first] + v) / 2
    ax.set_xlim(m[0] - 1.25, m[0] + 1.25)
    ax.set_ylim(m[1] - 1.25, m[1] + 1.25)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.grid(False)
save_fig(fig, "04_spill_rules_toy")
