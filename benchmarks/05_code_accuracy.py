"""How far each code's estimate is from the true similarity, on the 500 test queries and their
100 true neighbours (residuals against the 16,384 list centres). Also shows why RaBitQ and
TurboQuant rotate first, and puts the measured codes on the tie simulation from 01."""

import numpy as np
import matplotlib.pyplot as plt
from utils import *
from index import ground_truth, centroids, assignments
from codes import PQ, SQ, RaBitQ, AnisoPQ, random_rotation

K = 16384
Cn = centroids(K)
own = assignments(K)[0][:, 0]
Q = load_queries()
gt = ground_truth()[0]

# codes are trained on 500k random rows; the 500 x 100 true neighbours are added at the end
rng = np.random.default_rng(5)
train = np.sort(rng.choice(N, 500_000, replace=False))
rows = np.concatenate([train, gt.ravel()])
uniq = np.unique(rows)
Xs = np.asarray(db_memmap()[uniq])
pos = {r: i for i, r in enumerate(uniq)}
e_id = np.array([pos[r] for r in rows])
e_cl = np.asarray(own[rows])
ent = np.arange(len(train), len(rows)).reshape(500, 100)


def compute():
    codes = {
        "PQ 8 B (16 x 4-bit)": PQ(Xs, Cn, e_id, e_cl, 16, 16),
        "PQ 16 B (32 x 4-bit)": PQ(Xs, Cn, e_id, e_cl, 32, 16),
        "anisotropic PQ 16 B": AnisoPQ(Xs, Cn, e_id, e_cl, 32, 16, 4.0),
        "RaBitQ 12 B": RaBitQ(Xs, Cn, e_id, e_cl),
        "int8 64 B": SQ(Xs, Cn, e_id, e_cl, 8),
    }
    true = np.stack([Xs[e_id[ent[i]]] @ Q[i] for i in range(500)])
    out = {}
    for name, c in codes.items():
        est = np.stack(
            [c.score(Q[i], Cn[e_cl[ent[i]]] @ Q[i], ent[i]) for i in range(500)]
        )
        err = (est - true).ravel()
        top = np.argsort(-est, 1)[:, :10]
        out[name] = dict(
            mean_abs=float(np.abs(err).mean()),
            median_abs=float(np.median(np.abs(err))),
            p90_abs=float(np.percentile(np.abs(err), 90)),
            std=float(err.std()),
            recall_code_only=float(np.mean((top < 10).sum(1) / 10)),
        )
    return out


res = cached_json("code_accuracy", compute)
names = list(res)
for n in names:
    print(
        f"  {n:22s} mean |error| {res[n]['mean_abs']:.4f}   top 10 from the code alone {res[n]['recall_code_only']:.3f}"
    )

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
y = np.arange(len(names))
med = [res[n]["median_abs"] for n in names]
p90 = [res[n]["p90_abs"] for n in names]
a.barh(y, med, color="C0", label="median")
a.errorbar(
    med,
    y,
    xerr=[np.zeros(len(y)), np.subtract(p90, med)],
    fmt="none",
    ecolor="k",
    capsize=3,
    lw=0.8,
    label="90th percentile",
)
a.set_xscale("log")
a.axvline(0.002, color="C3", ls="--", lw=0.8, label="0.002")
a.set_xlabel("|estimated - true similarity|")
a.legend(loc="upper right")
a.set_yticks(y)
a.set_yticklabels([n.replace(" (", "\n(") for n in names])
rc = [res[n]["recall_code_only"] for n in names]
b.barh(y, rc, color="C0")
for i, v in enumerate(rc):
    b.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)
b.set_xlim(0, 1.08)
b.set_xlabel("recall@10 using the code only")
save_fig(fig, "05_code_error")

# the measured codes on top of the noise simulation from 01_data_analysis.py
sim = load_result("tie_noise")
fig, ax = plt.subplots(figsize=(6.2, 3.3))
ax.plot(
    sim["noise"],
    sim["recall"],
    "-",
    color="C0",
    label="simulation: true scores + random noise",
)
for n, m in zip(names, ("s", "^", "D", "v", "o")):
    ax.plot(
        res[n]["std"],
        res[n]["recall_code_only"],
        m,
        color="C3",
        ms=6,
        ls="none",
        label=f"{n} (measured)",
    )
ax.axvline(0.002, color="k", ls="--", lw=0.8)
ax.set_xscale("log")
ax.set_ylim(0, 1.02)
ax.set_xlabel("error of the similarity estimate (standard deviation)")
ax.set_ylabel("recall@10 without re-ranking")
ax.legend(fontsize=7, loc="lower left")
save_fig(fig, "05_tie_noise")

# RaBitQ / TurboQuant idea: after a random rotation every coordinate has the same bell shape
r = Xs[e_id[:200_000]] - Cn[e_cl[:200_000]]
o = r / np.linalg.norm(r, axis=1, keepdims=True)
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 2.8))
for j in range(3):
    a.hist(o[:, j], bins=80, histtype="step", density=True, label=f"dim {j + 1}")
a.legend()
a.set_xlabel("value")
a.set_ylabel("density")
rot = o @ random_rotation(31)
for j in range(3):
    b.hist(rot[:, j], bins=80, histtype="step", density=True)
for v in np.array([-1.5104, -0.4528, 0.4528, 1.5104]) / np.sqrt(
    DIM
):  # TurboQuant 2-bit levels
    b.axvline(v, color="k", ls="--", lw=0.8)
b.set_xlabel("value after rotation")
save_fig(fig, "05_rotation")
