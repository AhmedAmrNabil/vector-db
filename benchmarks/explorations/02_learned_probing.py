"""Learned adaptive early termination (LAET, Li & Zhang, SIGMOD 2020): instead of the fixed rule
"open every list within (1 + eps) of the nearest", train a small model that predicts how many lists
this query needs, from the distances routing already computed. The query opens m x prediction
lists; m is the knob. Trained on the second query set (seed 1234), tested on the usual 500.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from utils import *
from index import ground_truth, centroids, assignments, rair, build_lists
from codes import get_code
from search import PQRouter, sweep, RERANKS_FINE

K, MAXP = 16384, 320
Cn = centroids(K)
cn2 = (Cn * Cn).sum(1)
router = PQRouter(Cn, 32, 4)
own = np.asarray(assignments(K)[0][:, 0])
second = rair(K)[0]
POS = (1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64, 96, 128)


def features(dq):
    """Only things routing already computed: how fast the distance to the next centres grows."""
    d = np.maximum(dq, 1e-9)
    ratios = [np.log(d[min(k, len(d) - 1)] / d[0]) for k in POS]
    within = [
        np.log1p((d <= (1 + e) * d[0]).sum()) for e in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8)
    ]
    return np.array([np.log(d[0])] + ratios + within)


def lists_needed(order, ids):
    """Fewest lists (in routing order) that contain all 10 true answers (own list or RAIR copy)."""
    rank = {c: i for i, c in enumerate(order.tolist())}
    need = 0
    for v in ids:
        r = min(
            rank.get(int(own[v]), MAXP),
            rank.get(int(second[v]), MAXP) if second[v] >= 0 else MAXP,
        )
        need = max(need, r + 1)
    return min(need, MAXP + 1)


def table(Q, gt):
    F, y = [], []
    for q, ids in zip(Q, gt):
        order = router(q, MAXP)
        F.append(features(np.sort(router.approx(q) + 1)[:MAXP]))
        y.append(lists_needed(order, ids))
    return np.array(F), np.array(y)


def train_data():
    gt_b = os.path.join(ROOT, "experiments", "out", "gt100_ids_1234.npy")
    if not os.path.exists(os.path.join(CACHE, "gt_ids_1234.npy")):
        os.link(gt_b, os.path.join(CACHE, "gt_ids_1234.npy"))
    QB = load_queries(os.path.join(ROOT, "test_1234_500_emb_64.dat"))
    F, y = table(QB, np.load(os.path.join(CACHE, "gt_ids_1234.npy"))[:, :10])
    return np.concatenate([F, y[:, None]], 1)


tr = cached_npy("laet_train_paid_1234", train_data)
model = GradientBoostingRegressor(
    n_estimators=60, max_depth=3, learning_rate=0.1, random_state=0
)
model.fit(tr[:, :-1], np.log2(tr[:, -1]))
nodes = sum(t[0].tree_.node_count for t in model.estimators_)
model_bytes = nodes * 12  # feature id, threshold and value per node, read every query
print(f"  model: 60 trees, {nodes} nodes, {model_bytes} bytes read per query")

FA, yA = table(load_queries()[:NQ], ground_truth()[0][:NQ, :10])
pred = model.predict(FA)
corr_model = np.corrcoef(pred, np.log2(yA))[0, 1]
corr_eps = np.corrcoef(FA[:, len(POS) + 1 + 3], np.log2(yA))[
    0, 1
]  # lists within (1 + 0.3) d1
print(
    f"  correlation with the true log2(lists needed): model {corr_model:.2f}, eps=0.3 rule {corr_eps:.2f}"
)

MULTS = np.geomspace(0.05, 40, 45)


def probes(qi, dq):
    want = 2 ** pred[qi]
    return [
        (round(float(m), 4), int(np.clip(np.ceil(m * want), 1, min(MAXP, len(dq)))))
        for m in MULTS
    ]


def compute():
    X = load_db()
    e_id, e_cl, offs = build_lists(K, "rair")
    code = get_code("aniso32x4", K, "rair", X, Cn, e_id, e_cl)
    with timer("sweep learned probing"):
        return sweep(
            X,
            load_queries()[:NQ],
            ground_truth()[0][:NQ, :10],
            Cn,
            e_id,
            offs,
            code,
            router,
            [MAXP],
            RERANKS_FINE,
            probes=probes,
            extra=model_bytes * UNIT,
        )


name = "ivf16384_rair_aniso32x4_pq4_learned_paid" + (f"_q{NQ}" if NQ != 500 else "")
learned = cached_json(name, compute)
final = load_result(
    "ivf16384_rair_aniso32x4_pq4_fine_paid" + (f"_q{NQ}" if NQ != 500 else "")
)
report("eps rule (final design)", final)
report("learned probing (LAET)", learned)

fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.4))
a.scatter(np.log2(yA), pred, s=6, alpha=0.5)
a.plot([0, 9], [0, 9], "k-", lw=0.8)
a.set_xlabel("log2(lists really needed for all 10)")
a.set_ylabel("log2(predicted)")
a.set_title(f"correlation {corr_model:.2f}", fontsize=9)
x = range(len(TARGETS))
for lab, rr, m in (("eps rule", final, "o"), ("learned", learned, "s")):
    b.plot(x, score(rr)[1], marker=m, ms=4, label=f"{lab} ({score(rr)[0]:.2f})")
b.set_xticks(list(x))
b.set_xticklabels([f"{t:.2f}" for t in TARGETS])
b.set_xlabel("recall target")
b.set_ylabel("points = 10 log10(cost)")
b.legend()
save_fig(fig, "explore_02_learned_probing")
