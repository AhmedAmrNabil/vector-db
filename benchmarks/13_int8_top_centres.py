"""Scalar quantization on the first level: the 256 top centres stored as int8 (64 B) instead of float32 (256 B).
This step only has to put the branches in a rough order, so it doesn't need the exact values.
Two versions: everything else as in 12_two_level.py, and with 8 re-checks per list and a pool of R.
Run with --queryset N for each of 1234, 77, 2024. Once all four sets are done it picks the knobs and prints the scores.
"""

import os
import numpy as np
from utils import *
from index import ground_truth, centroids, build_lists
from codes import get_code
from search import TwoLevelRouter, open_lists

K, MAXP, M, META = 16384, 320, 32, 40
KNOBS = list(range(6, 71)) + list(range(72, 121, 2))
HEADER = 64 * 4 * 2  # lowest value and step of each of the 64 numbers
VERSIONS = {
    "int8": (4, 2),
    "int8_r8_poolR": (8, 1),
}  # name: re-checks per list, pool as a multiple of R
SAVE_TO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SETS = ("", "_b1234", "_b77", "_b2024")
MARGIN = 0.004


def pack(c):
    c = c.astype(np.uint8)
    return c[:, 0::2] | (c[:, 1::2] << 4)


def byte_table(lut):
    b = np.arange(256)
    return (lut[0::2][:, b & 15] + lut[1::2][:, b >> 4]).astype(np.float32)


def compute():
    X = db_memmap()
    Cn = centroids(K)
    e_id, e_cl, offs = build_lists(K, "rair")
    code = get_code("aniso32x4", K, "rair", X, Cn, e_id, e_cl)
    router = TwoLevelRouter(Cn)
    top = router.top.astype(np.float64)
    t2 = (top**2).sum(1).astype(np.float32)
    cn2 = (Cn.astype(np.float64) ** 2).sum(1).astype(np.float32)
    # branches stay as they are: each centre belongs to its nearest top centre
    owner = np.argmin(t2[None] - 2 * Cn @ router.top.T, 1)
    members = [np.where(owner == i)[0] for i in range(router.T)]
    lo = top.min(0)
    step = (top.max(0) - lo) / 255
    top_i8 = np.rint((top - lo) / step)
    cent_codes = pack(router.codes)
    Qs, gt = load_queries()[:NQ], ground_truth(tag=QSET_TAG)[0][:NQ, :10]
    acc = {}
    for qi, q0 in enumerate(Qs):
        q = (q0 / np.linalg.norm(q0)).astype(np.float64)
        order = np.argsort(t2 - 2 * (top_i8 @ (q * step) + q @ lo), kind="stable")
        ctable = byte_table(
            np.einsum("mkd,md->mk", router.cb.astype(np.float64), q.reshape(M, 2))
        )
        dtable = byte_table(
            np.einsum("mkd,md->mk", code.cb.astype(np.float64), q.reshape(M, 2))
        )
        approx = cn2 - 2 * ctable[np.arange(M // 2), cent_codes].sum(
            1, dtype=np.float32
        )
        truth = set(gt[qi].tolist())
        scored = {}
        for knob in KNOBS:
            b = router.branches(knob)
            pool = np.concatenate([members[i] for i in order[:b]])
            ranked = pool[np.argsort(approx[pool], kind="stable")]
            for name, (mult, pool_size) in VERSIONS.items():
                cand = ranked[: mult * MAXP]
                qc = Cn[cand].astype(np.float64) @ q
                w, pos = open_lists(1 + cn2[cand] - 2 * qc, mult, knob / 100, MAXP)
                lists, qcs = cand[pos], qc[pos]
                for c, x in zip(lists.tolist(), qcs):
                    if c not in scored:
                        cc = pack(np.asarray(code.codes[offs[c] : offs[c + 1]]))
                        scored[c] = dtable[np.arange(M // 2), cc].sum(
                            1, dtype=np.float32
                        ) + np.float32(x)
                s = np.concatenate([scored[c] for c in lists.tolist()])
                ent = np.concatenate(
                    [np.arange(offs[c], offs[c + 1]) for c in lists.tolist()]
                )
                n = len(s)
                R = max(200, int(np.ceil(0.003 * n)))
                keep = min(n, pool_size * R)
                best_e = (
                    np.argpartition(-s, keep - 1)[:keep] if keep < n else np.arange(n)
                )
                best_e = best_e[np.lexsort((ent[best_e], -s[best_e]))]
                ids = e_id[ent[best_e]].astype(np.int64)
                _, first = np.unique(ids, return_index=True)
                rows = np.sort(ids[np.sort(first)][:R])
                ex = np.asarray(X[rows]).astype(np.float64) @ q
                best = rows[np.lexsort((rows, -ex))[:10]]
                read = (
                    META
                    + HEADER
                    + router.T * (64 + 4)
                    + b * 16
                    + len(pool) * 20
                    + router.cb_bytes
                    + w * ROW_BYTES
                    + len(lists) * 16
                    + router.cb_bytes
                    + n * 16
                    + keep * 4
                    + len(rows) * ROW_BYTES
                )
                dist = (
                    router.T * 64
                    + router.cb_bytes
                    + len(pool) * 16
                    + w * ROW_BYTES
                    + router.cb_bytes
                    + n * 16
                    + len(rows) * ROW_BYTES
                )
                norms = 4 * (
                    router.T + len(pool) + w
                )  # each comparison also pays for the norm it uses
                a = acc.setdefault(name, {}).setdefault(knob, np.zeros(10))
                a += [
                    len(truth & set(best.tolist())) / 10,
                    read + 100 * dist / 256,
                    read + 100 * (dist + norms) / 256,
                    read,
                    dist,
                    len(lists),
                    n,
                    len(rows),
                    w,
                    len(pool),
                ]
        if qi % 100 == 0:
            print("  query", qi, flush=True)
    nq = len(Qs)
    return {
        name: [
            dict(
                nprobe=k,
                recall=float(v[0] / nq),
                cost=float(v[1] / nq),
                cost_norms=float(v[2] / nq),
                bytes_read=float(v[3] / nq),
                dist_bytes=float(v[4] / nq),
                lists=float(v[5] / nq),
                scanned=float(v[6] / nq),
                R=float(v[7] / nq),
                rechecked=float(v[8] / nq),
                centres_scored=float(v[9] / nq),
                branches=min(256, 3 * k),
            )
            for k, v in d.items()
        ]
        for name, d in acc.items()
    }


def pick_and_score(all_sets):
    """Knobs from test_5 and test_1234 together with recall >= target + margin, then scored on every set."""
    for name in VERSIONS:
        T = {s: {r["nprobe"]: r for r in all_sets[s][name]} for s in SETS}
        plan = []
        for t in TARGETS:
            ok = [
                k
                for k in KNOBS
                if (T[""][k]["recall"] + T["_b1234"][k]["recall"]) / 2 >= t + MARGIN
            ]
            plan.append(
                min(
                    ok,
                    key=lambda k: T[""][k]["cost_norms"] + T["_b1234"][k]["cost_norms"],
                )
            )
        print(name, "knobs", plan)
        scores = {}
        for s in SETS:
            pts = []
            for t in TARGETS:
                reach = [T[s][k]["cost_norms"] for k in plan if T[s][k]["recall"] >= t]
                pts.append(10 * np.log10(min(reach)) if reach else 98.52)
            scores[s] = float(np.mean(pts))
            print(
                f"  test{s.replace('_b', '_') or '_5'}: {scores[s]:.2f}",
                [round(float(p), 1) for p in pts],
                [round(T[s][k]["recall"], 4) for k in plan],
            )
        print(f"  held-out mean {(scores['_b77'] + scores['_b2024']) / 2:.2f}")


name = "int8_top" + QSET_TAG.replace("_", "_b")
result = cached_json(name, compute, folder=SAVE_TO)
for version, rows in result.items():
    report(version, [dict(r, cost=r["cost_norms"]) for r in rows])
paths = {s: os.path.join(SAVE_TO, "int8_top" + s + ".json") for s in SETS}
if all(os.path.exists(p) for p in paths.values()):
    pick_and_score({s: json.load(open(p)) for s, p in paths.items()})
