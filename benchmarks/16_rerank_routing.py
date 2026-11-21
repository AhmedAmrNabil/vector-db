"""Cheaper re-rank and cheaper routing, on top of the short-codes-first scan of 15_prefix_scan.py
(8-byte prefix, refine max(R, 5000, 10% of the scanned entries), R = max(200, 0.3% of n)).

Re-rank (E3): an int8 copy of the database (64 B per row, one lowest value and step per dimension).
  The R candidates are scored on it, and only the best F are read in float32 for the final order.
  Per candidate: 4 B id + 64 B read + 64 B compared, against 4 + 256 + 256 before.
Routing (E4): the centres of the chosen branches are ranked by their 16-byte PQ codes + a norm.
  nb = 1 stores the norm as one byte (between the lowest and the highest norm) instead of four.
  h < 1 scores every centre with the first 8 bytes of its code and reads the other 8 bytes only for
  the best share h (at least 8 * 320 centres, the most the re-checks can reach).

A version fixes (nb, h, re-rank) for every knob, so the knob still only sets eps. The first version
is exactly the version 15_prefix_scan.py chose, so its scores must repeat that script's numbers.
Run once per query set: (no flag), --queryset 1234, --queryset 77, --queryset 2024.
"""

import os
import sys
import json
import numpy as np
from utils import *
from index import ground_truth, centroids, build_lists
from codes import get_code
from search import TwoLevelRouter, open_lists

K, MAXP, M, META = 16384, 320, 32, 40
KNOBS = list(range(6, 71, 2)) + list(range(72, 121, 4))
HEADER = 64 * 4 * 2  # lowest value and step of each of the 64 numbers
MULT = 8
SETS = ("", "_b1234", "_b77", "_b2024")
MARGIN = 0.004
MB, G, W0 = 8, 0.1, 5000  # the scan chosen by 15_prefix_scan.py --floor

ROUTES = [(4, 1.0), (1, 1.0), (1, 0.5), (1, 0.25)]  # (norm bytes, share of centres fully scored)
RERANKS = [("f32", 200, 0.003, 0)]  # (kind, R floor, R share, F)
for rmin in (200, 400):
    for share in (0.003, 0.006):
        for F in (20, 40):
            RERANKS.append(("i8", rmin, share, F))
# --frule: routing fixed at nb = 1, h = 0.5, and the float32 pass grows with the pool:
# kind "i8f" reads F = max(40, ceil(F% * candidates)) rows in float32 (F is a percentage here).
FRULE = "--frule" in sys.argv
if FRULE:
    ROUTES = [(1, 0.5)]
    RERANKS = [("f32", 200, 0.003, 0), ("i8", 400, 0.003, 40)]
    for rmin in (300, 400):
        for pct in (10, 20, 35):
            RERANKS.append(("i8f", rmin, 0.003, pct))
RESULT = "rerank_frule" if FRULE else "rerank_routing"
VERSIONS = [(nb, h) + r for nb, h in ROUTES for r in RERANKS]


def vname(v):
    nb, h, kind, rmin, share, F = v
    return f"nb{nb}_h{h}_{kind}_r{rmin}_s{share}" + (f"_F{F}" if F else "")


def pack(c):
    c = c.astype(np.uint8)
    return c[:, 0::2] | (c[:, 1::2] << 4)


def byte_table(lut):
    b = np.arange(256)
    return (lut[0::2][:, b & 15] + lut[1::2][:, b >> 4]).astype(np.float32)


def int8_db(X):
    """The database as uint8, one lowest value and one step per dimension (cache/db_int8.npy)."""
    def bounds():
        lo, hi = np.full(DIM, np.inf), np.full(DIM, -np.inf)
        for a in range(0, N, 2_000_000):
            x = np.asarray(X[a:a + 2_000_000])
            lo, hi = np.minimum(lo, x.min(0)), np.maximum(hi, x.max(0))
        return np.stack([lo, (hi - lo) / 255])

    lo, step = cached_npy("db_int8_bounds", bounds)

    def codes():
        out = np.empty((N, DIM), np.uint8)
        for a in range(0, N, 2_000_000):
            x = np.asarray(X[a:a + 2_000_000], dtype=np.float64)
            out[a:a + 2_000_000] = np.clip(np.rint((x - lo) / step), 0, 255)
        return out

    return cached_npy("db_int8", codes), lo, step


def compute():
    X = db_memmap()
    X8, lo8, step8 = int8_db(X)
    Cn = centroids(K)
    e_id, e_cl, offs = build_lists(K, "rair")
    code = get_code("aniso32x4", K, "rair", X, Cn, e_id, e_cl)
    router = TwoLevelRouter(Cn)
    top = router.top.astype(np.float64)
    t2 = (top**2).sum(1).astype(np.float32)
    cn2 = (Cn.astype(np.float64) ** 2).sum(1).astype(np.float32)
    nlo, nstep = cn2.min(), (cn2.max() - cn2.min()) / 255
    cn2_1b = (nlo + nstep * np.rint((cn2 - nlo) / nstep)).astype(np.float32)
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
        ccum = np.cumsum(ctable[np.arange(M // 2), cent_codes], 1, dtype=np.float32)
        cfull, cpre = ccum[:, 15], ccum[:, 7]
        q8 = q * step8
        q8c = float(q @ lo8)
        truth = set(gt[qi].tolist())
        scored = {}
        for knob in KNOBS:
            b = router.branches(knob)
            pool = np.concatenate([members[i] for i in order[:b]])
            for nb, h in ROUTES:
                norm = cn2 if nb == 4 else cn2_1b
                if h == 1.0:
                    ranked = pool[np.argsort(norm[pool] - 2 * cfull[pool], kind="stable")]
                    refined = len(pool)
                else:
                    pre = pool[np.argsort(norm[pool] - 2 * cpre[pool], kind="stable")]
                    refined = min(len(pool), max(MULT * MAXP, int(np.ceil(h * len(pool)))))
                    head = pre[:refined]
                    head = head[np.argsort(norm[head] - 2 * cfull[head], kind="stable")]
                    ranked = np.concatenate([head, pre[refined:]])
                cand = ranked[: MULT * MAXP]
                qc = Cn[cand].astype(np.float64) @ q
                w, pos = open_lists(1 + cn2[cand] - 2 * qc, MULT, knob / 100, MAXP)
                lists, qcs = cand[pos], qc[pos]
                for c, x in zip(lists.tolist(), qcs):
                    if c not in scored:
                        cc = pack(np.asarray(code.codes[offs[c] : offs[c + 1]]))
                        cum = np.cumsum(dtable[np.arange(M // 2), cc], 1, dtype=np.float32)
                        scored[c] = (cum[:, 15] + np.float32(x), cum[:, MB - 1] + np.float32(x))
                ll = lists.tolist()
                full = np.concatenate([scored[c][0] for c in ll])
                pre_s = np.concatenate([scored[c][1] for c in ll])
                ent = np.concatenate([np.arange(offs[c], offs[c + 1]) for c in ll])
                n = len(full)
                code_bytes = 16 if h == 1.0 else 8
                route_read = (
                    META + HEADER + router.T * (64 + 4) + b * 16
                    + len(pool) * (code_bytes + nb) + (0 if h == 1.0 else refined * 8)
                    + router.cb_bytes + w * ROW_BYTES + len(lists) * 16 + router.cb_bytes
                )
                route_dist = (
                    router.T * 64 + router.cb_bytes
                    + len(pool) * code_bytes + (0 if h == 1.0 else refined * 8)
                    + w * ROW_BYTES + router.cb_bytes
                )
                norms = 4 * router.T + nb * len(pool) + 4 * w
                for kind, rmin, share, F in RERANKS:
                    R = max(rmin, int(np.ceil(share * n)))
                    wn = min(n, max(R, W0, int(np.ceil(G * n))))
                    idx = np.argpartition(-pre_s, wn - 1)[:wn] if wn < n else np.arange(n)
                    scan = n * MB + len(idx) * (16 - MB)
                    s = full[idx]
                    keep = min(len(idx), R)
                    be = np.argpartition(-s, keep - 1)[:keep] if keep < len(idx) else np.arange(len(idx))
                    be = idx[be]
                    be = be[np.lexsort((ent[be], -full[be]))]
                    ids = e_id[ent[be]].astype(np.int64)
                    _, first = np.unique(ids, return_index=True)
                    rows = ids[np.sort(first)][:R]  # best first
                    Fe = max(40, int(np.ceil(F / 100 * len(rows)))) if kind == "i8f" else F
                    if kind == "f32" or len(rows) <= Fe:
                        exact_rows, r8 = np.sort(rows), 0
                    else:
                        s8 = X8[rows].astype(np.float32) @ q8.astype(np.float32) + q8c
                        top_f = np.argpartition(-s8, Fe - 1)[:Fe]
                        exact_rows, r8 = np.sort(rows[top_f]), len(rows)
                    ex = np.asarray(X[exact_rows]).astype(np.float64) @ q
                    best = exact_rows[np.lexsort((exact_rows, -ex))[:10]]
                    read = (
                        route_read + scan + keep * 4
                        + (HEADER if r8 else 0) + r8 * DIM + len(exact_rows) * ROW_BYTES
                    )
                    dist = route_dist + scan + r8 * DIM + len(exact_rows) * ROW_BYTES
                    v = vname((nb, h, kind, rmin, share, F))
                    a = acc.setdefault(v, {}).setdefault(knob, np.zeros(6))
                    a += [
                        len(truth & set(best.tolist())) / 10,
                        read + 100 * (dist + norms) / 256,
                        len(lists),
                        n,
                        len(rows),
                        len(exact_rows),
                    ]
        if qi % 50 == 0:
            print("  query", qi, flush=True)
    nq = len(Qs)
    return {
        name: [
            dict(
                nprobe=k,
                recall=float(v[0] / nq),
                cost=float(v[1] / nq),
                lists=float(v[2] / nq),
                scanned=float(v[3] / nq),
                R=float(v[4] / nq),
                exact=float(v[5] / nq),
            )
            for k, v in d.items()
        ]
        for name, d in acc.items()
    }


def plan_for(T):
    plan = []
    for t in TARGETS:
        ok = [k for k in KNOBS if (T[""][k]["recall"] + T["_b1234"][k]["recall"]) / 2 >= t + MARGIN]
        plan.append(min(ok, key=lambda k: T[""][k]["cost"] + T["_b1234"][k]["cost"]) if ok else None)
    return plan


def score_plan(T, plan, s):
    pts = []
    for t in TARGETS:
        reach = [T[s][k]["cost"] for k in plan if k is not None and T[s][k]["recall"] >= t]
        pts.append(10 * np.log10(min(reach)) if reach else 98.52)
    return float(np.mean(pts)), pts


def pick_and_score(all_sets):
    out = []
    for v in VERSIONS:
        name = vname(v)
        T = {s: {r["nprobe"]: r for r in all_sets[s][name]} for s in SETS}
        plan = plan_for(T)
        out.append((name, plan, {s: score_plan(T, plan, s) for s in SETS}))
    out.sort(key=lambda o: o[2][""][0] + o[2]["_b1234"][0])
    print(f"{'version':36s} {'5':>6s} {'1234':>6s} | {'77':>6s} {'2024':>6s} {'held':>6s}")
    for name, plan, sc in out:
        held = (sc["_b77"][0] + sc["_b2024"][0]) / 2
        print(f"{name:36s} {sc[''][0]:6.2f} {sc['_b1234'][0]:6.2f} | {sc['_b77'][0]:6.2f} {sc['_b2024'][0]:6.2f} {held:6.2f}")
    name, plan, sc = out[0]
    print("\nchosen on test_5 + test_1234:", name, "knobs", plan)
    for s in SETS:
        print(f"  test{s.replace('_b', '_') or '_5'}: {sc[s][0]:.2f}", [round(float(p), 2) for p in sc[s][1]])
    print(f"  held-out mean {(sc['_b77'][0] + sc['_b2024'][0]) / 2:.2f}")


if __name__ == "__main__":
    print(f"query set: test_{QSET or 5}_500, {NQ} queries, {len(VERSIONS)} versions", flush=True)
    tag = (f"_q{NQ}" if NQ != 500 else "") + QSET_TAG.replace("_", "_b")
    result = cached_json(RESULT + tag, compute)
    report("base (= 15_prefix_scan --floor choice)", result[vname(VERSIONS[0])])
    best = min(result, key=lambda k: score(result[k])[0])
    report(f"best on this set: {best}", result[best])
    if NQ == 500:
        paths = {s: os.path.join(RESULTS, RESULT + s + ".json") for s in SETS}
        if all(os.path.exists(p) for p in paths.values()):
            pick_and_score({s: json.load(open(p)) for s, p in paths.items()})
