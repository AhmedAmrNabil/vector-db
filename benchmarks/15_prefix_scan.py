"""Short codes first, on the final design of 13_int8_top_centres.py (int8 top centres, 8 re-checks
per list, pool of R).

Each list stores its 16-byte code split in two files: the first mb bytes (the first 2*mb of the 32
4-bit pieces) and the other 16 - mb bytes. A query scores every entry of its opened lists with the
first part only, keeps the best share g of them, reads the second part for those alone and gives
them their full score. The pool of R is then taken from the fully scored entries, as before.

A version fixes (mb, g, scaling, R floor) for every knob, so the knob still means one thing (eps).
Versions are picked on test_5 + test_1234 and scored on test_77 + test_2024, like 14_final_tables.py.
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
HEADER = 64 * 4 * 2
MULT = 8  # re-checks per list
SETS = ("", "_b1234", "_b77", "_b2024")
MARGIN = 0.004

# (prefix bytes, refined share, scale the prefix sum by 16/mb, R floor, refined floor W0);
# mb = 16 is the base design. The refined set is max(R, W0, g * n) entries.
# --floor runs the second grid (a fixed number of refined entries plus a small share).
FLOOR = "--floor" in sys.argv
VERSIONS = [(16, 1.0, False, 200, 0), (16, 1.0, False, 150, 0)]
if FLOOR:
    for mb in (6, 8):
        for g in (0.02, 0.05, 0.1):
            for w0 in (5000, 10000, 20000):
                VERSIONS.append((mb, g, False, 200, w0))
else:
    for mb in (6, 8):
        for g in (0.03, 0.05, 0.1, 0.15, 0.2, 0.3):
            for sc in (False, True):
                for rmin in (100, 200):
                    VERSIONS.append((mb, g, sc, rmin, 0))
RESULT = "prefix_scan_floor" if FLOOR else "prefix_scan"


def vname(v):
    mb, g, sc, rmin, w0 = v
    return f"mb{mb}_g{g}_{'s' if sc else 'n'}_r{rmin}" + (f"_w{w0}" if w0 else "")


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
        scored = {}  # list -> (full score, prefix sums by mb), computed once per query
        for knob in KNOBS:
            b = router.branches(knob)
            pool = np.concatenate([members[i] for i in order[:b]])
            ranked = pool[np.argsort(approx[pool], kind="stable")]
            cand = ranked[: MULT * MAXP]
            qc = Cn[cand].astype(np.float64) @ q
            w, pos = open_lists(1 + cn2[cand] - 2 * qc, MULT, knob / 100, MAXP)
            lists, qcs = cand[pos], qc[pos]
            for c, x in zip(lists.tolist(), qcs):
                if c not in scored:
                    cc = pack(np.asarray(code.codes[offs[c] : offs[c + 1]]))
                    cum = np.cumsum(dtable[np.arange(M // 2), cc], 1, dtype=np.float32)
                    scored[c] = (cum[:, 15] + np.float32(x), {6: cum[:, 5], 8: cum[:, 7]}, np.float32(x))
            ll = lists.tolist()
            full = np.concatenate([scored[c][0] for c in ll])
            xs = np.concatenate([np.full(len(scored[c][0]), scored[c][2]) for c in ll])
            pre = {mb: np.concatenate([scored[c][1][mb] for c in ll]) for mb in (6, 8)}
            ent = np.concatenate([np.arange(offs[c], offs[c + 1]) for c in ll])
            n = len(full)
            route_read = (
                META + HEADER + router.T * (64 + 4) + b * 16 + len(pool) * 20
                + router.cb_bytes + w * ROW_BYTES + len(lists) * 16 + router.cb_bytes
            )
            route_dist = (
                router.T * 64 + router.cb_bytes + len(pool) * 16 + w * ROW_BYTES
                + router.cb_bytes
            )
            norms = 4 * (router.T + len(pool) + w)
            for v in VERSIONS:
                mb, g, sc, rmin, w0 = v
                R = max(rmin, int(np.ceil(0.003 * n)))
                if mb == 16:
                    idx, s, scan = np.arange(n), full, n * 16
                else:
                    p = pre[mb] * (16 / mb) + xs if sc else pre[mb] + xs
                    wn = min(n, max(R, w0, int(np.ceil(g * n))))
                    idx = np.argpartition(-p, wn - 1)[:wn] if wn < n else np.arange(n)
                    s = full[idx]
                    scan = n * mb + wn * (16 - mb)
                keep = min(len(idx), R)
                be = np.argpartition(-s, keep - 1)[:keep] if keep < len(idx) else np.arange(len(idx))
                be = idx[be]
                be = be[np.lexsort((ent[be], -full[be]))]
                ids = e_id[ent[be]].astype(np.int64)
                _, first = np.unique(ids, return_index=True)
                rows = np.sort(ids[np.sort(first)][:R])
                ex = np.asarray(X[rows]).astype(np.float64) @ q
                best = rows[np.lexsort((rows, -ex))[:10]]
                read = route_read + scan + keep * 4 + len(rows) * ROW_BYTES
                dist = route_dist + scan + len(rows) * ROW_BYTES
                a = acc.setdefault(vname(v), {}).setdefault(knob, np.zeros(6))
                a += [
                    len(truth & set(best.tolist())) / 10,
                    read + 100 * (dist + norms) / 256,
                    len(lists),
                    n,
                    len(rows),
                    scan,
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
                scan_bytes=float(v[5] / nq),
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
    """Every version through the fair check; the version itself is chosen on the picked sets only."""
    out = []
    for v in VERSIONS:
        name = vname(v)
        T = {s: {r["nprobe"]: r for r in all_sets[s][name]} for s in SETS}
        plan = plan_for(T)
        sc = {s: score_plan(T, plan, s) for s in SETS}
        out.append((name, plan, sc))
    out.sort(key=lambda o: o[2][""][0] + o[2]["_b1234"][0])
    print(f"{'version':22s} {'5':>6s} {'1234':>6s} | {'77':>6s} {'2024':>6s} {'held':>6s}")
    for name, plan, sc in out:
        held = (sc["_b77"][0] + sc["_b2024"][0]) / 2
        print(f"{name:22s} {sc[''][0]:6.2f} {sc['_b1234'][0]:6.2f} | {sc['_b77'][0]:6.2f} {sc['_b2024'][0]:6.2f} {held:6.2f}")
    name, plan, sc = out[0]
    print("\nchosen on test_5 + test_1234:", name, "knobs", plan)
    for s in SETS:
        print(f"  test{s.replace('_b', '_') or '_5'}: {sc[s][0]:.2f}", [round(p, 2) for p in sc[s][1]])
    print(f"  held-out mean {(sc['_b77'][0] + sc['_b2024'][0]) / 2:.2f}")


if __name__ == "__main__":
    print(f"query set: test_{QSET or 5}_500, {NQ} queries, {len(VERSIONS)} versions", flush=True)
    tag = (f"_q{NQ}" if NQ != 500 else "") + QSET_TAG.replace("_", "_b")
    result = cached_json(RESULT + tag, compute)
    report("base (mb16, R floor 200)", result[vname(VERSIONS[0])])
    best = min(result, key=lambda k: score(result[k])[0])
    report(f"best on this set: {best}", result[best])
    if NQ == 500:
        paths = {s: os.path.join(RESULTS, RESULT + s + ".json") for s in SETS}
        if all(os.path.exists(p) for p in paths.values()):
            pick_and_score({s: json.load(open(p)) for s, p in paths.items()})
