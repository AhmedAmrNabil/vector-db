"""Two-level routing over the same lists and codes as the final design: 256 float32 top centres pick
which centres' PQ codes get scored, B = max(16, 3 * knob) branches. Every knob is a whole run with
R = max(200, 0.3% of the entries opened), so there is one integer knob and nothing else to choose.
Costs follow one query exactly: top level, branch blocks, re-checks, list ranges, codes, the ids of
the 2R pool and the R rows. Run with --queryset N for another query set."""

import numpy as np
from utils import *
from index import ground_truth, centroids, build_lists
from codes import get_code
from search import TwoLevelRouter, open_lists

K, MAXP, M = 16384, 320, 32
KNOBS = list(range(6, 71)) + list(range(72, 121, 2))
META = 40  # the small file with T, K, M, ...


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
    cent_codes = pack(router.codes)
    Qs, gt = load_queries()[:NQ], ground_truth(tag=QSET_TAG)[0][:NQ, :10]
    acc = {}
    for qi, q0 in enumerate(Qs):
        q = (q0 / np.linalg.norm(q0)).astype(np.float64)
        d = 1 + router.t2 - 2 * (router.top.astype(np.float64) @ q)
        order = np.argsort(d, kind="stable")
        ctable = byte_table(
            np.einsum("mkd,md->mk", router.cb.astype(np.float64), q.reshape(M, 2))
        )
        dtable = byte_table(
            np.einsum("mkd,md->mk", code.cb.astype(np.float64), q.reshape(M, 2))
        )
        approx = router.cn2q - 2 * ctable[np.arange(M // 2), cent_codes].sum(
            1, dtype=np.float32
        )
        truth = set(gt[qi].tolist())
        scored = {}
        for knob in KNOBS:
            b = router.branches(knob)
            pool = np.concatenate([router.members[i] for i in order[:b]])
            cand = pool[np.argsort(approx[pool], kind="stable")][: 4 * MAXP]
            qc = Cn[cand].astype(np.float64) @ q
            w, pos = open_lists(1 + router.cn2[cand] - 2 * qc, 4, knob / 100, MAXP)
            lists, qcs = cand[pos], qc[pos]
            sizes = offs[lists + 1] - offs[lists]
            n = int(sizes.sum())
            R = max(200, int(np.ceil(0.003 * n)))
            keep = min(n, 2 * R)
            for c, x in zip(lists.tolist(), qcs):
                if c not in scored:
                    scored[c] = ctable_score(
                        dtable, pack(np.asarray(code.codes[offs[c] : offs[c + 1]]))
                    ) + np.float32(x)
            s = np.concatenate([scored[c] for c in lists.tolist()])
            ent = np.concatenate(
                [np.arange(offs[c], offs[c + 1]) for c in lists.tolist()]
            )
            top = np.argpartition(-s, keep - 1)[:keep] if keep < n else np.arange(n)
            top = top[np.lexsort((ent[top], -s[top]))]
            ids = e_id[ent[top]].astype(np.int64)
            _, first = np.unique(ids, return_index=True)
            rows = np.sort(ids[np.sort(first)][:R])
            ex = np.asarray(X[rows]).astype(np.float64) @ q
            best = rows[np.lexsort((rows, -ex))[:10]]
            read = (
                META
                + router.T * (ROW_BYTES + 4)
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
                router.T * ROW_BYTES
                + router.cb_bytes
                + len(pool) * 16
                + w * ROW_BYTES
                + router.cb_bytes
                + n * 16
                + len(rows) * ROW_BYTES
            )
            # the same run if each comparison also pays for the 4-byte norm it uses
            dist_norms = dist + 4 * (router.T + len(pool) + w)
            a = acc.setdefault(knob, np.zeros(10))
            a += [
                len(truth & set(best.tolist())) / 10,
                read + 100 * dist / 256,
                read,
                dist,
                read + 100 * dist_norms / 256,
                len(lists),
                n,
                len(rows),
                w,
                len(pool),
            ]
        if qi % 100 == 0:
            print("  query", qi, flush=True)
    nq = len(Qs)
    return [
        dict(
            nprobe=k,
            R=float(v[7] / nq),
            recall=float(v[0] / nq),
            cost=float(v[1] / nq),
            bytes_read=float(v[2] / nq),
            dist_bytes=float(v[3] / nq),
            cost_norms=float(v[4] / nq),
            lists=float(v[5] / nq),
            scanned=float(v[6] / nq),
            rechecked=float(v[8] / nq),
            centres_scored=float(v[9] / nq),
            branches=min(256, max(16, 3 * k)),
        )
        for k, v in acc.items()
    ]


def ctable_score(table, codes):
    return table[np.arange(M // 2), codes].sum(1, dtype=np.float32)


rows = cached_json("two_level" + QSET_TAG.replace("_", "_b"), compute)
report("two-level, every knob", rows)
report(
    "two-level, comparisons also pay for norms",
    [dict(r, cost=r["cost_norms"]) for r in rows],
)
