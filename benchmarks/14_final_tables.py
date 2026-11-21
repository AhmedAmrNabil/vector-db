"""Every table the documents need for the final design (int8 top centres, 8 re-checks per list, pool of R), from the
saved runs of 13_int8_top_centres.py. Also how many entries each query of the final runs really opens, which sets the memory.
"""

import numpy as np
from utils import *
from index import centroids, build_lists
from search import TwoLevelRouter, open_lists

K, MAXP, M, MULT, MARGIN = 16384, 320, 32, 8, 0.004
UNIT_ = 1 + 100 / 256
SETS = {"test_5": "", "test_1234": "_b1234", "test_77": "_b77", "test_2024": "_b2024"}
T = {
    n: {r["nprobe"]: r for r in load_result("int8_top" + s)["int8_r8_poolR"]}
    for n, s in SETS.items()
}
KNOBS = list(T["test_5"])


def compute():
    plan = []
    for t in TARGETS:
        ok = [
            k
            for k in KNOBS
            if (T["test_5"][k]["recall"] + T["test_1234"][k]["recall"]) / 2
            >= t + MARGIN
        ]
        plan.append(
            min(
                ok,
                key=lambda k: T["test_5"][k]["cost_norms"]
                + T["test_1234"][k]["cost_norms"],
            )
        )
    out = {"plan": plan, "scores": {}, "table": {}}
    for n in SETS:
        pts, plain = [], []
        for t in TARGETS:
            reach = [T[n][k] for k in plan if T[n][k]["recall"] >= t]
            pts.append(
                10 * np.log10(min(r["cost_norms"] for r in reach)) if reach else 98.52
            )
            plain.append(
                10 * np.log10(min(r["cost"] for r in reach)) if reach else 98.52
            )
        out["scores"][n] = dict(
            with_norms=float(np.mean(pts)),
            plain=float(np.mean(plain)),
            points=[float(p) for p in pts],
        )
    cb = 32 * 16 * 2 * 4
    for t, k in zip(TARGETS, plan):
        r = T["test_5"][k]
        keep = r["bytes_read"] - (
            40
            + 512
            + 256 * 68
            + r["branches"] * 16
            + r["centres_scored"] * 20
            + 2 * cb
            + r["rechecked"] * 256
            + r["lists"] * 16
            + r["scanned"] * 16
            + r["R"] * 256
        )
        scan = r["scanned"] * 16 * UNIT_ + cb * UNIT_
        rerank = keep + r["R"] * 256 * UNIT_
        route = r["cost_norms"] - scan - rerank
        norms = 4 * (256 + r["centres_scored"] + r["rechecked"])
        out["table"][str(t)] = dict(
            knob=k,
            B=r["branches"],
            lists=r["lists"],
            scanned=r["scanned"],
            rechecked=r["rechecked"],
            centres=r["centres_scored"],
            R=r["R"],
            keep=keep / 4,
            bytes_read=r["bytes_read"],
            dist_bytes=r["dist_bytes"] + norms,
            distances=256
            + r["centres_scored"]
            + r["rechecked"]
            + r["scanned"]
            + r["R"],
            cost=r["cost_norms"],
            route=route,
            scan=scan,
            rerank=rerank,
            recalls={n: T[n][k]["recall"] for n in SETS},
            costs={n: T[n][k]["cost_norms"] for n in SETS},
        )
    # worst queries at the most expensive run
    Cn = centroids(K)
    _, _, offs = build_lists(K, "rair")
    router = TwoLevelRouter(Cn)
    top = router.top.astype(np.float64)
    t2 = (top**2).sum(1).astype(np.float32)
    cn2 = (Cn.astype(np.float64) ** 2).sum(1).astype(np.float32)
    owner = np.argmin(t2[None] - 2 * Cn @ router.top.T, 1)
    members = [np.where(owner == i)[0] for i in range(router.T)]
    lo, step = top.min(0), (top.max(0) - lo_of(top)) / 255
    top_i8 = np.rint((top - lo) / step)
    lut_codes = router.codes
    sizes = offs[1:] - offs[:-1]
    entries = []
    Qs = load_queries()[:NQ]
    knob = plan[-1]
    for q0 in Qs:
        q = (q0 / np.linalg.norm(q0)).astype(np.float64)
        order = np.argsort(t2 - 2 * (top_i8 @ (q * step) + q @ lo), kind="stable")
        lut = np.einsum("mkd,md->mk", router.cb.astype(np.float64), q.reshape(M, 2))
        approx = cn2 - 2 * lut[np.arange(M)[None], lut_codes].sum(1).astype(np.float32)
        pool = np.concatenate([members[i] for i in order[: min(256, 3 * knob)]])
        cand = pool[np.argsort(approx[pool], kind="stable")][: MULT * MAXP]
        _, pos = open_lists(
            1 + cn2[cand] - 2 * (Cn[cand].astype(np.float64) @ q),
            MULT,
            knob / 100,
            MAXP,
        )
        entries.append(int(sizes[cand[pos]].sum()))
    out["entries"] = dict(
        knob=knob,
        mean=float(np.mean(entries)),
        p99=float(np.percentile(entries, 99)),
        worst=int(max(entries)),
        largest_list=int(sizes.max()),
    )
    return out


def lo_of(a):
    return a.min(0)


F = cached_json("final_tables_int8", compute)
print("knobs", F["plan"])
for n, s in F["scores"].items():
    print(
        n,
        round(s["with_norms"], 2),
        round(s["plain"], 2),
        [round(p, 2) for p in s["points"]],
    )
print(
    "held-out mean",
    round(
        (F["scores"]["test_77"]["with_norms"] + F["scores"]["test_2024"]["with_norms"])
        / 2,
        2,
    ),
)
for t, r in F["table"].items():
    print(
        t,
        {
            k: (round(v, 1) if isinstance(v, float) else v)
            for k, v in r.items()
            if k not in ("recalls", "costs")
        },
    )
    print(
        "   recalls",
        {k: round(v, 4) for k, v in r["recalls"].items()},
        "costs",
        {k: round(v) for k, v in r["costs"].items()},
    )
print(F["entries"])
