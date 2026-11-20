"""
eval.py -- runs VecDB over a list of knob values on one query set and reports, per knob:
recall@10, mean cost per query, mean bytes_read and dist_bytes, mean / max time per
query, peak retrieval memory (tracemalloc) and where the cost goes (query_stats).

Score (spec section 6.4): for each recall target T take the cheapest run whose recall
is >= T (penalty 7.12e9 if none), v(T) = 10 * log10(cost); score = mean of the 7 values.
Lower is better. sum(log10(cost)) is printed too; it ranks designs the same way.

Checks on every query (the run stops if one fails): no duplicate ids in a result, and
the bytes returned by each file read add up to the counters retrieve_one returns.

Usage
  python src/eval.py --db data/db_1M.dat --knobs 11,15,20,28,40,59,82 --build
  python src/eval.py --db OpenSubtitles_en_20M_emb_64.dat --qset A --knobs ... --json out.json

Query files (queries_<tag>[_<qset>].npy, gt_<tag>[_<qset>].npy) are made by
make_data.py; <tag> is taken from the db file name (db_1M.dat -> 1M,
OpenSubtitles_en_20M_emb_64.dat -> 20M) unless --tag is given.
"""

import argparse
import contextlib
import json
import os
import resource
import sys
import time
import tracemalloc

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vec_db import PQ_M, ROW_BYTES, VecDB, recall_at_k, total_cost  # noqa: E402

TARGETS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
PENALTY = 7.12e9

# Files read by each stage of a query ("__db__" = the database file).
STAGES = {
    "routing": ("top_centres", "top_scale", "top_norms", "branch_offsets", "centre_norms",
                "centre_codebook", "centre_codes", "centres"),
    "scanning": ("list_codebook", "list_codes"),
    "rerank": ("list_ids", "__db__"),
    "small": ("meta", "list_offsets"),
}
# Files whose bytes are all compared with the query (codes, codebooks, float32 rows):
# for these, the dist_bytes of a query equal the bytes read from them.
SCORED = ("top_centres", "centre_codebook", "centre_codes", "centres", "list_codebook",
          "list_codes", "__db__")


def score(points):
    """points: list of (recall, cost). Returns (spec score, sum of log10 costs, cost per target)."""
    per = []
    for t in TARGETS:
        ok = [c for r, c in points if r >= t]
        per.append(min(ok) if ok else PENALTY)
    v = [10 * np.log10(c) for c in per]
    return float(np.mean(v)), float(np.sum(np.log10(per))), per


def query_stats(files: dict) -> dict:
    """files: bytes returned per file during ONE query (see file_tally). Rebuilds the two
    counters from them, the cost of each stage, and how many items each stage touched."""
    g = lambda f: files.get(f, 0)
    out = {"bytes_read": sum(files.values()),
           "dist_bytes": sum(g(f) for f in SCORED)}
    for stage, fs in STAGES.items():
        b = sum(g(f) for f in fs)
        d = sum(g(f) for f in fs if f in SCORED)
        out["cost_" + stage] = b + 100 * d / 256
    out["lists"] = g("list_offsets") / 16
    out["branches"] = g("branch_offsets") / 16
    out["centres_scored"] = g("centre_codes") / (PQ_M // 2)
    out["rechecked"] = g("centres") / ROW_BYTES
    out["scanned"] = g("list_codes") / (PQ_M // 2)
    out["ids_read"] = g("list_ids") / 4
    out["reranked"] = g("__db__") / ROW_BYTES
    return out


@contextlib.contextmanager
def file_tally(db_path):
    """Measurement only. While active, every VecDB._read also adds the bytes it returned
    to files[name] (name = index file name, "__db__" for the database). The index code is
    unchanged: the wrapper calls the original _read and reads the counter it updated."""
    files = {}
    orig = VecDB.__dict__["_read"]
    read = orig.__func__
    db_path = os.path.abspath(db_path)

    def wrapped(ctr, path, *a, **k):
        before = ctr.bytes_read
        out = read(ctr, path, *a, **k)
        name = "__db__" if os.path.abspath(path) == db_path else os.path.basename(path)
        files[name] = files.get(name, 0) + ctr.bytes_read - before
        return out
    VecDB._read = staticmethod(wrapped)
    try:
        yield files
    finally:
        VecDB._read = orig


def peak_memory(db, queries, knob):
    """Largest tracemalloc peak of one retrieve call, above the level just before it."""
    peak = 0
    tracemalloc.start()
    for q in queries:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        db.retrieve(q[None, :], knob, 10)
        peak = max(peak, tracemalloc.get_traced_memory()[1] - base)
    tracemalloc.stop()
    return peak


def run_knob(db, queries, gt, knob, mem_queries):
    n = len(queries)
    results, times, per_query = [], [], []
    br = dbytes = 0
    with file_tally(db.db_path) as files:
        for q in queries:
            files.clear()
            t = time.perf_counter()
            res, b, d = db.retrieve(q[None, :], knob, 10)
            times.append(time.perf_counter() - t)
            if len(set(res[0])) != len(res[0]):
                raise SystemExit(f"duplicate ids in a result (knob {knob}): {res[0]}")
            st = query_stats(files)
            if st["bytes_read"] != b or st["dist_bytes"] != d:
                raise SystemExit(f"stage tally {st['bytes_read']}/{st['dist_bytes']} != counters {b}/{d}")
            results.extend(res)
            per_query.append(st)
            br += b
            dbytes += d

    extra = {}
    for key in per_query[0]:
        if key in ("bytes_read", "dist_bytes"):
            continue
        v = np.array([pq[key] for pq in per_query], dtype=np.float64)
        if key.startswith("cost_"):
            extra[key] = float(v.mean())
        else:
            extra[key] = {"mean": float(v.mean()), "median": float(np.median(v)), "max": float(v.max())}
    peak = peak_memory(db, queries[:mem_queries], knob) if mem_queries else 0
    return {
        **extra,
        "knob": knob, "recall": recall_at_k(results, gt.tolist()),
        "cost": total_cost(br, dbytes) / n,
        "bytes_read": br / n, "dist_bytes": dbytes / n,
        "time_mean_ms": 1000 * float(np.mean(times)), "time_max_ms": 1000 * float(np.max(times)),
        "peak_mem_kb": peak / 1024,
    }


def path_size(p):
    if not os.path.exists(p):
        return 0
    if os.path.isfile(p):
        return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs)


def infer_tag(db_path):
    b = os.path.basename(db_path)
    if b.startswith("db_") and b.endswith(".dat"):
        return b[3:-4]
    if "20M" in b:
        return "20M"
    raise SystemExit("cannot infer --tag from db name")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--knobs", required=True, help="comma separated knob values")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--data-dir", default=None, help="default: directory of --db for db_<tag>.dat, else ./data")
    ap.add_argument("--index", default=None, help="index_file_path to pass to VecDB (default: let VecDB choose)")
    ap.add_argument("--build", action="store_true", help="build the index first (new_db=True)")
    ap.add_argument("--nq", type=int, default=500, help="number of test queries to run")
    ap.add_argument("--qset", default="", help="query-set name: loads queries_<tag>_<qset>.npy / gt_<tag>_<qset>.npy")
    ap.add_argument("--mem-queries", type=int, default=50, help="queries traced for peak memory")
    ap.add_argument("--json", default=None, help="write all results here")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    tag = args.tag or infer_tag(args.db)
    data_dir = args.data_dir or (os.path.dirname(args.db) if os.path.basename(args.db).startswith("db_") else "data")
    knobs = [int(k) for k in args.knobs.split(",")]

    out = {"db": args.db, "tag": tag, "label": args.label, "knobs": knobs}
    if args.build:
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        t = time.time()
        db = VecDB(database_file_path=args.db, index_file_path=args.index, new_db=True)
        out["build_s"] = time.time() - t
        out["build_peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        out["build_rss_growth_mb"] = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) / 1024
        print(f"build: {out['build_s']:.1f}s, peak RSS {out['build_peak_rss_mb']:.0f} MB")
    else:
        db = VecDB(database_file_path=args.db, index_file_path=args.index, new_db=False)
    out["index_bytes"] = path_size(db.index_path)
    print(f"index on disk: {out['index_bytes'] / 1e6:.1f} MB  ({db.index_path})")

    suffix = f"_{args.qset}" if args.qset else ""
    q = np.load(os.path.join(data_dir, f"queries_{tag}{suffix}.npy"))[:args.nq]
    gt = np.load(os.path.join(data_dir, f"gt_{tag}{suffix}.npy"))[:args.nq]
    out["queries"] = len(q)
    out["qset"] = args.qset
    rows = []
    print(f"\n== tag={tag}  qset={args.qset or '-'}  queries={len(q)} ==")
    print(f"{'knob':>6} {'recall':>7} {'cost/q':>11} {'bytes_read':>11} {'dist_bytes':>11} "
          f"{'ms/q':>7} {'max ms':>7} {'peakKB':>8}")
    for k in knobs:
        r = run_knob(db, q, gt, k, args.mem_queries)
        rows.append(r)
        print(f"{k:>6} {r['recall']:>7.4f} {r['cost']:>11.4g} {r['bytes_read']:>11.4g} "
              f"{r['dist_bytes']:>11.4g} {r['time_mean_ms']:>7.1f} {r['time_max_ms']:>7.1f} "
              f"{r['peak_mem_kb']:>8.0f}", flush=True)

    sc, sl, per = score([(r["recall"], r["cost"]) for r in rows])
    print(f"score (spec, mean 10*log10) = {sc:.3f}   sum log10 = {sl:.3f}")
    print("  per target: " + "  ".join(f"{t}:{c:.3g}" for t, c in zip(TARGETS, per)))
    margins = []
    for t in TARGETS:
        ok = [r for r in rows if r["recall"] >= t]
        best = min(ok, key=lambda r: r["cost"]) if ok else None
        margins.append(None if best is None else {"knob": best["knob"], "recall": best["recall"],
                                                  "margin": best["recall"] - t})
    shown = ["MISS" if m is None else "+%.4f(k=%d)" % (m["margin"], m["knob"]) for m in margins]
    print("  margin above target: " + "  ".join(f"{t}:{x}" for t, x in zip(TARGETS, shown)))
    out.update({"rows": rows, "score": sc, "score_sumlog10": sl, "per_target_cost": per,
                "per_target_margin": margins})

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
