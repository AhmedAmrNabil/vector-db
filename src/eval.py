"""
eval.py -- runs a VecDB over a list of knob values and reports, per knob and per
query set: recall@10, mean cost per query, mean bytes_read, mean dist_bytes,
mean / max time per query and peak retrieve memory (tracemalloc).

Score (as in the spec, section 6.4): for each recall target T, take the cheapest
run whose recall >= T (penalty 7.12e9 if none), v(T) = 10*log10(cost);
score = mean of the 7 values. Lower is better. We also print sum(log10(cost)),
the form written in the overnight notes; both rank designs identically.

Usage
  python src/eval.py --db data/db_1M.dat --knobs 1,2,4,8,16,32,64 --build
  python src/eval.py --db data/db_1M.dat --knobs ... --sets real,far,near --json results/x.json

Data files (queries_<set>_<tag>.npy, gt_<set>_<tag>.npy) are produced by
make_data.py; <tag> is taken from the db file name (db_1M.dat -> 1M,
OpenSubtitles_en_20M_emb_64.dat -> 20M) unless --tag is given.
"""

import argparse
import json
import os
import resource
import sys
import time
import tracemalloc

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vec_db import VecDB, recall_at_k, total_cost  # noqa: E402

TARGETS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
PENALTY = 7.12e9


def score(points):
    """points: list of (recall, cost). Returns (score_spec, score_sumlog10, per-target list)."""
    per = []
    for t in TARGETS:
        ok = [c for r, c in points if r >= t]
        c = min(ok) if ok else PENALTY
        per.append(c)
    v = [10 * np.log10(c) for c in per]
    return float(np.mean(v)), float(np.sum(np.log10(per))), per


def path_size(p):
    if p is None or not os.path.exists(p):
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


def run_knob(db, queries, gt, knob, mem_queries):
    n = len(queries)
    results, times, br, dbytes = [], [], 0, 0
    for q in queries:
        t = time.perf_counter()
        res, b, d = db.retrieve(q[None, :], knob, 10)
        times.append(time.perf_counter() - t)
        results.extend(res)
        br += b
        dbytes += d
    rec = recall_at_k(results, gt.tolist())
    # memory: tracemalloc peak above the level just before the call
    peak = 0
    if mem_queries:
        tracemalloc.start()
        for q in queries[:mem_queries]:
            tracemalloc.reset_peak()
            base = tracemalloc.get_traced_memory()[0]
            db.retrieve(q[None, :], knob, 10)
            peak = max(peak, tracemalloc.get_traced_memory()[1] - base)
        tracemalloc.stop()
    return {
        "knob": knob, "recall": rec,
        "cost": total_cost(br, dbytes) / n,
        "bytes_read": br / n, "dist_bytes": dbytes / n,
        "time_mean_ms": 1000 * float(np.mean(times)), "time_max_ms": 1000 * float(np.max(times)),
        "peak_mem_kb": peak / 1024,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--knobs", required=True, help="comma separated knob values")
    ap.add_argument("--sets", default="real,far,near")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--data-dir", default=None, help="default: directory of --db, else ./data")
    ap.add_argument("--index", default=None, help="index_file_path to pass to VecDB (default: let VecDB choose)")
    ap.add_argument("--build", action="store_true", help="build the index first (new_db=True)")
    ap.add_argument("--nq", type=int, default=500, help="queries per set")
    ap.add_argument("--mem-queries", type=int, default=50, help="queries traced for peak memory")
    ap.add_argument("--json", default=None, help="write all results here")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    tag = args.tag or infer_tag(args.db)
    data_dir = args.data_dir or (os.path.dirname(args.db) if os.path.basename(args.db).startswith("db_") else "data")
    knobs = [int(k) for k in args.knobs.split(",")]
    sets = args.sets.split(",")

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
    out["index_bytes"] = path_size(getattr(db, "index_path", None))
    print(f"index on disk: {out['index_bytes'] / 1e6:.1f} MB  ({getattr(db, 'index_path', None)})")

    out["sets"] = {}
    for s in sets:
        q = np.load(os.path.join(data_dir, f"queries_{s}_{tag}.npy"))[:args.nq]
        gt = np.load(os.path.join(data_dir, f"gt_{s}_{tag}.npy"))[:args.nq]
        rows = []
        print(f"\n== set={s}  tag={tag}  queries={len(q)} ==")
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
        out["sets"][s] = {"rows": rows, "score": sc, "score_sumlog10": sl, "per_target_cost": per}

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
