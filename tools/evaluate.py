"""Recall, cost, time, memory and score for a list of knobs.
Run make_data.py for the query set first.

    python tools/evaluate.py --db OpenSubtitles_en_20M_emb_64.dat --qset 1234 --knobs 13,17,22,28,37,58,91 --json out.json
"""

import argparse
import contextlib
import json
import os
import sys
import time
import tracemalloc

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vec_db import (CENTRE_SPLITS, CODE_BYTES, DIMENSION, LIST_STAGE_BYTES, ROW_BYTES, VecDB,  # noqa: E402
                    recall_at_k, total_cost)

TARGETS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
PENALTY = 7.12e9

CENTRE_CODE_FILES = tuple(f"centre_codes_{s}" for s in range(len(CENTRE_SPLITS)))
LIST_CODE_FILES = tuple(f"list_code_byte_{j}" for j in range(CODE_BYTES))
# files read by each step
STEPS = {
    "routing": ("top_centres", "top_scale", "top_norms", "branch_offsets", "centre_codebook",
                "centre_norm_bytes", "centre_norm_scale", "centre_norms", "centres_int8",
                "centres_int8_scale") + CENTRE_CODE_FILES,
    "scanning": ("list_codebook",) + LIST_CODE_FILES,
    "rerank": ("list_ids", "rows_int8", "rows_int8_scale", "__db__"),
    "list offsets": ("list_offsets",),
}
# every byte read from these files is also compared
NOT_COMPARED = ("branch_offsets", "list_offsets", "list_ids")


def score(points):
    """Returns the score and the index of the run used for each target."""
    chosen, values = [], []
    for t in TARGETS:
        ok = [i for i, (r, _) in enumerate(points) if r >= t]
        best = min(ok, key=lambda i: points[i][1]) if ok else None
        chosen.append(best)
        values.append(10 * np.log10(points[best][1] if best is not None else PENALTY))
    return float(np.mean(values)), chosen


def query_stats(files):
    """Counters and per-step costs, rebuilt from the bytes read per file in one query."""
    def nbytes(name):
        return files.get(name, 0)

    unknown = set(files) - {f for names in STEPS.values() for f in names}
    if unknown:
        raise SystemExit(f"files missing from STEPS: {sorted(unknown)}")
    stats = {"bytes_read": sum(files.values()),
             "dist_bytes": sum(b for f, b in files.items() if f not in NOT_COMPARED)}
    for step, names in STEPS.items():
        read = sum(nbytes(f) for f in names)
        compared = sum(nbytes(f) for f in names if f not in NOT_COMPARED)
        stats["cost_" + step] = read + 100 * compared / 256
    stats["lists"] = nbytes("list_offsets") / 16           # two int64 offsets per list
    stats["branches"] = nbytes("branch_offsets") / 16
    stats["centres_scored"] = nbytes(CENTRE_CODE_FILES[0]) / CENTRE_SPLITS[0]
    stats["rechecked"] = nbytes("centres_int8") / DIMENSION
    # one byte per entry and file. The bytes of a stage differ per query, so sort the files by
    # bytes read: the first stage's files were read for every entry, the later ones for fewer.
    per_file = sorted((nbytes(name) for name in LIST_CODE_FILES), reverse=True)
    first = 0
    for s, width in enumerate(LIST_STAGE_BYTES):
        stats["scanned" if s == 0 else f"stage{s}_entries"] = per_file[first]
        first += width
    stats["ids_read"] = nbytes("list_ids") / 4
    stats["int8_rows"] = nbytes("rows_int8") / DIMENSION
    stats["reranked"] = nbytes("__db__") / ROW_BYTES
    return stats


@contextlib.contextmanager
def file_tally(db_path):
    """Counts the bytes of each file by wrapping VecDB._read."""
    files = {}
    original = VecDB.__dict__["_read"]
    read = original.__func__
    db_path = os.path.abspath(db_path)

    def counted_read(ctr, path, *args, **kwargs):
        before = ctr.bytes_read
        out = read(ctr, path, *args, **kwargs)
        name = "__db__" if os.path.abspath(path) == db_path else os.path.basename(path)
        files[name] = files.get(name, 0) + ctr.bytes_read - before
        return out
    VecDB._read = staticmethod(counted_read)
    try:
        yield files
    finally:
        VecDB._read = original


def peak_memory(db, queries, knob):
    """Most memory Python and NumPy allocate during one query."""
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
    results, times, per_query = [], [], []
    total_read = total_dist = 0
    with file_tally(db.db_path) as files:
        for q in queries:
            files.clear()
            t = time.perf_counter()
            res, bytes_read, dist_bytes = db.retrieve(q[None, :], knob, 10)
            times.append(time.perf_counter() - t)
            if len(set(res[0])) != len(res[0]):
                raise SystemExit(f"duplicate ids in a result (knob {knob}): {res[0]}")
            stats = query_stats(files)
            if stats["dist_bytes"] != dist_bytes:
                raise SystemExit(f"dist_bytes from the files {stats['dist_bytes']} != counter {dist_bytes}")
            results.extend(res)
            per_query.append(stats)
            total_read += bytes_read
            total_dist += dist_bytes

    row = {"knob": knob, "recall": recall_at_k(results, gt.tolist()),
           "cost": total_cost(total_read, total_dist) / len(queries),
           "bytes_read": total_read / len(queries), "dist_bytes": total_dist / len(queries),
           "time_mean_ms": 1000 * float(np.mean(times)), "time_max_ms": 1000 * float(np.max(times)),
           "peak_mem_kb": peak_memory(db, queries[:mem_queries], knob) / 1024}
    for key in per_query[0]:
        if key in ("bytes_read", "dist_bytes"):
            continue
        values = np.array([s[key] for s in per_query], dtype=np.float64)
        if key.startswith("cost_"):
            row[key] = float(values.mean())
        else:
            row[key] = {"mean": float(values.mean()), "median": float(np.median(values)),
                        "max": float(values.max())}
    return row


def dir_size(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, names in os.walk(path) for f in names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--knobs", required=True, help="comma separated knob values")
    ap.add_argument("--qset", required=True, help="loads data/queries_<qset>.npy and data/gt_<qset>.npy")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--build", action="store_true", help="build the index first (Linux only: uses resource)")
    ap.add_argument("--nq", type=int, default=500, help="number of queries to run")
    ap.add_argument("--mem-queries", type=int, default=50, help="queries traced for peak memory")
    ap.add_argument("--json", default=None, help="write all results to this file")
    args = ap.parse_args()
    knobs = [int(k) for k in args.knobs.split(",")]

    out = {"db": os.path.basename(args.db), "qset": args.qset, "knobs": knobs}
    if args.build:
        import resource
        t = time.time()
        db = VecDB(database_file_path=args.db, new_db=False)
        db._build_index()    # new_db=True would skip an index that already exists
        out["build_s"] = time.time() - t
        out["build_peak_ram_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(f"build: {out['build_s']:.1f}s, peak RAM {out['build_peak_ram_mb']:.0f} MB")
    else:
        db = VecDB(database_file_path=args.db, new_db=False)
    out["index_bytes"] = dir_size(db.index_path)
    print(f"index on disk: {out['index_bytes'] / 1e6:.1f} MB  ({db.index_path})")

    queries = np.load(os.path.join(args.data_dir, f"queries_{args.qset}.npy"))[:args.nq]
    gt = np.load(os.path.join(args.data_dir, f"gt_{args.qset}.npy"))[:args.nq]
    out["queries"] = len(queries)
    print(f"\n== qset={args.qset}  queries={len(queries)} ==")
    print(f"{'knob':>6} {'recall':>7} {'cost/q':>11} {'bytes_read':>11} {'dist_bytes':>11} "
          f"{'ms/q':>7} {'max ms':>7} {'peakKB':>8}")
    rows = []
    for k in knobs:
        r = run_knob(db, queries, gt, k, args.mem_queries)
        rows.append(r)
        print(f"{k:>6} {r['recall']:>7.4f} {r['cost']:>11.4g} {r['bytes_read']:>11.4g} "
              f"{r['dist_bytes']:>11.4g} {r['time_mean_ms']:>7.1f} {r['time_max_ms']:>7.1f} "
              f"{r['peak_mem_kb']:>8.0f}", flush=True)

    total, chosen = score([(r["recall"], r["cost"]) for r in rows])
    print(f"score = {total:.3f}")
    for t, i in zip(TARGETS, chosen):
        if i is None:
            print(f"  target {t}: missed (penalty)")
        else:
            print(f"  target {t}: knob {rows[i]['knob']}, recall {rows[i]['recall']:.4f} "
                  f"(+{rows[i]['recall'] - t:.4f}), cost {rows[i]['cost']:.4g}")
    out.update({"rows": rows, "score": total,
                "chosen_knob": [None if i is None else rows[i]["knob"] for i in chosen]})

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
