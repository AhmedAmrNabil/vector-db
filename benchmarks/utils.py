import os
import sys
import json
import time
from contextlib import contextmanager

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import *

# python any_script.py --redo        recompute even if a saved result exists
# python any_script.py --queries 50  quick run on the first 50 queries
REDO = "--redo" in sys.argv
NQ = int(sys.argv[sys.argv.index("--queries") + 1]) if "--queries" in sys.argv else 500
# --queryset 1234 runs on test_1234_500 (the second query set) instead of test_5_500
QSET = sys.argv[sys.argv.index("--queryset") + 1] if "--queryset" in sys.argv else ""
QSET_TAG = f"_{QSET}" if QSET else ""


@contextmanager
def timer(msg):
    t = time.time()
    print(f"{msg} ...", flush=True)
    yield
    print(f"{msg} done in {time.time() - t:.1f}s", flush=True)


def db_memmap():
    return np.memmap(DB_PATH, dtype=np.float32, mode="r", shape=(N, DIM))


_db = None


def load_db():
    # the whole 5 GB in RAM. Only the experiments do this, to make them fast.
    # The cost of every query is still counted as if it read from disk.
    global _db
    if _db is None:
        with timer("loading the database into RAM"):
            _db = np.array(db_memmap())
    return _db


def load_queries(path=None):
    if path is None:
        path = os.path.join(ROOT, f"test_{QSET}_500_emb_64.dat") if QSET else QUERY_PATH
    return np.array(np.memmap(path, dtype=np.float32, mode="r").reshape(-1, DIM))


def cached_npy(name, compute):
    """Load cache/<name>.npy, or compute it, save it and return it."""
    path = os.path.join(CACHE, name + ".npy")
    if os.path.exists(path) and not REDO:
        return np.load(path)
    arr = compute()
    np.save(path, arr)
    return arr


def cached_json(name, compute, folder=RESULTS):
    path = os.path.join(folder, name + ".json")
    if os.path.exists(path) and not REDO:
        with open(path) as f:
            return json.load(f)
    out = compute()
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return out


def load_result(name):
    with open(os.path.join(RESULTS, name + ".json")) as f:
        return json.load(f)


def score(rows):
    """Evaluator's rule: for each target take the cheapest run that reaches it,
    points = 10 log10(cost), missed target = brute force cost. Returns (score, points per target).
    """
    pts = []
    for t in TARGETS:
        ok = [r["cost"] for r in rows if r["recall"] >= t]
        pts.append(10 * np.log10(min(ok) if ok else BRUTE_FORCE_COST))
    return float(np.mean(pts)), pts


def pareto(rows):
    rows = sorted(rows, key=lambda r: (r["cost"], -r["recall"]))
    out, best = [], -1
    for r in rows:
        if r["recall"] > best:
            out.append(r)
            best = r["recall"]
    return out


def best_runs(rows):
    """The run the evaluator would use for each target (None if missed)."""
    out = []
    for t in TARGETS:
        ok = [r for r in rows if r["recall"] >= t]
        out.append(min(ok, key=lambda r: r["cost"]) if ok else None)
    return out


def report(name, rows):
    s, pts = score(rows)
    print(f"{name:45s} score {s:6.2f}   per target {[round(float(p), 1) for p in pts]}")
    return s


# ---- plotting ----
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.alpha": 0.7,
        "legend.fontsize": 8,
        "savefig.bbox": "tight",
    }
)


def save_fig(fig, name):
    path = os.path.join(FIGURES, name + ".png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("saved", os.path.relpath(path, HERE))


def bar_scores(names, scores, title, fname, ref=None):
    """Horizontal bars of scores (lower is better), best at the top."""
    o = np.argsort(scores)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.35 * len(names) + 1.2))
    y = np.arange(len(names))
    ax.barh(y, np.array(scores)[o], color="C0")
    ax.set_yticks(y)
    ax.set_yticklabels(np.array(names)[o])
    for i, s in enumerate(np.array(scores)[o]):
        ax.text(s + 0.1, i, f"{s:.2f}", va="center", fontsize=8)
    if ref is not None:
        ax.axvline(ref, color="k", ls="--", lw=0.8)
    lo = min(scores) - 3
    ax.set_xlim(lo, max(scores) + 2)
    ax.set_xlabel("score (lower is better)")
    ax.set_title(title, fontsize=9)
    save_fig(fig, fname)
