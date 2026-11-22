"""Time and peak RAM of each build step (Linux only).
The RAM includes the parts of the database file the step read.

usage: build_profile.py <repo> <db> <out_index> <out_json>
"""
import json
import os
import sys
import time

repo, db_path, out_idx, out_json = sys.argv[1:5]
sys.path.insert(0, os.path.join(repo, "src"))
import vec_db as V  # noqa: E402


def status_mb(key):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key):
                return int(line.split()[1]) / 1024
    return None


def reset_peak():
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


class Profile:
    def __init__(self):
        self.steps = []
        self.t = time.time()
        self.last = "start"
        self.n_centres = None

    def mark(self, label):
        """Ends a step. Repeated calls of the same helper are merged."""
        now = time.time()
        step = {"step": label, "s": now - self.t, "peak_ram_mb": status_mb("VmHWM"),
                "ram_after_mb": status_mb("VmRSS")}
        self.t = now
        reset_peak()
        prev = self.steps[-1] if self.steps else None
        if prev and (label == prev["step"] or label == f"between: {prev['step']} -> {prev['step']}"):
            prev["s"] += step["s"]
            prev["peak_ram_mb"] = max(prev["peak_ram_mb"], step["peak_ram_mb"])
            if label == prev["step"]:
                prev["ram_after_mb"] = step["ram_after_mb"]
        else:
            self.steps.append(step)

    def wrap(self, fn, label):
        """label: a string, or a function of fn's arguments."""
        def wrapped(*a, **k):
            lab = label(*a) if callable(label) else label
            self.mark(f"between: {self.last} -> {lab}")
            out = fn(*a, **k)
            if fn is TRAIN:
                self.n_centres = len(out)
            self.mark(lab)
            self.last = lab
            return out
        return wrapped


def kmeans_label(X, k, iters, *_):
    if k == V.TOP_T:
        return "top level k-means (T=%d, %d centers, %d iters)" % (k, len(X), iters)
    if len(X) == P.n_centres:
        return "center PQ codebook (32 x k=16 on %d centers, %d iters)" % (len(X), iters)
    return "list PQ codebook (32 x k=16 on %d residuals, %d iters)" % (len(X), iters)


P = Profile()
TRAIN = V._train_centres
V._train_centres = P.wrap(TRAIN, "train centers")
V._assign_lists = P.wrap(V._assign_lists, "assign rows + RAIR second list")
V._encode_entries = P.wrap(V._encode_entries, "encode entries (anisotropic PQ)")
V._kmeans_small = P.wrap(V._kmeans_small, kmeans_label)

reset_peak()
t0 = time.time()
V.VecDB(db_path, index_file_path=out_idx, new_db=False)._build_index()
P.mark(f"after: {P.last} (branch assignment, rounding, writing all files)")
total = time.time() - t0

with open(out_json, "w") as f:
    json.dump({"total_s": total, "steps": P.steps}, f, indent=1)
for s in P.steps:
    print(f"{s['s']:8.1f} s  peak {s['peak_ram_mb']:7.0f} MB  {s['step']}")
print(f"total {total:.1f} s, max step peak {max(s['peak_ram_mb'] for s in P.steps):.0f} MB")
