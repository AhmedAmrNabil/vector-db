"""Fresh _build_index with wall time and peak RSS per step (measurement only).

The build code is not changed: the module's build helpers are wrapped, and at every
step boundary the process's peak-RSS mark (VmHWM) is read and then reset by writing
"5" to /proc/self/clear_refs (Linux). Steps that run inline in _build_index
(grouping entries, centre PQ codes) are the gaps between wrapped calls.

usage: build_profile.py <worktree> <db> <out_index> <out_json>
"""
import json
import os
import sys
import time

wt, db_path, out_idx, out_json = sys.argv[1:5]
sys.path.insert(0, os.path.join(wt, "src"))
import vec_db as V  # noqa: E402


def status(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1]) / 1024          # MB
    return None


def reset_peak():
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


segs = []
t_last = [time.time()]


def mark(label):
    now = time.time()
    segs.append({"step": label, "s": now - t_last[0], "peak_rss_mb": status("VmHWM"),
                 "rss_after_mb": status("VmRSS")})
    t_last[0] = now
    reset_peak()


def label_kmeans(X, k, iters):
    if k == V.TOP_T:
        return "top level k-means (T=%d, %d centres, %d iters)" % (k, len(X), iters)
    if len(X) == len(segs_ctx["C"]):
        return "centre PQ codebook (32 x k=16 on %d centres, %d iters)" % (len(X), iters)
    return "list PQ codebook (32 x k=16 on %d residuals, %d iters)" % (len(X), iters)


segs_ctx = {"C": []}
last = ["start"]


def wrap(name, fn, labeler=None):
    def w(*a, **k):
        lab = labeler(*a[:3]) if labeler else name
        mark("between: " + last[0] + " -> " + lab)
        out = fn(*a, **k)
        if name == "train centres":
            segs_ctx["C"] = out
        mark(lab)
        last[0] = lab
        return out
    return w


V._train_centroids = wrap("train centres", V._train_centroids)
V._assign_rair = wrap("assign rows + RAIR second list", V._assign_rair)
V._encode_aniso = wrap("encode entries (anisotropic PQ)", V._encode_aniso)
V._kmeans_small = wrap("kmeans", V._kmeans_small, label_kmeans)

reset_peak()
t0 = time.time()
V.VecDB(db_path, index_file_path=out_idx, new_db=True)
mark("after: " + last[0] + " (branch assignment, rounding, writing all files)")
total = time.time() - t0

merged = []
for s in segs:
    if merged and merged[-1]["step"] == s["step"]:
        merged[-1]["s"] += s["s"]
        merged[-1]["peak_rss_mb"] = max(merged[-1]["peak_rss_mb"], s["peak_rss_mb"])
        merged[-1]["rss_after_mb"] = s["rss_after_mb"]
    else:
        merged.append(dict(s))
# repeated kmeans calls alternate with tiny gaps: fold gaps between identical steps
clean = []
for s in merged:
    if (clean and s["step"].startswith("between: ")
            and s["step"].split(" -> ")[0][9:] == s["step"].split(" -> ")[1]):
        clean[-1]["s"] += s["s"]
        clean[-1]["peak_rss_mb"] = max(clean[-1]["peak_rss_mb"], s["peak_rss_mb"])
        continue
    if clean and clean[-1]["step"] == s["step"]:
        clean[-1]["s"] += s["s"]
        clean[-1]["peak_rss_mb"] = max(clean[-1]["peak_rss_mb"], s["peak_rss_mb"])
        continue
    clean.append(s)
res = {"total_s": total, "steps": clean, "threads": V.BUILD_THREADS}
json.dump(res, open(out_json, "w"), indent=1)
for s in clean:
    print(f"{s['s']:8.1f} s  peak {s['peak_rss_mb']:7.0f} MB  {s['step']}")
print(f"total {total:.1f} s, max step peak {max(s['peak_rss_mb'] for s in clean):.0f} MB")
