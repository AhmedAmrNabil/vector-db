"""Recall/cost of Spilled IVF-PQ16 for any re-rank rule, from spill_grid.py output.

  R = max(RMIN, ceil(FRAC * n))              (the rule in src/vec_db.py)
  cost mirrors retrieve_one exactly:
    bytes = rb + data_cb 4096 + codes 16n + ids 4*min(n, 2R) + rows 256*R'
    dist  = rd + 4096 + 16n + 256*R'
  where rb / rd are the routing + small-file bytes / dist bytes of that query and knob,
  recorded by the grid tool, and R' = R if n >= 2R, else min(R, distinct rows among the
  n entries).

usage (as a module): curves(grids, rule, rmin, frac) -> recall[knob], cost[knob]
       pick(recall, cost, margin) -> knobs; score(recall, cost, knobs)
CLI:   spill_pick.py tune.npz[,part2.npz...] other.npz[,...]   (env RMINS, FRACS, MARGIN, RULE)
"""
import os
import sys

import numpy as np

TARGETS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
PEN = 7.12e9
LMAX = 6000


def load(spec):
    parts = [dict(np.load(p)) for p in spec.split(",")]
    g = {k: parts[0][k] for k in ("K", "M", "E", "knobs")}
    for k in parts[0]:
        if k.startswith(("code_", "count_")):
            g[k] = np.concatenate([p[k] for p in parts])
    return g


def curves(g, rule="code", rmin=100, frac=0.003, fixed_R=None):
    K = int(g["K"])
    p, rechk, n, dist, rb, rd = (g[f"{rule}_{k}"].astype(np.float64) for k in ("p", "rechk", "n", "dist", "rb", "rd"))
    rank = g[f"{rule}_rank"]
    R = np.maximum(rmin, np.ceil(frac * n)) if fixed_R is None else np.full_like(n, float(fixed_R))
    if np.any(R > LMAX):
        raise ValueError("R beyond the ranks recorded by the grid")
    pool = np.minimum(n, 2 * R)
    Rp = np.where(n >= 2 * R, R, np.minimum(R, dist))
    by = rb + 4096 + 16 * n + 4 * pool + 256 * Rp
    di = rd + 4096 + 16 * n + 256 * Rp
    cost = (by + 100 * di / 256).mean(0)
    rec = ((rank < R[..., None]).sum(2) / 10).mean(0)
    extra = {"lists": p.mean(0), "scanned": n.mean(0), "reranked": Rp.mean(0),
             "rechecked": rechk.mean(0)}
    for key in ("B", "nf"):
        if f"{rule}_{key}" in g:
            extra[key] = g[f"{rule}_{key}"].mean(0)
    return rec, cost, extra


def pick(rec, cost, margin, knobs):
    out = []
    for t in TARGETS:
        ok = np.flatnonzero(rec >= t + margin)
        if len(ok):
            out.append(int(knobs[ok[np.argmin(cost[ok])]]))
    return sorted(set(out))


def score(rec, cost, chosen, knobs):
    idx = [int(np.flatnonzero(knobs == k)[0]) for k in chosen]
    v, margins = [], []
    for t in TARGETS:
        ok = [i for i in idx if rec[i] >= t]
        if ok:
            i = min(ok, key=lambda i: cost[i])
            v.append(10 * np.log10(cost[i])); margins.append(rec[i] - t)
        else:
            v.append(10 * np.log10(PEN)); margins.append(None)
    return float(np.mean(v)), v, margins


if __name__ == "__main__":
    tune, other = load(sys.argv[1]), load(sys.argv[2])
    knobs = tune["knobs"]
    margin = float(os.environ.get("MARGIN", "0.004"))
    rule = os.environ.get("RULE", "code")
    res = []
    for rmin in [int(x) for x in os.environ.get("RMINS", "50,75,100,150,200,300").split(",")]:
        for frac in [float(x) for x in os.environ.get("FRACS", "0,0.001,0.0015,0.002,0.003,0.004,0.005").split(",")]:
            r1, c1, _ = curves(tune, rule, rmin, frac)
            ks = pick(r1, c1, margin, knobs)
            s1 = score(r1, c1, ks, knobs)[0]
            r2, c2, _ = curves(other, rule, rmin, frac)
            s2 = score(r2, c2, ks, knobs)[0]
            res.append((s1, s2, rmin, frac, ks))
    res.sort()
    for s1, s2, rmin, frac, ks in res[:int(os.environ.get("TOP", "10"))]:
        print(f"tune {s1:.3f}  other {s2:.3f}  RMIN={rmin} FRAC={frac}  knobs={ks}")
