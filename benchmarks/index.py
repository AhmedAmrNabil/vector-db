"""Ground truth, k-means lists and the spilling assignments. Everything here is slow
(minutes to an hour on the full 20M rows), so every result is saved in cache/."""

import numpy as np
from utils import *


def ground_truth(queries=None, tag="", k=100):
    """Exact top-k by brute force over all rows. Returns (ids, scores), both (nq, k)."""

    def compute():
        q = load_queries() if queries is None else queries
        q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float64)
        mm = db_memmap()
        best_s = np.full((len(q), k), -np.inf)
        best_i = np.full((len(q), k), -1, np.int64)
        with timer("exact ground truth"):
            for a in range(0, N, 1_000_000):
                x = np.array(mm[a : a + 1_000_000])
                x = x / np.linalg.norm(x, axis=1, keepdims=True)
                s = q @ x.astype(np.float64).T
                part = np.argpartition(-s, k, axis=1)[:, :k]
                all_s = np.concatenate([best_s, np.take_along_axis(s, part, 1)], 1)
                all_i = np.concatenate([best_i, part + a], 1)
                o = np.lexsort((all_i, -all_s), axis=1)[:, :k]
                best_s = np.take_along_axis(all_s, o, 1)
                best_i = np.take_along_axis(all_i, o, 1)
        np.save(os.path.join(CACHE, f"gt_scores{tag}.npy"), best_s)
        return best_i

    ids = cached_npy(f"gt_ids{tag}", compute)
    return ids, np.load(os.path.join(CACHE, f"gt_scores{tag}.npy"))


def _nearest(X, C, chunk=50_000):
    cn = (C * C).sum(1)
    out = np.empty(len(X), np.int64)
    for s in range(0, len(X), chunk):
        out[s : s + chunk] = np.argmin(cn[None] - 2 * X[s : s + chunk] @ C.T, 1)
    return out


def centroids(K, sample=2_000_000, iters=20):
    """k-means trained on a random sample of 2M rows."""

    def compute():
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(N, sample, replace=False))
        X = np.array(db_memmap()[idx])
        C = X[rng.choice(sample, K, replace=False)].copy()
        with timer(f"k-means K={K}"):
            for _ in range(iters):
                a = _nearest(X, C)
                cnt = np.bincount(a, minlength=K)
                S = np.zeros_like(C)
                np.add.at(S, a, X)
                empty = cnt == 0
                C[~empty] = S[~empty] / cnt[~empty, None]
                if empty.any():
                    C[empty] = X[rng.choice(sample, empty.sum(), replace=False)]
        return C

    return cached_npy(f"centroids_{K}", compute)


def assignments(K):
    """For every row: its 4 nearest centres (top4[:, 0] is its own list) and the SOAR second
    list (lambda = 1). Returns (top4, soar)."""

    def compute():
        C = centroids(K)
        cn = (C * C).sum(1)
        mm = db_memmap()
        top = np.empty((N, 4), np.int32)
        soar = np.empty(N, np.int32)
        with timer(f"assigning all rows to K={K} lists"):
            for s in range(0, N, 20_000):
                x = np.array(mm[s : s + 20_000])
                dist = cn[None] - 2 * (x @ C.T)
                p = np.argpartition(dist, 4, 1)[:, :4]
                p = np.take_along_axis(
                    p, np.argsort(np.take_along_axis(dist, p, 1), 1), 1
                )
                top[s : s + 20_000] = p
                # SOAR: ||x - c||^2 + lambda * <r, x - c>^2 / ||r||^2, r = residual to the first centre
                r = x - C[p[:, 0]]
                rn2 = (r * r).sum(1, keepdims=True) + 1e-12
                rc = (r * x).sum(1, keepdims=True) - r @ C.T
                loss = dist + rc**2 / rn2
                loss[np.arange(len(x)), p[:, 0]] = np.inf
                soar[s : s + 20_000] = np.argmin(loss, 1)
        np.save(os.path.join(CACHE, f"soar_{K}.npy"), soar)
        return top

    top = cached_npy(f"top4_{K}", compute)
    return top, np.load(os.path.join(CACHE, f"soar_{K}.npy"))


def rair(K, lam=0.5, n_cands=10):
    """RAIR second list (SIGMOD'26): among the 10 nearest lists pick argmin ||r'||^2 + lam * r.r'
    with r = c1 - x and r' = c' - x. If the vector's own list wins, it gets no copy (-1).
    Strict RAIR excludes the own list, so every vector gets two lists. Returns (rair, strict).
    """

    def compute():
        C = centroids(K)
        cn = (C * C).sum(1)
        mm = db_memmap()
        out = np.empty(N, np.int32)
        strict = np.empty(N, np.int32)
        with timer(f"RAIR assignment K={K}"):
            for s in range(0, N, 20_000):
                x = np.array(mm[s : s + 20_000])
                dist = cn[None] - 2 * (x @ C.T)
                p = np.argpartition(dist, n_cands, 1)[:, :n_cands]
                p = np.take_along_axis(
                    p, np.argsort(np.take_along_axis(dist, p, 1), 1), 1
                )
                R = C[p] - x[:, None, :]
                loss = (R * R).sum(2) + lam * np.einsum("nd,nkd->nk", R[:, 0], R)
                a = np.argmin(loss, 1)
                rows = np.arange(len(x))
                out[s : s + 20_000] = np.where(a == 0, -1, p[rows, a])
                strict[s : s + 20_000] = p[rows, 1 + np.argmin(loss[:, 1:], 1)]
        np.save(os.path.join(CACHE, f"srair_{K}.npy"), strict)
        return out

    r = cached_npy(f"rair_{K}", compute)
    return r, np.load(os.path.join(CACHE, f"srair_{K}.npy"))


def spann(K, eps, reps=4):
    """SPANN closure assignment (NeurIPS'21): a vector also goes into every list among its 4
    nearest whose squared distance is within (1 + eps) of the nearest one, and the RNG rule skips
    list j if an already chosen list c is closer to c_j than the vector is, d(c, c_j) < d(x, c_j).
    Returns (N, 4) list ids, -1 where no copy."""

    def compute():
        C = centroids(K)
        cn = (C * C).sum(1)
        top = assignments(K)[0]
        mm = db_memmap()
        out = np.full((N, reps), -1, np.int32)
        with timer(f"SPANN assignment K={K} eps={eps}"):
            for s in range(0, N, 200_000):
                x = np.array(mm[s : s + 200_000])
                t = np.asarray(top[s : s + 200_000, :reps]).astype(np.int64)
                cand = C[t]  # (n, 4, 64)
                d = (
                    1 + cn[t] - 2 * np.einsum("nd,nkd->nk", x, cand)
                )  # squared distance x -> c_j
                cc = (
                    cn[t][:, :, None]
                    + cn[t][:, None, :]
                    - 2 * np.einsum("nid,njd->nij", cand, cand)
                )  # c_i -> c_j
                keep = np.zeros(t.shape, bool)
                keep[:, 0] = True
                for j in range(1, reps):
                    ok = d[:, j] <= (1 + eps) * d[:, 0]
                    for i in range(j):
                        ok &= ~(keep[:, i] & (cc[:, i, j] < d[:, j]))
                    keep[:, j] = ok
                out[s : s + 200_000] = np.where(keep, t, -1)
        return out

    return cached_npy(f"spann_{K}_e{eps:g}", compute)


_lists = {}


def build_lists(K, spill="none"):
    """Inverted lists as three flat arrays, sorted by list:
    e_id = row id of each entry, e_cl = its list, offs[j]:offs[j+1] = the entries of list j.
    spill: none | second (2nd nearest centre, SPANN) | soar | rair | srair (strict RAIR)
    """
    key = (K, spill)
    if key in _lists:
        return _lists[key]
    top, soar = assignments(K)
    own = np.array(top[:, 0])
    ids = np.arange(N, dtype=np.int64)
    if spill == "none":
        e_id, e_cl = ids, own
    elif spill == "second":
        e_id, e_cl = np.concatenate([ids, ids]), np.concatenate(
            [own, np.array(top[:, 1])]
        )
    elif spill == "soar":
        e_id, e_cl = np.concatenate([ids, ids]), np.concatenate([own, soar])
    elif spill.startswith("spann"):  # spann0.3 = closure with eps 0.3 + RNG rule
        a = spann(K, float(spill[5:]))
        m = a >= 0
        e_id = np.broadcast_to(ids[:, None], a.shape)[m]
        e_cl = a[m]
    elif spill in ("rair", "srair"):
        sec = rair(K)[0 if spill == "rair" else 1]
        m = sec >= 0
        e_id, e_cl = np.concatenate([ids, ids[m]]), np.concatenate([own, sec[m]])
    else:
        raise ValueError(spill)
    o = np.argsort(e_cl, kind="stable")
    e_id, e_cl = e_id[o].astype(np.int32), e_cl[o].astype(np.int32)
    offs = np.zeros(K + 1, np.int64)
    offs[1:] = np.cumsum(np.bincount(e_cl, minlength=K))
    _lists[key] = (e_id, e_cl, offs)
    return _lists[key]
