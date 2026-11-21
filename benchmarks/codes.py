"""Compressed codes for list entries. Every code works on the residual r = x - c (c = centre of
the list the entry is in), and score() returns the estimated dot product <q, x> = <q, c> + <q, r>.

name        what it is                                   bytes
pq16        PQ, 16 pieces x 256 choices (8 bit)          16
pq8         PQ, 8 pieces x 256 choices                   8
pq32x4      4-bit PQ, 32 pieces x 16 choices             16
pq16x4      4-bit PQ, 16 pieces x 16 choices             8
sq4 / sq8   scalar quantisation, 4 or 8 bits per number  32 / 64
rabitq1     RaBitQ, 1 bit per number + 2 small floats    12
erabitq2    Extended RaBitQ, 2 bits per number           18
turboM2     TurboQuant mse, 2 bits per number            18
turboP2     TurboQuant prod (1 bit mse + 1 bit QJL)      20
opq32x4     OPQ rotation + 4-bit PQ                      16
aniso32x4   anisotropic 4-bit PQ (ScaNN, eta = 4)        16
aniso16x4   anisotropic 4-bit PQ, 8 bytes                8
"""

import json
import numpy as np
from utils import *


def kmeans(X, k, iters, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        a = np.argmin((C * C).sum(1)[None] - 2 * X @ C.T, 1)
        cnt = np.bincount(a, minlength=k)
        S = np.zeros_like(C)
        np.add.at(S, a, X)
        nz = cnt > 0
        C[nz] = S[nz] / cnt[nz, None]
    return C


def random_rotation(seed):
    return np.linalg.qr(np.random.default_rng(seed).standard_normal((DIM, DIM)))[
        0
    ].astype(np.float32)


class Code:
    name = ""
    bytes = 0  # stored per entry, read and compared during the scan
    fixed = (
        0.0  # paid once per query (reading the codebook, building the lookup table...)
    )

    def score(self, q, qc, ent):
        raise NotImplementedError

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        meta = {"class": type(self).__name__}
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                np.save(os.path.join(folder, k + ".npy"), v)
            else:
                meta[k] = v
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump(meta, f)

    @staticmethod
    def load(folder):
        with open(os.path.join(folder, "meta.json")) as f:
            meta = json.load(f)
        obj = object.__new__(CLASSES[meta.pop("class")])
        obj.__dict__.update(meta)
        for f in os.listdir(folder):
            if f.endswith(".npy"):
                setattr(obj, f[:-4], np.load(os.path.join(folder, f)))
        return obj


class SQ(Code):
    """Every number rounded to one of 2^bits levels between its 0.1% and 99.9% quantiles."""

    def __init__(self, X, Cn, e_id, e_cl, bits=8):
        self.name, self.bytes = f"sq{bits}", DIM * bits // 8
        L = 2**bits
        s = np.random.default_rng(1).choice(len(e_id), 500_000, replace=False)
        R = X[e_id[s]] - Cn[e_cl[s]]
        self.lo = np.quantile(R, 0.001, 0).astype(np.float32)
        hi = np.quantile(R, 0.999, 0).astype(np.float32)
        self.step = (hi - self.lo) / (L - 1)
        self.codes = np.empty((len(e_id), DIM), np.uint8)
        for a in range(0, len(e_id), 2_000_000):
            r = X[e_id[a : a + 2_000_000]] - Cn[e_cl[a : a + 2_000_000]]
            self.codes[a : a + 2_000_000] = np.clip(
                np.rint((r - self.lo) / self.step), 0, L - 1
            )
        self.fixed = 512  # lo and step, 64 floats each

    def score(self, q, qc, ent):
        return (
            qc
            + float(q @ self.lo)
            + self.codes[ent].astype(np.float32) @ (q * self.step)
        )


class PQ(Code):
    """Product quantisation of the residual: M pieces, each replaced by the nearest of ksub
    learned points. Scoring is a sum of M lookups in a table built once per query."""

    def __init__(self, X, Cn, e_id, e_cl, M=16, ksub=256):
        self.M, self.ksub = M, ksub
        self.name = f"pq{M}" if ksub == 256 else f"pq{M}x{int(np.log2(ksub))}"
        self.bytes = M * int(np.log2(ksub)) / 8
        ds = DIM // M
        s = np.random.default_rng(2).choice(len(e_id), 200_000, replace=False)
        R = X[e_id[s]] - Cn[e_cl[s]]
        self.cb = np.stack(
            [kmeans(R[:, m * ds : (m + 1) * ds], ksub, 15, seed=m) for m in range(M)]
        )
        self.codes = np.empty((len(e_id), M), np.uint8)
        for a in range(0, len(e_id), 1_000_000):
            r = X[e_id[a : a + 1_000_000]] - Cn[e_cl[a : a + 1_000_000]]
            for m in range(M):
                cb = self.cb[m]
                self.codes[a : a + 1_000_000, m] = np.argmin(
                    (cb * cb).sum(1)[None] - 2 * r[:, m * ds : (m + 1) * ds] @ cb.T, 1
                )
        cb_bytes = M * ksub * ds * 4
        self.fixed = cb_bytes * UNIT  # read the codebook and compare the query with it

    def score(self, q, qc, ent):
        ds = DIM // self.M
        lut = np.einsum("mkd,md->mk", self.cb, q.reshape(self.M, ds))
        return qc + lut[np.arange(self.M)[None], self.codes[ent]].sum(1)


class AnisoPQ(PQ):
    """Same codebook as PQ, but every code is re-picked to minimise
    ||e||^2 + (eta - 1) <e, x/|x|>^2, so error along the vector's own direction counts eta times.
    """

    def __init__(self, X, Cn, e_id, e_cl, M=32, ksub=16, eta=4.0, passes=2):
        super().__init__(X, Cn, e_id, e_cl, M, ksub)
        self.name = f"aniso{M}x{int(np.log2(ksub))}"
        ds, n = DIM // M, len(e_id)
        for a in range(0, n, 500_000):
            b = min(n, a + 500_000)
            x = X[e_id[a:b]]
            r = x - Cn[e_cl[a:b]]
            codes = self.codes[a:b].astype(np.int64)
            e = r - np.concatenate([self.cb[m][codes[:, m]] for m in range(M)], 1)
            for _ in range(passes):
                for m in range(M):
                    sl = slice(m * ds, (m + 1) * ds)
                    par0 = (e * x).sum(1) - (e[:, sl] * x[:, sl]).sum(1)
                    n0 = (e * e).sum(1) - (e[:, sl] ** 2).sum(1)
                    ek = r[:, None, sl] - self.cb[m][None]
                    par = par0[:, None] + (ek * x[:, None, sl]).sum(2)
                    k = np.argmin(n0[:, None] + (ek**2).sum(2) + (eta - 1) * par**2, 1)
                    codes[:, m] = k
                    e[:, sl] = ek[np.arange(len(k)), k]
            self.codes[a:b] = codes.astype(np.uint8)


class _Rotated:
    """X @ R computed only for the rows asked for, so the 5 GB array is never copied."""

    def __init__(self, X, R):
        self.X, self.R = X, R

    def __getitem__(self, i):
        return self.X[i] @ self.R


class OPQ(PQ):
    """Learn a rotation R (alternating PQ and orthogonal Procrustes), then 4-bit PQ in the
    rotated space."""

    def __init__(self, X, Cn, e_id, e_cl, M=32, ksub=16, iters=8):
        s = np.random.default_rng(4).choice(len(e_id), 100_000, replace=False)
        Rs = X[e_id[s]] - Cn[e_cl[s]]
        R = np.eye(DIM, dtype=np.float32)
        ds = DIM // M
        for _ in range(iters):
            Y = Rs @ R
            rec = np.empty_like(Y)
            for m in range(M):
                cb = kmeans(Y[:, m * ds : (m + 1) * ds], ksub, 6, seed=m)
                rec[:, m * ds : (m + 1) * ds] = cb[
                    np.argmin(
                        (cb * cb).sum(1)[None] - 2 * Y[:, m * ds : (m + 1) * ds] @ cb.T,
                        1,
                    )
                ]
            U, _, Vt = np.linalg.svd(Rs.T @ rec)
            R = (U @ Vt).astype(np.float32)
        super().__init__(_Rotated(X, R), Cn @ R, e_id, e_cl, M, ksub)
        self.R = R
        self.name = f"opq{M}x{int(np.log2(ksub))}"
        self.fixed += DIM * DIM * 4

    def score(self, q, qc, ent):
        return super().score(q @ self.R, qc, ent)


class RaBitQ(Code):
    """1-bit RaBitQ: random rotation, keep the sign of each number, plus ||r|| and <xbar, o>
    as float16. 8 + 2 + 2 = 12 bytes."""

    def __init__(self, X, Cn, e_id, e_cl):
        self.name, self.bytes = "rabitq1", 12
        self.P = np.linalg.qr(np.random.default_rng(3).standard_normal((DIM, DIM)))[
            0
        ].astype(np.float32)
        n = len(e_id)
        self.bits = np.empty((n, DIM), np.int8)
        self.rn = np.empty(n, np.float16)
        self.xo = np.empty(n, np.float16)
        for a in range(0, n, 2_000_000):
            r = X[e_id[a : a + 2_000_000]] - Cn[e_cl[a : a + 2_000_000]]
            rn = np.linalg.norm(r, axis=1) + 1e-12
            o = r / rn[:, None]
            b = np.where(o @ self.P >= 0, 1, -1).astype(np.int8)
            self.bits[a : a + 2_000_000] = b
            self.rn[a : a + 2_000_000] = rn
            self.xo[a : a + 2_000_000] = (b.astype(np.float32) @ self.P.T * o).sum(
                1
            ) / np.sqrt(DIM)
        self.fixed = DIM * DIM * 4

    def score(self, q, qc, ent):
        qr = (q @ self.P) / np.sqrt(DIM)
        est = (self.bits[ent].astype(np.float32) @ qr) / self.xo[ent].astype(np.float32)
        return qc + self.rn[ent].astype(np.float32) * est


class ExtRaBitQ(Code):
    """B-bit Extended RaBitQ: rotate, normalise, pick the rescaling that best matches the
    direction, store B-bit ints + one float16 correction factor."""

    def __init__(self, X, Cn, e_id, e_cl, B=2, n_scales=48):
        self.name, self.bytes = f"erabitq{B}", DIM * B / 8 + 2
        self.P = random_rotation(21)
        self.fixed = DIM * DIM * 4
        L = 2**B
        self.half = (L - 1) / 2
        scales = (
            np.linspace(0.5, 3.0 * L, n_scales).astype(np.float32) * np.sqrt(DIM) / 8
        )
        n = len(e_id)
        self.xu = np.empty((n, DIM), np.uint8)
        self.fac = np.empty(n, np.float16)
        for a in range(0, n, 50_000):
            r = X[e_id[a : a + 50_000]] - Cn[e_cl[a : a + 50_000]]
            rn = np.linalg.norm(r, axis=1) + 1e-12
            o = (r @ self.P) / rn[:, None]
            best = np.full(len(r), -1.0, np.float32)
            bu = np.zeros((len(r), DIM), np.uint8)
            for t in scales:
                u = np.clip(np.rint(t * o + self.half), 0, L - 1)
                xh = u - self.half
                cs = (xh * o).sum(1) / (np.linalg.norm(xh, axis=1) + 1e-12)
                w = cs > best
                best[w], bu[w] = cs[w], u[w]
            xh = bu.astype(np.float32) - self.half
            self.xu[a : a + 50_000] = bu
            self.fac[a : a + 50_000] = rn / (np.linalg.norm(xh, axis=1) * best + 1e-12)

    def score(self, q, qc, ent):
        y = q @ self.P
        return qc + self.fac[ent].astype(np.float32) * (
            self.xu[ent].astype(np.float32) @ y - self.half * y.sum()
        )


class TurboQuant(Code):
    """TurboQuant: random rotation, then the same Lloyd-Max levels for every number (no training).
    mse: B bits per number + ||r||. prod: B-1 bits + a 1-bit QJL sketch of the rounding error.
    """

    LLOYD_MAX = {
        1: [0.7979],
        2: [0.4528, 1.5104],
    }  # optimal levels for a standard Gaussian

    def __init__(self, X, Cn, e_id, e_cl, B=2, prod=False):
        self.B, self.prod = B, prod
        self.name = f"turbo{'P' if prod else 'M'}{B}"
        pos = np.array(self.LLOYD_MAX[B - 1 if prod else B], np.float32) / np.sqrt(DIM)
        self.cb = np.concatenate([-pos[::-1], pos])
        self.thr = (self.cb[1:] + self.cb[:-1]) / 2
        self.P = random_rotation(31)
        self.S = (
            np.random.default_rng(32).standard_normal((DIM, DIM)).astype(np.float32)
        )
        self.bytes = DIM * B / 8 + 2 * (2 if prod else 1)
        self.fixed = DIM * DIM * 4 * (2 if prod else 1)
        n = len(e_id)
        self.idx = np.empty((n, DIM), np.uint8)
        self.rn = np.empty(n, np.float16)
        if prod:
            self.sg = np.empty((n, DIM), np.int8)
            self.en = np.empty(n, np.float16)
        for a in range(0, n, 500_000):
            r = X[e_id[a : a + 500_000]] - Cn[e_cl[a : a + 500_000]]
            rn = np.linalg.norm(r, axis=1) + 1e-12
            o = (r @ self.P) / rn[:, None]
            idx = np.searchsorted(self.thr, o).astype(np.uint8)
            self.idx[a : a + 500_000], self.rn[a : a + 500_000] = idx, rn
            if prod:
                err = o - self.cb[idx]
                self.sg[a : a + 500_000] = np.where(err @ self.S.T >= 0, 1, -1)
                self.en[a : a + 500_000] = np.linalg.norm(err, axis=1)

    def score(self, q, qc, ent):
        y = q @ self.P
        est = self.cb[self.idx[ent]] @ y
        if self.prod:
            est = est + np.sqrt(np.pi / 2) / DIM * self.en[ent].astype(np.float32) * (
                self.sg[ent].astype(np.float32) @ (self.S @ y)
            )
        return qc + self.rn[ent].astype(np.float32) * est


CLASSES = {c.__name__: c for c in (SQ, PQ, AnisoPQ, OPQ, RaBitQ, ExtRaBitQ, TurboQuant)}


def make_code(name, X, Cn, e_id, e_cl):
    if name.startswith("aniso"):
        M, b = name[5:].split("x")
        return AnisoPQ(X, Cn, e_id, e_cl, int(M), 2 ** int(b))
    if name.startswith("opq"):
        M, b = name[3:].split("x")
        return OPQ(X, Cn, e_id, e_cl, int(M), 2 ** int(b))
    if name.startswith("pq"):
        M, _, b = name[2:].partition("x")
        return PQ(X, Cn, e_id, e_cl, int(M), 2 ** int(b or 8))
    if name.startswith("sq"):
        return SQ(X, Cn, e_id, e_cl, int(name[2:]))
    if name == "rabitq1":
        return RaBitQ(X, Cn, e_id, e_cl)
    if name.startswith("erabitq"):
        return ExtRaBitQ(X, Cn, e_id, e_cl, int(name[7:]))
    if name.startswith("turbo"):
        return TurboQuant(X, Cn, e_id, e_cl, int(name[6:]), prod=name[5] == "P")
    raise ValueError(name)


def get_code(name, K, spill, X, Cn, e_id, e_cl):
    """Encode every list entry once and keep it in cache/codes/ (a few hundred MB each)."""
    folder = os.path.join(CACHE, "codes", f"{K}_{spill}_{name}")
    if os.path.exists(os.path.join(folder, "meta.json")) and not REDO:
        return Code.load(folder)
    with timer(f"encoding {name} for K={K} {spill}"):
        code = make_code(name, X, Cn, e_id, e_cl)
    code.save(folder)
    return code
