"""Routers and the recall/cost sweep shared by the experiments."""

import re
import heapq
import numpy as np
from utils import *
from codes import kmeans, get_code
from index import centroids, build_lists, ground_truth


def open_lists(exact, mult, eps, maxp):
    """Adaptive opening, charged for every center re-checked."""
    taken = np.zeros(len(exact), bool)
    lists = []
    first, seen = None, 0
    while len(lists) < min(maxp, len(exact)):
        seen = min(len(exact), mult * (len(lists) + 1))
        free = np.flatnonzero(~taken[:seen])
        if len(free) == 0:
            break
        i = free[np.argmin(exact[free])]
        if first is None:
            first = exact[i]
        elif exact[i] > (1 + eps) * first:
            break
        taken[i] = True
        lists.append(i)
    return seen, np.array(lists, dtype=np.int64)


class ExactRouter:
    def __init__(self, Cn):
        self.Cn, self.cn2 = Cn, (Cn * Cn).sum(1)

    def __call__(self, q, maxp):
        return np.argsort(self.cn2 - 2 * self.Cn @ q)[:maxp]

    def cost(self, p):
        return len(self.Cn) * ROW_BYTES * UNIT


class Int8Router:
    """int8 centers, best mult * maxp re-checked."""

    def __init__(self, Cn, mult=2):
        self.Cn, self.cn2, self.mult = Cn, (Cn * Cn).sum(1), mult
        self.lo = Cn.min(0)
        self.st = (Cn.max(0) - self.lo) / 255
        self.code = np.rint((Cn - self.lo) / self.st).astype(np.float32)

    def approx(self, q):
        return self.cn2 - 2 * (self.code @ (q * self.st) + q @ self.lo)

    def __call__(self, q, maxp):
        m = min(len(self.Cn), self.mult * maxp)
        cand = np.argpartition(self.approx(q), m - 1)[:m]
        ex = self.cn2[cand] - 2 * (self.Cn[cand] @ q)
        return cand[np.argsort(ex)][:maxp]

    def _pool(self, q):
        """Centers this query can open, best PQ score first."""
        return np.argsort(self.approx(q), kind="stable")

    def _exact(self, q, cand):
        return (
            self.dist(q, cand)
            if hasattr(self, "dist")
            else 1 + self.cn2[cand] - 2 * (self.Cn[cand] @ q)
        )

    def adaptive(self, q, eps, maxp):
        """[(eps, routing cost, lists)]"""
        cand = self._pool(q)[: self.mult * maxp]
        exact = self._exact(q, cand)
        out = []
        for e in eps:
            w, pos = open_lists(exact, self.mult, e, maxp)
            out.append((e, self.cost(w / self.mult), cand[pos]))
        return out

    def cost(self, p):
        K = len(self.Cn)
        return K * 64 * UNIT + 512 + K * 4 + min(K, self.mult * p) * (ROW_BYTES + C)


class NestedRouter(Int8Router):
    """The first p lists only use the re-checks that cost(p) pays for."""

    def __call__(self, q, maxp):
        approx = self.approx(q)
        m = min(len(self.Cn), self.mult * maxp)
        cand = np.argpartition(approx, m - 1)[:m]
        cand = cand[np.argsort(approx[cand])]
        ex = self.cn2[cand] - 2 * (self.Cn[cand] @ q)
        order, seen = [], set()
        for p in range(1, maxp + 1):
            w = min(len(cand), self.mult * p)
            for i in np.argsort(ex[:w], kind="stable"):
                if len(order) >= p:
                    break
                c = int(cand[i])
                if c not in seen:
                    order.append(c)
                    seen.add(c)
        return np.array(order, dtype=np.int64)


class PQRouter(NestedRouter):
    """PQ centers and norms (nb bytes each), best mult * p re-checked."""

    def __init__(self, Cn, M=32, mult=4, nb=4):
        self.Cn, self.cn2, self.mult, self.M, self.nb = (
            Cn,
            (Cn * Cn).sum(1),
            mult,
            M,
            nb,
        )
        if nb == 4:
            self.cn2q = self.cn2
        elif nb == 2:
            self.cn2q = self.cn2.astype(np.float16).astype(np.float32)
        else:
            lo, hi = self.cn2.min(), self.cn2.max()
            self.cn2q = (
                lo + np.rint((self.cn2 - lo) / (hi - lo) * 255) * (hi - lo) / 255
            )
        ds = DIM // M
        self.cb = np.stack(
            [
                kmeans(Cn[:, m * ds : (m + 1) * ds], 16, 25, seed=40 + m)
                for m in range(M)
            ]
        )
        self.codes = np.stack(
            [
                np.argmin(
                    (self.cb[m] ** 2).sum(1)[None]
                    - 2 * Cn[:, m * ds : (m + 1) * ds] @ self.cb[m].T,
                    1,
                )
                for m in range(M)
            ],
            1,
        )

    def approx(self, q):
        lut = np.einsum("mkd,md->mk", self.cb, q.reshape(self.M, DIM // self.M))
        return self.cn2q - 2 * lut[np.arange(self.M)[None], self.codes].sum(1)

    def cost(self, p):
        K = len(self.Cn)
        cb_bytes = self.M * 16 * (DIM // self.M) * 4
        return (
            K * (self.M / 2) * UNIT
            + K * self.nb
            + cb_bytes * UNIT
            + min(K, self.mult * p) * (ROW_BYTES + C)
        )


class HierRouter(PQRouter):
    """G groups of centers, PQ scan of the best g groups."""

    def __init__(self, Cn, G=128, g=8, M=32, mult=4, nb=4):
        super().__init__(Cn, M, mult, nb)
        self.G, self.g = G, g
        self.S = kmeans(Cn, G, 25, seed=7)
        a = np.argmin((self.S * self.S).sum(1)[None] - 2 * Cn @ self.S.T, 1)
        self.members = [np.where(a == i)[0] for i in range(G)]
        self.s2 = (self.S * self.S).sum(1)
        self._n = 0

    def __call__(self, q, maxp):
        groups = np.argsort(self.s2 - 2 * self.S @ q)[: self.g]
        pool = np.concatenate([self.members[i] for i in groups])
        self._n = len(pool)
        lut = np.einsum("mkd,md->mk", self.cb, q.reshape(self.M, DIM // self.M))
        approx = self.cn2q[pool] - 2 * lut[
            np.arange(self.M)[None], self.codes[pool]
        ].sum(1)
        cand = pool[np.argsort(approx)][: self.mult * maxp]
        ex = self.cn2[cand] - 2 * (self.Cn[cand] @ q)
        order, seen = [], set()
        for p in range(1, min(maxp, len(cand)) + 1):
            w = min(len(cand), self.mult * p)
            for i in np.argsort(ex[:w], kind="stable"):
                if len(order) >= p:
                    break
                c = int(cand[i])
                if c not in seen:
                    order.append(c)
                    seen.add(c)
        return np.array(order, dtype=np.int64)

    def _pool(self, q):
        groups = np.argsort(self.s2 - 2 * self.S @ q)[: self.g]
        pool = np.concatenate([self.members[i] for i in groups])
        self._n = len(pool)
        lut = np.einsum("mkd,md->mk", self.cb, q.reshape(self.M, DIM // self.M))
        return pool[
            np.argsort(
                self.cn2q[pool]
                - 2 * lut[np.arange(self.M)[None], self.codes[pool]].sum(1),
                kind="stable",
            )
        ]

    def cost(self, p):
        cb_bytes = self.M * 16 * (DIM // self.M) * 4
        return (
            self.G * ROW_BYTES * UNIT  # group centers, float32
            + self.g * 16  # where each chosen group starts and ends
            + self._n
            * (
                (self.M / 2) * UNIT + self.nb
            )  # PQ codes and norms of the member centers
            + cb_bytes * UNIT
            + min(self._n, self.mult * p) * (ROW_BYTES + C)
        )


class BetaRouter(PQRouter):
    """Ranks by beta * ||c||^2 - 2 q.c."""

    def __init__(self, Cn, beta, M=32, mult=4):
        super().__init__(Cn * beta if beta > 0 else Cn, M, mult)
        self.beta, self.Craw = beta, Cn
        if beta == 0:  # inner product only: ignore the norms
            self.cn2 = np.zeros(len(Cn), np.float32)

    def dist(self, q, order):
        c = self.Craw[order]
        return (
            1 + self.beta * self.beta * (c * c).sum(1) - 2 * self.beta * (c @ q)
            if self.beta > 0
            else 1 - (c @ q)
        )


class GraphRouter(PQRouter):
    """Best-first walk on a graph of the centers."""

    def __init__(self, Cn, D=24, ef=128, G=32, M=32, mult=8, nb=1):
        super().__init__(Cn, M, mult, nb)
        self.D, self.ef, self.G = D, ef, G
        self.entry = kmeans(Cn, G, 25, seed=11)
        self.starts = np.argmin((Cn * Cn).sum(1)[None] - 2 * self.entry @ Cn.T, 1)
        self.nbr = cached_npy(f"centre_graph_{len(Cn)}_{D}", lambda: self._build(D))
        self._n = self._exp = 0

    def _build(self, D, pool=200):
        """Neighbor selection as in HNSW."""
        C, cn2 = self.Cn, self.cn2
        out = np.zeros((len(C), D), np.uint16)
        for a in range(0, len(C), 256):
            d = cn2[a : a + 256, None] + cn2[None] - 2 * C[a : a + 256] @ C.T
            near = np.argpartition(d, pool, 1)[:, : pool + 1]
            for i, row in enumerate(near):
                me = a + i
                row = row[row != me]
                row = row[np.argsort(d[i, row])]
                pts = C[row]
                dd = cn2[row][:, None] + cn2[row][None] - 2 * pts @ pts.T
                kept, skipped = [], []
                for j in range(len(row)):
                    if len(kept) < D and all(dd[j, k] >= d[i, row[j]] for k in kept):
                        kept.append(j)
                    else:
                        skipped.append(j)
                out[me] = row[(kept + skipped)[:D]]
        return out

    def _pool(self, q):
        approx = self.approx(q)
        start = self.starts[np.argmin(((self.entry - q) ** 2).sum(1))]
        seen = {int(start)}
        todo = [(float(approx[start]), int(start))]
        best = [-todo[0][0]]  # the ef best scores seen
        self._exp = 0
        while todo:
            s, c = heapq.heappop(todo)
            if len(best) >= self.ef and s > -best[0]:
                break
            self._exp += 1
            for x in self.nbr[c].tolist():
                if x not in seen:
                    seen.add(x)
                    a = float(approx[x])
                    if len(best) < self.ef or a < -best[0]:
                        heapq.heappush(todo, (a, x))
                        heapq.heappush(best, -a)
                        if len(best) > self.ef:
                            heapq.heappop(best)
        pool = np.fromiter(seen, np.int64)
        self._n = len(pool)
        return pool[np.argsort(approx[pool], kind="stable")]

    def __call__(self, q, maxp):
        cand = self._pool(q)[: self.mult * maxp]
        ex = self.cn2[cand] - 2 * (self.Cn[cand] @ q)
        order, used = [], set()
        for p in range(1, min(maxp, len(cand)) + 1):
            w = min(len(cand), self.mult * p)
            for i in np.argsort(ex[:w], kind="stable"):
                if len(order) >= p:
                    break
                c = int(cand[i])
                if c not in used:
                    order.append(c)
                    used.add(c)
        return np.array(order, dtype=np.int64)

    def cost(self, p):
        cb_bytes = self.M * 16 * (DIM // self.M) * 4
        return (
            self.G * ROW_BYTES * UNIT
            + cb_bytes * UNIT
            + self._n * ((self.M / 2) * UNIT + self.nb)
            + self._exp * self.D * 2
            + min(self._n, self.mult * p) * (ROW_BYTES + C)
        )


class TwoLevelRouter(PQRouter):
    """PQ scan of the B closest branches, B = max(bmin, per * knob)."""

    def __init__(self, Cn, T=256, bmin=16, per=3, M=32, mult=4, nb=4):
        super().__init__(Cn, M, mult, nb)
        self.T, self.bmin, self.per = T, bmin, per
        self.top = kmeans(Cn.astype(np.float32), T, 50, seed=0).astype(np.float32)
        self.t2 = (self.top.astype(np.float64) ** 2).sum(1).astype(np.float32)
        a = np.argmin(self.t2[None] - 2 * Cn @ self.top.T, 1)
        self.members = [np.where(a == i)[0] for i in range(T)]
        self.cb_bytes = M * 16 * (DIM // M) * 4

    def branches(self, knob):
        return min(self.T, max(self.bmin, int(np.ceil(self.per * knob))))

    def fixed_cost(self, b, n):
        """Cost before the re-checks."""
        return (
            self.T * (ROW_BYTES * UNIT + 4)
            + b * 16
            + self.cb_bytes * UNIT
            + n * ((self.M / 2) * UNIT + self.nb)
        )

    def adaptive(self, q, eps, maxp):
        d = 1 + self.t2 - 2 * (self.top.astype(np.float64) @ q)
        order = np.argsort(d, kind="stable")
        lut = np.einsum("mkd,md->mk", self.cb, q.reshape(self.M, DIM // self.M))
        approx = self.cn2q - 2 * lut[np.arange(self.M)[None], self.codes].sum(1)
        out = []
        for e in eps:
            b = self.branches(round(e * 100))
            pool = np.concatenate([self.members[i] for i in order[:b]])
            cand = pool[np.argsort(approx[pool], kind="stable")][: self.mult * maxp]
            w, pos = open_lists(self._exact(q, cand), self.mult, e, maxp)
            out.append(
                (e, self.fixed_cost(b, len(pool)) + w * (ROW_BYTES + C), cand[pos])
            )
        return out


class MultiIndex:
    """Inverted multi-index, 256 x 256 lists."""

    def __init__(self, X, K1=256):
        rng = np.random.default_rng(8)
        s = X[rng.choice(N, 1_000_000, replace=False)]
        h = DIM // 2
        self.K1 = K1
        self.C1 = kmeans(s[:, :h], K1, 20, seed=1)
        self.C2 = kmeans(s[:, h:], K1, 20, seed=2)
        a1, a2 = np.empty(N, np.int32), np.empty(N, np.int32)
        for a in range(0, N, 2_000_000):
            x = X[a : a + 2_000_000]
            a1[a : a + 2_000_000] = np.argmin(
                (self.C1**2).sum(1)[None] - 2 * x[:, :h] @ self.C1.T, 1
            )
            a2[a : a + 2_000_000] = np.argmin(
                (self.C2**2).sum(1)[None] - 2 * x[:, h:] @ self.C2.T, 1
            )
        cell = a1.astype(np.int64) * K1 + a2
        o = np.argsort(cell, kind="stable")
        self.e_id, self.e_cl = o.astype(np.int32), cell[o].astype(np.int32)
        self.offs = np.zeros(K1 * K1 + 1, np.int64)
        self.offs[1:] = np.cumsum(np.bincount(cell, minlength=K1 * K1))
        I, J = np.meshgrid(np.arange(K1), np.arange(K1), indexing="ij")
        self.Cn = np.concatenate([self.C1[I.ravel()], self.C2[J.ravel()]], 1).astype(
            np.float32
        )

    def __call__(self, q, maxp):
        h = DIM // 2
        d1 = (self.C1**2).sum(1) - 2 * self.C1 @ q[:h]
        d2 = (self.C2**2).sum(1) - 2 * self.C2 @ q[h:]
        return np.argsort((d1[:, None] + d2[None]).ravel())[:maxp]

    def cost(self, p):
        return 2 * self.K1 * (DIM // 2 * 4) * UNIT


def add(acc, key, X, q, truth, s, ent, n, p, reranks, pool, e_id, base):
    k = min(n, pool)
    top = np.argpartition(-s, k - 1)[:k] if k < n else np.arange(n)
    top = top[np.argsort(-s[top], kind="stable")]
    ids = e_id[ent[top]]
    _, first = np.unique(ids, return_index=True)  # a spilled vector can show up twice
    cand = ids[np.sort(first)]
    for R in reranks:
        c = cand[:R]
        ex = X[c] @ q
        best10 = c[np.lexsort((c, -ex))[:10]]
        a = acc.setdefault((key, R), [0.0, 0.0, 0.0, 0.0])
        a[0] += len(truth & set(best10.tolist())) / 10
        a[1] += base + len(c) * RERANK
        a[2] += n
        a[3] += p


def sweep(
    X,
    Qs,
    gt,
    Cn,
    e_id,
    offs,
    code,
    router,
    nprobes,
    reranks,
    eps=None,
    probes=None,
    extra=0.0,
):
    """(recall, cost) for every (nprobe, R). With eps, nprobe is eps.
    probes(qi, dq) gives any other rule, extra is added to every query's cost."""
    cn2 = (Cn * Cn).sum(1)
    maxp, pool = max(nprobes), 3 * max(reranks)
    acc = {}
    for qi in range(len(Qs)):
        q = Qs[qi]
        qcent = Cn @ q
        truth = set(gt[qi])
        if eps is not None and probes is None:
            chosen = router.adaptive(q, eps, maxp)
            opened = np.unique(np.concatenate([c for _, _, c in chosen]))
            sizes = offs[opened + 1] - offs[opened]
            ent = np.concatenate(
                [np.arange(offs[c], offs[c + 1]) for c in opened[sizes > 0]]
            )
            owner = np.repeat(opened, sizes)
            s_all = code.score(q, qcent[owner], ent)
            for key, route_cost, lists in chosen:
                mine = np.isin(owner, lists)
                n = int(mine.sum())
                if n:
                    add(
                        acc,
                        key,
                        X,
                        q,
                        truth,
                        s_all[mine],
                        ent[mine],
                        n,
                        len(lists),
                        reranks,
                        pool,
                        e_id,
                        route_cost
                        + len(lists) * 16
                        + n * code.bytes * UNIT
                        + code.fixed
                        + extra,
                    )
            continue
        order = router(q, maxp)
        sizes = offs[order + 1] - offs[order]
        ent = np.concatenate(
            [np.arange(offs[c], offs[c + 1]) for c in order[sizes > 0]]
        )
        bnd = np.cumsum(sizes)
        s = code.score(q, qcent[np.repeat(order, sizes)], ent)
        if probes is not None:
            settings = probes(
                qi,
                (
                    router.dist(q, order)
                    if hasattr(router, "dist")
                    else 1 + cn2[order] - 2 * qcent[order]
                ),
            )
        else:
            settings = [(p, p) for p in nprobes if p <= len(order)]
        for key, p in settings:
            n = int(bnd[p - 1])
            if n:
                add(
                    acc,
                    key,
                    X,
                    q,
                    truth,
                    s[:n],
                    ent[:n],
                    n,
                    p,
                    reranks,
                    pool,
                    e_id,
                    extra
                    + router.cost(p)
                    + p * 16
                    + n * code.bytes * UNIT
                    + code.fixed,
                )
    nq = len(Qs)
    return [
        dict(
            nprobe=k[0],
            R=k[1],
            recall=v[0] / nq,
            cost=v[1] / nq,
            scanned=v[2] / nq,
            lists=v[3] / nq,
        )
        for k, v in acc.items()
    ]


# knob grids, the same ones the report used
NPROBE = {
    1024: [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64],
    4096: [2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192],
}
NPROBE_FINE = {
    4096: [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128],
    16384: [
        2,
        3,
        4,
        5,
        6,
        8,
        10,
        12,
        16,
        20,
        24,
        32,
        40,
        48,
        64,
        80,
        96,
        128,
        160,
        192,
        256,
        320,
    ],
    65536: [16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192],
}
RERANKS = [10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000]
RERANKS_FINE = [
    10,
    20,
    30,
    50,
    75,
    100,
    150,
    200,
    300,
    400,
    500,
    750,
    1000,
    1500,
    2000,
    3000,
]
EPS = [
    0.01,
    0.02,
    0.03,
    0.04,
    0.05,
    0.06,
    0.08,
    0.10,
    0.12,
    0.15,
    0.18,
    0.22,
    0.27,
    0.33,
    0.40,
    0.50,
    0.62,
    0.75,
    0.90,
    1.10,
    1.35,
]


def make_router(kind, Cn):
    if kind == "exact":
        return ExactRouter(Cn)
    if kind == "int8":
        return Int8Router(Cn, 2)
    if kind == "int8n":  # cost(p) pays for exactly the re-checks used for p lists
        return NestedRouter(Cn, 2)
    if kind.startswith(
        "beta"
    ):  # beta0.5 = rank by 0.5 ||c||^2 - 2 q.c, PQ centers, re-check 4p
        return BetaRouter(Cn, float(kind[4:]))
    m = re.fullmatch(r"two(\d+)(?:r(\d+)n(\d))?", kind)
    if (
        m
    ):  # two256 = 256 top centers, B = max(16, 3 * knob), two256r8n1 = re-check 8p, 1-byte norms
        T, r, nb = m.groups()
        return TwoLevelRouter(Cn, int(T), mult=int(r or 4), nb=int(nb or 4))
    m = re.fullmatch(r"graphD(\d+)e(\d+)G(\d+)r(\d+)", kind)
    if m:  # graphD24e128G32r8 = 24 neighbors, beam 128, 32 entries, re-check 8p
        D, ef, G, r = map(int, m.groups())
        return GraphRouter(Cn, D, ef, G, 32, r, 1)
    m = re.fullmatch(r"(?:hier(\d+)x(\d+))?pq?M(\d+)r(\d+)n(\d)", kind)
    if m:  # pM16r8n1 = 16 sub-vectors, re-check 8p, 1-byte norms
        G, g, M, r, nb = (
            m.groups()
        )  # hier128x64pM16r8n1 = the same inside 64 of 128 groups
        if G:
            return HierRouter(Cn, int(G), int(g), int(M), int(r), int(nb))
        return PQRouter(Cn, int(M), int(r), int(nb))
    if kind.startswith("hier"):  # hier128x8 = 128 groups, open the best 8
        G, g = kind[4:].split("x")
        return HierRouter(Cn, int(G), int(g))
    if kind.startswith("pq"):  # pq4 = PQ centers, re-check the best 4p
        return PQRouter(Cn, 32, int(kind[2:]))
    raise ValueError(kind)


def run(K, spill, code_name, router="exact", fine=False, adaptive=False):
    """One configuration, cached in results/."""
    name = (
        f"ivf{K}_{spill}_{code_name}_{router}"
        + ("_fine" if fine else "")
        + ("_paid" if adaptive else "")
    )
    if NQ != 500:
        name += f"_q{NQ}"
    name += QSET_TAG.replace("_", "_b")

    def compute():
        X = load_db()
        Qs = load_queries()[:NQ]
        gt = ground_truth(tag=QSET_TAG)[0][:NQ, :10]
        if K == 65536:  # the multi-index builds its own lists
            imi = MultiIndex(X)
            Cn, e_id, e_cl, offs, r = imi.Cn, imi.e_id, imi.e_cl, imi.offs, imi
        else:
            Cn = centroids(K)
            e_id, e_cl, offs = build_lists(K, spill)
            r = make_router(router, Cn)
        code = get_code(code_name, K, spill, X, Cn, e_id, e_cl)
        nprobes = NPROBE_FINE[K] if fine else NPROBE[K]
        reranks = RERANKS_FINE if fine else RERANKS
        with timer(f"sweep {name}"):
            return sweep(
                X,
                Qs,
                gt,
                Cn,
                e_id,
                offs,
                code,
                r,
                nprobes,
                reranks,
                EPS if adaptive else None,
            )

    rows = cached_json(name, compute)
    report(name, rows)
    return rows
