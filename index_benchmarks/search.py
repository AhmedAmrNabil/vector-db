import numpy as np
from utils import *
from codes import kmeans, get_code
from index import centroids, build_lists, ground_truth


def open_lists(exact, mult, eps, maxp):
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
    """float32 centres: read and compare all K of them."""

    def __init__(self, Cn):
        self.Cn, self.cn2 = Cn, (Cn * Cn).sum(1)

    def __call__(self, q, maxp):
        return np.argsort(self.cn2 - 2 * self.Cn @ q)[:maxp]

    def cost(self, p):
        return len(self.Cn) * ROW_BYTES * UNIT


class Int8Router:
    """int8 centres (64 B each), then the best mult * maxp re-checked in float32."""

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
        return np.argsort(self.approx(q), kind="stable")

    def _exact(self, q, cand):
        return (
            self.dist(q, cand)
            if hasattr(self, "dist")
            else 1 + self.cn2[cand] - 2 * (self.Cn[cand] @ q)
        )

    def adaptive(self, q, eps, maxp):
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
    """Same idea, but the first p lists only use the re-check of the first mult * p candidates,
    which is exactly what cost(p) pays for. Needed when one sweep reuses the order for many p.
    """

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
    """Centres stored as 4-bit PQ codes (M/2 bytes each) + ||c||^2, best mult * p re-checked."""

    def __init__(self, Cn, M=32, mult=4):
        self.Cn, self.cn2, self.mult, self.M = Cn, (Cn * Cn).sum(1), mult, M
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
        return self.cn2 - 2 * lut[np.arange(self.M)[None], self.codes].sum(1)

    def cost(self, p):
        K = len(self.Cn)
        cb_bytes = self.M * 16 * (DIM // self.M) * 4
        return (
            K * (self.M / 2) * UNIT
            + K * 4
            + cb_bytes * UNIT
            + min(K, self.mult * p) * (ROW_BYTES + C)
        )


class TwoLevelRouter(PQRouter):
    def __init__(self, Cn, T=256, bmin=16, per=3, M=32, mult=4):
        super().__init__(Cn, M, mult)
        self.nb, self.cn2q = 4, self.cn2
        self.T, self.bmin, self.per = T, bmin, per
        self.top = kmeans(Cn.astype(np.float32), T, 50, seed=0).astype(np.float32)
        self.t2 = (self.top.astype(np.float64) ** 2).sum(1).astype(np.float32)
        a = np.argmin(self.t2[None] - 2 * Cn @ self.top.T, 1)
        self.members = [np.where(a == i)[0] for i in range(T)]
        self.cb_bytes = M * 16 * (DIM // M) * 4

    def branches(self, knob):
        return min(self.T, max(self.bmin, int(np.ceil(self.per * knob))))

    def fixed_cost(self, b, n):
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
    """Inverted multi-index (CVPR'12): k-means with 256 centres on each half of the vector,
    a list is a pair (left, right), so 65,536 lists. Routing compares 2 x 256 half-centres.
    """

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


def sweep(X, Qs, gt, Cn, e_id, offs, code, router, nprobes, reranks, eps=None):
    maxp, pool = max(nprobes), 3 * max(reranks)
    acc = {}
    for qi in range(len(Qs)):
        q = Qs[qi]
        qcent = Cn @ q
        if eps is None:
            order = router(q, maxp)
            choices = [(p, router.cost(p), order[:p]) for p in nprobes]
        else:
            choices = router.adaptive(q, eps, maxp)
        opened = np.unique(np.concatenate([lists for _, _, lists in choices]))
        sizes = offs[opened + 1] - offs[opened]
        ent = np.concatenate(
            [np.arange(offs[c], offs[c + 1]) for c in opened[sizes > 0]]
        )
        owner = np.repeat(opened, sizes)
        s_all = code.score(q, qcent[owner], ent)
        truth = set(gt[qi])
        for key, route_cost, lists in choices:
            p = len(lists)
            mine = np.isin(owner, lists)
            n = int(mine.sum())
            if n == 0:
                continue
            s, ent_n = s_all[mine], ent[mine]
            k = min(n, pool)
            top = np.argpartition(-s, k - 1)[:k] if k < n else np.arange(n)
            top = top[np.argsort(-s[top], kind="stable")]
            ids = e_id[ent_n[top]]
            _, first = np.unique(ids, return_index=True)
            cand = ids[np.sort(first)]
            for R in reranks:
                c = cand[:R]
                ex = X[c] @ q
                best10 = c[np.lexsort((c, -ex))[:10]]
                rec = len(truth & set(best10.tolist())) / 10
                cost = (
                    route_cost
                    + p * 16
                    + n * code.bytes * UNIT
                    + code.fixed
                    + len(c) * RERANK
                )
                a = acc.setdefault((key, R), [0.0, 0.0, 0.0, 0.0])
                a[0] += rec
                a[1] += cost
                a[2] += n
                a[3] += p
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
    if kind == "int8n":
        return NestedRouter(Cn, 2)
    if kind.startswith("two"):
        return TwoLevelRouter(Cn, int(kind[3:]))
    if kind.startswith("pq"):
        return PQRouter(Cn, 32, int(kind[2:]))
    raise ValueError(kind)


def run(K, spill, code_name, router="exact", fine=False, adaptive=False):
    name = (
        f"ivf{K}_{spill}_{code_name}_{router}"
        + ("_fine" if fine else "")
        + ("_paid" if adaptive else "")
    )
    if NQ != 500:
        name += f"_q{NQ}"

    def compute():
        X = load_db()
        Qs = load_queries()[:NQ]
        gt = ground_truth()[0][:NQ, :10]
        if K == 65536:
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
