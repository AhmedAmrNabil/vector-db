"""
vec_db.py  --  Two-level Spilled IVF-PQ16

Same lists, spilling, entry codes and re-rank as Spilled IVF-PQ16; only the
routing changes. Instead of scoring all K centres from their 16-byte PQ codes,
a query first scores T top centres (float32; k-means over the K centres) and
then scores, from their 16-byte PQ codes, only the centres of the B closest
top centres ("branches"). The best of those are re-checked in float32 and
opened with the same adaptive rule as Spilled IVF-PQ16.

Knob (2nd parameter of retrieve_one): eps_pct, a non-negative integer.
    eps = eps_pct / 100      (lists within (1 + eps) * d1 are opened, up to P_MAX)
    B   = branch_count(eps_pct) = min(T, max(BRANCH_MIN, ceil(eps_pct * BRANCH_PER_KNOB)))
    R   = max(RERANK_MIN, ceil(RERANK_FRAC * entries scanned))

Index files (directory <db>.spill16-2l.idx/ unless index_file_path is given):
    meta.i64        int64   (5,)        [T, K, M, KSUB, number of entries E]
    top.f32         float32 (T, 64)     top centres
    top_norm.f32    float32 (T,)        ||t||^2
    branch_off.i64  int64   (T+1,)      branch b owns centres [branch_off[b], branch_off[b+1])
    cent_cb.f32     float32 (M,16,ds)   PQ codebook of the centres
    cent_codes.u8   uint8   (K, M/2)    4-bit PQ codes of the centres, grouped by branch
    cent_norm.f32   float32 (K,)        ||c||^2, grouped by branch
    centroids.f32   float32 (K, 64)     exact centres, grouped by branch (re-checks only)
    list_range.i64  int64   (K, 2)      entries [start, end) of each centre's list
    data_cb.f32     float32 (M,16,ds)   PQ codebook of the residuals
    codes.u8        uint8   (E, M/2)    4-bit anisotropic PQ code of each entry
    ids.i32         int32   (E,)        row id of each entry (a spilled row appears twice)
codes.u8 / ids.i32 / data_cb.f32 / cent_cb.f32 are byte-identical to Spilled IVF-PQ16.

One query (retrieve_one):
    1. read meta, top, top_norm; exact distance to the T top centres
    2. the B closest branches: read their branch_off pairs, then their blocks
       of cent_codes and cent_norm; read cent_cb; approximate distance of every
       centre in those branches
    3. same adaptive rule as Spilled IVF-PQ16 over those centres: to choose the
       i-th list, the first 4*i centres (approximate order) are re-checked in
       float32; open the closest re-checked one not yet opened; stop at the first
       with distance > (1 + eps) * d1, or after P_MAX lists
    4. read the opened lists' ranges; n = entries; R from the formula
    5-7. scan codes, keep the best 2R entries, de-duplicate row ids, exact
       re-rank of the first R distinct rows (identical to Spilled IVF-PQ16)

Cost accounting: every read goes through _read (adds the bytes it returned).
dist_bytes: top centre 256 B each, centre code 16 B each, centre-codebook
lookup table 4096 B, re-checked centre 256 B each, data lookup table 4096 B,
entry code 16 B each, re-ranked row 256 B each.

NO CACHE: __init__ stores only strings; retrieve_one rereads every file it
needs on every call; counters live in a local object created per call.
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, List, Tuple

import numpy as np

DIMENSION = 64
FLOAT32_ELEMENT_SIZE = np.dtype(np.float32).itemsize     # 4 bytes
ROW_BYTES = DIMENSION * FLOAT32_ELEMENT_SIZE             # 256 bytes per stored vector

# ---- design constants -------------------------------------------------------
PQ_M = 32                 # sub-vectors per code (2 dims each)
PQ_KSUB = 16              # 4-bit codes
ANISO_ETA = 4.0           # weight of the error along the row's own direction
ANISO_PASSES = 2
RAIR_LAMBDA = 0.5
RAIR_CANDIDATES = 10
KMEANS_SAMPLE = 2_000_000
KMEANS_ITERS = 20
RECHECK_PER_LIST = 4      # re-check 4 centres (approximate order) per list opened
P_MAX = 320               # never open more lists than this
RERANK_MIN = 100
RERANK_FRAC = 0.003
TOP_T = int(os.environ.get("VECDB_TOP_T", "256"))   # top centres (env only for the build experiments)
TOP_ITERS = 50
BRANCH_MIN = 16
BRANCH_PER_KNOB = 0.5
ADC_CHUNK = 65_536        # entries scored per chunk (bounded memory)
BUILD_THREADS = min(16, os.cpu_count() or 1)


class _Counters:
    """Per-call counters. Created inside retrieve_one, never stored on self."""
    __slots__ = ("bytes_read", "dist_bytes")

    def __init__(self):
        self.bytes_read = 0
        self.dist_bytes = 0


def default_num_lists(n_rows: int) -> int:
    """16,384 lists on 20M rows (~1,200 rows per list), power of two.
    VECDB_K overrides it at BUILD time (debugging / tests)."""
    env = os.environ.get("VECDB_K")
    if env:
        return int(env)
    k = 2 ** int(round(np.log2(max(1.0, n_rows / 1220.0))))
    return int(max(1, min(16384, k, n_rows)))


def rerank_count(n_entries: int) -> int:
    return int(max(RERANK_MIN, math.ceil(RERANK_FRAC * n_entries)))


def branch_count(eps_pct: int) -> int:
    """Branches opened; grows with the knob (a fixed B caps recall)."""
    return int(max(BRANCH_MIN, math.ceil(eps_pct * BRANCH_PER_KNOB)))


def _pack4(codes: np.ndarray) -> np.ndarray:
    """(n, M) values in 0..15 -> (n, M/2) bytes, low nibble = even sub-vector."""
    c = codes.astype(np.uint8)
    return (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8)


def _byte_table(lut: np.ndarray) -> np.ndarray:
    """(M, 16) lookup table -> (M/2, 256): value of one code byte (two sub-vectors).
    Only additions of table entries already computed; no extra comparison."""
    b = np.arange(256)
    return (lut[0::2][:, b & 15] + lut[1::2][:, b >> 4]).astype(np.float32)


def _adc(table: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """sum over the code bytes of table[byte_index, code_byte]."""
    return table[np.arange(table.shape[0]), codes].sum(axis=1, dtype=np.float32)


# ---- build-time helpers (never used by retrieve_one) ------------------------
def _kmeans_small(X, k, iters, seed=0):
    """Plain Lloyd k-means (used for the 16-entry PQ codebooks)."""
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=len(X) < k)].copy()
    for _ in range(iters):
        a = np.argmin((C * C).sum(1)[None] - 2 * X @ C.T, 1)
        cnt = np.bincount(a, minlength=k)
        S = np.zeros_like(C)
        np.add.at(S, a, X)
        nz = cnt > 0
        C[nz] = S[nz] / cnt[nz, None]
    return C


def _parallel(fn, ranges):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1), ThreadPoolExecutor(BUILD_THREADS) as ex:
        return list(ex.map(lambda r: fn(*r), ranges))


def _ranges(n, step):
    return [(s, min(n, s + step)) for s in range(0, n, step)]


def _nearest_chunked(X, C, cn):
    out = np.empty(len(X), np.int64)

    def work(a, b):
        out[a:b] = np.argmin(cn[None] - 2 * X[a:b] @ C.T, 1)
    _parallel(work, _ranges(len(X), 1024))      # (1024 x K) scores per thread
    return out


def _train_centroids(db, n, k):
    """k-means with k centres on a random sample (2M rows), 20 Lloyd iterations."""
    rng = np.random.default_rng(0)
    sample = min(n, KMEANS_SAMPLE)
    idx = np.sort(rng.choice(n, sample, replace=False))
    X = np.array(db[idx])
    C = X[rng.choice(sample, k, replace=sample < k)].copy()
    for _ in range(KMEANS_ITERS):
        a = _nearest_chunked(X, C, (C * C).sum(1))
        cnt = np.bincount(a, minlength=k)
        S = np.zeros_like(C)
        np.add.at(S, a, X)
        empty = cnt == 0
        C[~empty] = S[~empty] / cnt[~empty, None]
        if empty.any():
            C[empty] = X[rng.choice(sample, int(empty.sum()), replace=sample < int(empty.sum()))]
    return C.astype(np.float32)


def _assign_rair(db, n, C):
    """Own list (nearest centre) and RAIR second list for every row.
    RAIR: among the nearest candidates pick argmin ||r'||^2 + lambda * r.r'
    (r = c1 - x, r' = c' - x); if the own list wins, no second copy (-1)."""
    k = len(C)
    cn = (C * C).sum(1)
    nc = min(RAIR_CANDIDATES, k)
    own = np.empty(n, np.int32)
    second = np.empty(n, np.int32)

    def work(a, b):
        x = np.asarray(db[a:b])
        dist = cn[None] - 2 * (x @ C.T)
        p = np.argpartition(dist, nc - 1, 1)[:, :nc] if nc < k else np.tile(np.arange(k), (len(x), 1))
        p = np.take_along_axis(p, np.argsort(np.take_along_axis(dist, p, 1), 1), 1)
        R = C[p] - x[:, None, :]
        loss = (R * R).sum(2) + RAIR_LAMBDA * np.einsum("nd,nkd->nk", R[:, 0], R)
        w = np.argmin(loss, 1)
        rows = np.arange(len(x))
        own[a:b] = p[:, 0]
        second[a:b] = np.where(w == 0, -1, p[rows, w])
    _parallel(work, _ranges(n, 512))            # (512 x K) scores + indices per thread
    return own, second


def _encode_aniso(db, C, e_id, e_cl, cb):
    """Nearest-codeword PQ codes, then ANISO_PASSES passes that re-pick each code to
    minimise ||e||^2 + (eta - 1) <e, x/|x|>^2 (error along the row counts eta times)."""
    M, ds = PQ_M, DIMENSION // PQ_M
    E = len(e_id)
    out = np.empty((E, M // 2), np.uint8)

    def work(a, b):
        ids = e_id[a:b]
        o = np.argsort(ids, kind="stable")              # read rows in id order
        x = np.empty((b - a, DIMENSION), np.float32)
        x[o] = np.asarray(db[ids[o]])
        r = x - C[e_cl[a:b]]
        codes = np.empty((b - a, M), np.int64)
        for m in range(M):
            sub = r[:, m * ds:(m + 1) * ds]
            codes[:, m] = np.argmin((cb[m] ** 2).sum(1)[None] - 2 * sub @ cb[m].T, 1)
        e = r - np.concatenate([cb[m][codes[:, m]] for m in range(M)], 1)
        for _ in range(ANISO_PASSES):
            for m in range(M):
                sl = slice(m * ds, (m + 1) * ds)
                par0 = (e * x).sum(1) - (e[:, sl] * x[:, sl]).sum(1)
                n0 = (e * e).sum(1) - (e[:, sl] ** 2).sum(1)
                ek = r[:, None, sl] - cb[m][None]
                par = par0[:, None] + (ek * x[:, None, sl]).sum(2)
                kk = np.argmin(n0[:, None] + (ek ** 2).sum(2) + (ANISO_ETA - 1) * par ** 2, 1)
                codes[:, m] = kk
                e[:, sl] = ek[np.arange(len(kk)), kk]
        out[a:b] = _pack4(codes)
    _parallel(work, _ranges(E, 50_000))
    return out


def write_two_level(out_dir, C, cent_cb, cent_codes_packed, offsets, data_cb, n_entries, t=None):
    """Top level + regrouped centre files. Used by _build_index and by the tool that
    derives this index from a Spilled IVF-PQ16 index (so both give identical files).
    codes.u8 / ids.i32 are not touched: list_range points into them unchanged."""
    k = len(C)
    t = min(TOP_T if t is None else t, k)
    top = _kmeans_small(C.astype(np.float32), t, TOP_ITERS, seed=0).astype(np.float32)
    tn = (top.astype(np.float64) ** 2).sum(1)
    branch = _nearest_chunked(C, top, tn.astype(np.float32))
    perm = np.argsort(branch, kind="stable")
    branch_off = np.zeros(t + 1, np.int64)
    branch_off[1:] = np.cumsum(np.bincount(branch, minlength=t))
    ranges = np.stack([offsets[:-1], offsets[1:]], 1)[perm]
    os.makedirs(out_dir, exist_ok=True)
    w = lambda name, arr: arr.tofile(os.path.join(out_dir, name))
    w("meta.i64", np.array([t, k, PQ_M, PQ_KSUB, n_entries], dtype=np.int64))
    w("top.f32", top)
    w("top_norm.f32", tn.astype(np.float32))
    w("branch_off.i64", branch_off)
    w("cent_cb.f32", cent_cb.astype(np.float32))
    w("cent_codes.u8", cent_codes_packed[perm])
    w("cent_norm.f32", (C.astype(np.float64) ** 2).sum(1).astype(np.float32)[perm])
    w("centroids.f32", C.astype(np.float32)[perm])
    w("list_range.i64", ranges.astype(np.int64))
    w("data_cb.f32", data_cb.astype(np.float32))


class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        # Only strings are stored. Nothing is read here.
        self.db_path = database_file_path
        self.index_path = index_file_path or (database_file_path + ".spill16-2l.idx")
        if new_db:
            self._build_index()

    # ------------------------------------------------------------------
    # Provided utilities
    # ------------------------------------------------------------------
    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def insert_records(self, rows: Annotated[np.ndarray, (int, DIMENSION)]):
        num_old_records = self._get_num_records()
        full_shape = (num_old_records + len(rows), DIMENSION)
        mmap_vectors = np.memmap(self.db_path, dtype=np.float32, mode="r+", shape=full_shape)
        mmap_vectors[num_old_records:] = rows
        mmap_vectors.flush()
        self._build_index()

    def get_one_row(self, row_num: int) -> np.ndarray:
        offset = row_num * ROW_BYTES
        mmap_vector = np.memmap(self.db_path, dtype=np.float32, mode="r",
                                shape=(1, DIMENSION), offset=offset)
        return np.array(mmap_vector[0])

    def get_all_rows(self) -> np.ndarray:
        num_records = self._get_num_records()
        vectors = np.memmap(self.db_path, dtype=np.float32, mode="r",
                            shape=(num_records, DIMENSION))
        return np.array(vectors)

    def _file(self, name: str) -> str:
        return os.path.join(self.index_path, name)

    # ------------------------------------------------------------------
    # Index building (may use RAM freely; keeps nothing after it returns)
    # ------------------------------------------------------------------
    def _build_index(self):
        n = self._get_num_records()
        k = default_num_lists(n)
        M, ds = PQ_M, DIMENSION // PQ_M
        db = np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(n, DIMENSION))
        os.makedirs(self.index_path, exist_ok=True)

        # 1. centres, 2. own list + RAIR second list
        C = _train_centroids(db, n, k)
        own, second = _assign_rair(db, n, C)

        # 3. entries grouped by list (own copies first, then spilled copies, ids ascending)
        ids = np.arange(n, dtype=np.int64)
        m = second >= 0
        e_id = np.concatenate([ids, ids[m]])
        e_cl = np.concatenate([own, second[m]])
        o = np.argsort(e_cl, kind="stable")
        e_id, e_cl = e_id[o], e_cl[o]
        offsets = np.zeros(k + 1, np.int64)
        offsets[1:] = np.cumsum(np.bincount(e_cl, minlength=k))
        del own, second, o, m

        # 4. residual codebook on 200K random entries, then anisotropic codes for all entries
        rng = np.random.default_rng(2)
        s = rng.choice(len(e_id), min(len(e_id), 200_000), replace=False)
        Rs = np.asarray(db[e_id[s]]) - C[e_cl[s]]
        data_cb = np.stack([_kmeans_small(Rs[:, j * ds:(j + 1) * ds], PQ_KSUB, 15, seed=j)
                            for j in range(M)]).astype(np.float32)
        del Rs
        codes = _encode_aniso(db, C, e_id, e_cl, data_cb)

        # 5. 4-bit PQ codes of the centres themselves (for cheap routing)
        cent_cb = np.stack([_kmeans_small(C[:, j * ds:(j + 1) * ds], PQ_KSUB, 25, seed=40 + j)
                            for j in range(M)]).astype(np.float32)
        cent_codes = np.stack([np.argmin((cent_cb[j] ** 2).sum(1)[None]
                                         - 2 * C[:, j * ds:(j + 1) * ds] @ cent_cb[j].T, 1)
                               for j in range(M)], 1)

        codes.tofile(self._file("codes.u8"))
        e_id.astype(np.int32).tofile(self._file("ids.i32"))
        write_two_level(self.index_path, C, cent_cb, _pack4(cent_codes), offsets, data_cb, len(e_id))

    # ------------------------------------------------------------------
    # The ONLY disk read used by retrieval. Counts what it returns.
    # ------------------------------------------------------------------
    @staticmethod
    def _read(ctr: _Counters, path: str, dtype, row_len: int, rows) -> np.ndarray:
        """
        Reads rows of `row_len` items of `dtype` from `path`.
        rows = (start, stop)  -> contiguous range
        rows = int array      -> gather of those rows (models one seek per row)
        Adds the number of bytes returned to ctr.bytes_read.
        """
        itemsize = np.dtype(dtype).itemsize
        n_rows = os.path.getsize(path) // (itemsize * row_len)
        mm = np.memmap(path, dtype=dtype, mode="r", shape=(n_rows, row_len))
        if isinstance(rows, tuple):
            out = np.array(mm[rows[0]:rows[1]])
        else:
            out = np.array(mm[np.asarray(rows, dtype=np.int64)])
        del mm
        ctr.bytes_read += out.nbytes
        return out

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def _route(self, ctr, q, eps, eps_pct):
        """Returns (opened list positions, q.c of each) following steps 1-3 of the docstring."""
        t, k, m, ksub, _ = (int(v) for v in self._read(ctr, self._file("meta.i64"), np.int64, 1, (0, None)).ravel())
        ds = DIMENSION // m
        # 1. top level, exact
        top = self._read(ctr, self._file("top.f32"), np.float32, DIMENSION, (0, None))
        tn = self._read(ctr, self._file("top_norm.f32"), np.float32, 1, (0, None)).ravel()
        dt = 1.0 + tn - 2.0 * (top.astype(np.float64) @ q)
        ctr.dist_bytes += t * ROW_BYTES
        del top
        # 2. centres of the B closest branches, approximate distances from their codes
        b_n = min(t, branch_count(eps_pct))
        br = np.argsort(dt, kind="stable")[:b_n]
        boff = self._read(ctr, self._file("branch_off.i64"), np.int64, 1,
                          np.stack([br, br + 1], 1).ravel()).reshape(-1, 2)
        cb = self._read(ctr, self._file("cent_cb.f32"), np.float32, ksub * ds, (0, None)).reshape(m, ksub, ds)
        lut = np.einsum("mkd,md->mk", cb.astype(np.float64), q.reshape(m, ds))
        ctr.dist_bytes += m * ksub * ds * FLOAT32_ELEMENT_SIZE
        table = _byte_table(lut)
        cand, approx, cn2 = [], [], []
        for a, b in boff:
            a, b = int(a), int(b)
            if b <= a:
                continue
            cc = self._read(ctr, self._file("cent_codes.u8"), np.uint8, m // 2, (a, b))
            cnb = self._read(ctr, self._file("cent_norm.f32"), np.float32, 1, (a, b)).ravel()
            ctr.dist_bytes += (b - a) * (m // 2)
            approx.append(cnb - 2 * _adc(table, cc))
            cn2.append(cnb)
            cand.append(np.arange(a, b, dtype=np.int64))
        cand, approx, cn2 = np.concatenate(cand), np.concatenate(approx), np.concatenate(cn2)
        o = np.argsort(approx, kind="stable")
        order, cn2 = cand[o], cn2[o]
        kc = len(order)

        # 3. adaptive opening with float32 re-checks (same rule as Spilled IVF-PQ16)
        p_max = min(P_MAX, kc)
        exact = np.empty(0, np.float64)
        qc_chk = np.empty(0, np.float64)
        taken = np.zeros(0, bool)
        opened, qcs = [], []
        d1 = None
        while len(opened) < p_max:
            need = min(kc, RECHECK_PER_LIST * (len(opened) + 1))
            if need > len(exact):
                new = np.arange(len(exact), need)
                rows = self._read(ctr, self._file("centroids.f32"), np.float32, DIMENSION, order[new])
                qc_new = rows.astype(np.float64) @ q
                ctr.dist_bytes += len(new) * ROW_BYTES
                exact = np.concatenate([exact, 1.0 + cn2[new] - 2.0 * qc_new])
                qc_chk = np.concatenate([qc_chk, qc_new])
                taken = np.concatenate([taken, np.zeros(len(new), bool)])
            free = np.flatnonzero(~taken)
            if len(free) == 0:
                break
            i = free[np.argmin(exact[free])]
            if d1 is None:
                d1 = exact[i]
            elif exact[i] > (1.0 + eps) * d1:
                break
            taken[i] = True
            opened.append(int(order[i]))
            qcs.append(float(qc_chk[i]))
        return np.array(opened, np.int64), np.array(qcs, np.float64)

    def retrieve_one(self, query: Annotated[np.ndarray, (DIMENSION,)],
                     eps_pct: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        """
        eps_pct (2nd parameter, the knob): open every list whose centre is within
        (1 + eps_pct/100) * d1 of the query (squared distance), up to P_MAX lists,
        among the centres of the branch_count(eps_pct) closest branches.
        Returns (top_k ids best first, bytes_read, dist_bytes).
        """
        query = np.asarray(query, dtype=np.float32)
        if query.size != DIMENSION:
            raise ValueError(f"retrieve_one takes ONE query of {DIMENSION} values; "
                             f"got shape {query.shape}")
        q = query.reshape(-1).astype(np.float64)
        q /= np.linalg.norm(q)
        ctr = _Counters()
        eps = max(0, int(eps_pct)) / 100.0

        # 1-2. routing
        lists, qcs = self._route(ctr, q, eps, int(eps_pct))
        m = PQ_M

        # 4. entry ranges of the opened lists, candidate count, re-rank size
        off = self._read(ctr, self._file("list_range.i64"), np.int64, 2, lists)
        n = int(np.sum(off[:, 1] - off[:, 0]))
        if n == 0:
            return [], int(ctr.bytes_read), int(ctr.dist_bytes)
        r_keep = rerank_count(n)
        pool = min(n, 2 * r_keep)

        # 4. scan the codes of the opened lists
        ds = DIMENSION // m
        dcb = self._read(ctr, self._file("data_cb.f32"), np.float32, PQ_KSUB * ds, (0, None)).reshape(m, PQ_KSUB, ds)
        lut = np.einsum("mkd,md->mk", dcb.astype(np.float64), q.reshape(m, ds))
        ctr.dist_bytes += m * PQ_KSUB * ds * FLOAT32_ELEMENT_SIZE
        table = _byte_table(lut)
        codes_path = self._file("codes.u8")
        best_pos = np.empty(0, np.int64)
        best_s = np.empty(0, np.float32)
        for qc, (a, b) in zip(qcs, off):
            for s in range(int(a), int(b), ADC_CHUNK):
                e = min(int(b), s + ADC_CHUNK)
                codes = self._read(ctr, codes_path, np.uint8, m // 2, (s, e))
                ctr.dist_bytes += (e - s) * (m // 2)
                sc = _adc(table, codes) + np.float32(qc)
                best_s = np.concatenate([best_s, sc])
                best_pos = np.concatenate([best_pos, np.arange(s, e, dtype=np.int64)])
                if len(best_s) > 4 * pool:
                    keep = np.argpartition(-best_s, pool - 1)[:pool]
                    best_s, best_pos = best_s[keep], best_pos[keep]
        if len(best_s) > pool:
            keep = np.argpartition(-best_s, pool - 1)[:pool]
            best_s, best_pos = best_s[keep], best_pos[keep]
        o = np.lexsort((best_pos, -best_s))           # best ADC first
        best_pos = best_pos[o]

        # 5. row ids of the pool, drop repeated rows (keep the better copy), first R distinct
        ids = self._read(ctr, self._file("ids.i32"), np.int32, 1, best_pos).ravel().astype(np.int64)
        _, first = np.unique(ids, return_index=True)
        cand = ids[np.sort(first)][:r_keep]

        # 6. exact re-rank on the raw rows
        cand = np.sort(cand)
        rows = self._read(ctr, self.db_path, np.float32, DIMENSION, cand)
        sc = rows.astype(np.float64) @ q
        ctr.dist_bytes += len(cand) * ROW_BYTES
        order = np.lexsort((cand, -sc))[:top_k]
        return [int(i) for i in cand[order]], int(ctr.bytes_read), int(ctr.dist_bytes)

    def retrieve(self, queries: Annotated[np.ndarray, (int, DIMENSION)],
                 skip: int, top_k: int = 10) -> Tuple[List[List[int]], int, int]:
        """
        PROVIDED -- DO NOT CHANGE.
        Calls retrieve_one for every query and sums the counters, so costs are
        counted per query.
        """
        queries = np.atleast_2d(np.asarray(queries, dtype=np.float32))
        results = []
        total_bytes_read = 0
        total_dist_bytes = 0
        for query in queries:
            result, bytes_read, dist_bytes = self.retrieve_one(query, skip, top_k)
            results.append(result)
            total_bytes_read += bytes_read
            total_dist_bytes += dist_bytes
        return results, total_bytes_read, total_dist_bytes

    def _cal_score(self, vec1, vec2):
        dot_product = np.dot(vec1, vec2)
        norm_vec1 = np.linalg.norm(vec1)
        norm_vec2 = np.linalg.norm(vec2)
        return dot_product / (norm_vec1 * norm_vec2)

    # ------------------------------------------------------------------
    # Measurement helper (used by eval.py / tools, never by retrieval)
    # ------------------------------------------------------------------
    STAGES = {
        "routing": ("top.f32", "top_norm.f32", "branch_off.i64", "cent_norm.f32", "cent_cb.f32",
                    "cent_codes.u8", "centroids.f32"),
        "scanning": ("data_cb.f32", "codes.u8"),
        "rerank": ("ids.i32", "__db__"),
        "small": ("meta.i64", "list_range.i64"),
    }
    SCORED = ("top.f32", "cent_cb.f32", "cent_codes.u8", "centroids.f32", "data_cb.f32", "codes.u8", "__db__")

    @staticmethod
    def query_stats(files: dict) -> dict:
        """files: bytes returned per index file during ONE query ('__db__' = database).
        In this design every scoring stage compares exactly the bytes it read
        (code bytes, lookup-table bytes, float32 rows), so dist_bytes per file =
        bytes read from it for the SCORED files."""
        g = lambda f: files.get(f, 0)
        out = {"bytes_read": sum(files.values()),
               "dist_bytes": sum(g(f) for f in VecDB.SCORED)}
        for stage, fs in VecDB.STAGES.items():
            b = sum(g(f) for f in fs)
            d = sum(g(f) for f in fs if f in VecDB.SCORED)
            out["cost_" + stage] = b + 100 * d / 256
        out["lists"] = g("list_range.i64") / 16
        out["branches"] = g("branch_off.i64") / 16
        out["centres_scored"] = g("cent_codes.u8") / (PQ_M // 2)
        out["rechecked"] = g("centroids.f32") / ROW_BYTES
        out["scanned"] = g("codes.u8") / (PQ_M // 2)
        out["ids_read"] = g("ids.i32") / 4
        out["reranked"] = g("__db__") / ROW_BYTES
        return out


# ----------------------------------------------------------------------
# Cost and recall helpers
# ----------------------------------------------------------------------
C = 100                     # exchange rate between computation and bytes
FLOAT32_VECTOR_BYTES = 256  # 64 * 4


def total_cost(bytes_read: int, dist_bytes: int) -> float:
    """cost = bytes_read + C * dist_bytes / 256"""
    return bytes_read + C * dist_bytes / FLOAT32_VECTOR_BYTES


def recall_at_k(results: List[List[int]], truth: List[List[int]]) -> float:
    """Mean fraction of the true top-k found, averaged over queries."""
    hits = [len(set(r) & set(t)) / len(t) for r, t in zip(results, truth)]
    return float(np.mean(hits))
