"""
vec_db.py  --  Two-level Spilled IVF-PQ16 (uint8 top centres, 8 re-checks, pool R)

The index (built by _build_index):
  * K inverted lists (16,384 on 20M rows) around k-means centres. Every row is
    stored in the list of its nearest centre and, by the RAIR rule, possibly in
    one second list (spilling).
  * every entry is a 16-byte anisotropic 4-bit PQ code of its residual
    (row - its list's centre) plus its row id.
  * two-level routing: T = 256 top centres (k-means over the K centres) are
    stored rounded to one byte per number (per-dimension lowest value and step
    in top_scale) and compared at 64 bytes each. Each centre belongs to its
    nearest top centre (its "branch"). The centres of the closest branches are
    scored from 16-byte PQ codes, and the best are re-checked in float32
    (8 per opened list).
  * the lists are stored in branch order, so list c (centre row c) is one slice
    list_offsets[c] .. list_offsets[c+1] of list_codes and list_ids.
  * the best R entries by code score are re-ranked exactly on the raw rows.

Knob (2nd parameter of retrieve_one): eps_pct, a non-negative integer.
    eps = eps_pct / 100      (lists within (1 + eps) * d1 are opened, up to P_MAX)
    B   = branch_count(eps_pct) = min(T, max(BRANCH_MIN, ceil(eps_pct * BRANCH_PER_KNOB)))
    R   = max(RERANK_MIN, ceil(RERANK_FRAC * entries scanned))

Index files (directory <database_file_path>.index/ unless index_file_path is given):
    meta             int64   (5,)        [T, K, M, KSUB, number of entries E]
    top_centres      uint8   (T, 64)     round((t - lo) / step), 0..255
    top_scale        float32 (2, 64)     lo and step of each dimension
    top_norms        float32 (T,)        ||t||^2 of the exact top centres
    branch_offsets   int64   (T+1,)      branch b owns centre rows [b_off[b], b_off[b+1])
    centres          float32 (K, 64)     exact centres, grouped by branch (re-checks only)
    centre_codes     uint8   (K, M/2)    4-bit PQ codes of the centres, same order
    centre_norms     float32 (K,)        ||c||^2, same order
    centre_codebook  float32 (M,16,ds)   PQ codebook of the centres
    list_offsets     int64   (K+1,)      list c = entries [l_off[c], l_off[c+1])
    list_codes       uint8   (E, M/2)    4-bit anisotropic PQ code of each entry (residual)
    list_ids         int32   (E,)        row id of each entry (a spilled row appears twice)
    list_codebook    float32 (M,16,ds)   PQ codebook of the residuals

One query (retrieve_one):
    1. read meta, top_centres, top_scale, top_norms; distance to the T top centres
       from the rounded values: ||t||^2 - 2 (u . (q * step) + q . lo)
    2. the B closest branches: read their branch_offsets pairs, then their blocks
       of centre_codes and centre_norms; read centre_codebook; approximate distance
       of every centre in those branches
    3. open lists: to choose the i-th list, the first 8*i centres (approximate
       order) are re-checked in float32; open the closest re-checked one not yet
       opened; stop at the first with distance > (1 + eps) * d1, or after P_MAX lists
    4. read the opened lists' list_offsets pairs (n entries, R from the formula),
       scan their codes and keep the best R entries
    5. read those entries' ids; a spilled row can appear twice, keep its better copy
    6. exact re-rank of those distinct rows (at most R) on the raw database rows

Cost accounting: every read goes through _read (adds the bytes it returned).
dist_bytes: top centre 64 B each, centre code 16 B each, centre-codebook lookup
table 4096 B, re-checked centre 256 B each, residual lookup table 4096 B, entry
code 16 B each, re-ranked row 256 B each.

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
RECHECK_PER_LIST = 8      # re-check 8 centres (approximate order) per list opened
P_MAX = 320               # never open more lists than this
RERANK_MIN = 200
RERANK_FRAC = 0.003
TOP_T = int(os.environ.get("VECDB_TOP_T", "256"))   # top centres (env only for the build experiments)
TOP_ITERS = 50
BRANCH_MIN = 16
BRANCH_PER_KNOB = 3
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


def quantize_top(top):
    """Per dimension: u = round((t - lo) / step), step = (max - lo) / 255 (1 if flat)."""
    top = top.astype(np.float32)
    lo = top.min(0)
    step = (top.max(0) - lo) / 255
    step = np.where(step > 0, step, 1).astype(np.float32)
    u = np.rint((top - lo) / step).clip(0, 255).astype(np.uint8)
    return u, np.stack([lo, step]).astype(np.float32)


def write_two_level(out_dir, C, cent_cb, cent_codes_packed, offsets, data_cb, codes, e_id, t=None):
    """All index files. Used by _build_index and by the tool that derives this index
    from a Spilled IVF-PQ16 index (so both give identical files). codes / e_id are the
    entries grouped by list in centre order (offsets); they are rewritten in branch order."""
    k = len(C)
    n_entries = int(offsets[-1])
    t = min(TOP_T if t is None else t, k)
    top = _kmeans_small(C.astype(np.float32), t, TOP_ITERS, seed=0).astype(np.float32)
    tn = (top.astype(np.float64) ** 2).sum(1)
    branch = _nearest_chunked(C, top, tn.astype(np.float32))
    perm = np.argsort(branch, kind="stable")
    branch_off = np.zeros(t + 1, np.int64)
    branch_off[1:] = np.cumsum(np.bincount(branch, minlength=t))
    sizes = (offsets[1:] - offsets[:-1])[perm]
    list_off = np.zeros(k + 1, np.int64)
    list_off[1:] = np.cumsum(sizes)
    top_u8, scale = quantize_top(top)
    os.makedirs(out_dir, exist_ok=True)
    path = lambda name: os.path.join(out_dir, name)
    w = lambda name, arr: arr.tofile(path(name))
    w("meta", np.array([t, k, PQ_M, PQ_KSUB, n_entries], dtype=np.int64))
    w("top_centres", top_u8)
    w("top_scale", scale)
    w("top_norms", tn.astype(np.float32))
    w("branch_offsets", branch_off)
    w("centres", C.astype(np.float32)[perm])
    w("centre_codes", cent_codes_packed[perm])
    w("centre_norms", (C.astype(np.float64) ** 2).sum(1).astype(np.float32)[perm])
    w("centre_codebook", cent_cb.astype(np.float32))
    w("list_offsets", list_off)
    w("list_codebook", data_cb.astype(np.float32))
    # entries in branch order, written list by list (bounded memory)
    with open(path("list_codes"), "wb") as fc, open(path("list_ids"), "wb") as fi:
        for c in perm:
            a, b = int(offsets[c]), int(offsets[c + 1])
            np.asarray(codes[a:b], dtype=np.uint8).tofile(fc)
            np.asarray(e_id[a:b]).astype(np.int32).tofile(fi)


class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        # Only simple values (strings, integers) may be stored here.
        # Do NOT read files or build arrays in __init__: that would be a cache.
        # index_file_path defaults to None because the evaluator does not pass
        # it: it only ever gives you database_file_path (the path to the raw
        # database it wants you to index). Decide your own index file name(s)
        # if index_file_path is None.
        self.db_path = database_file_path
        self.index_path = index_file_path or (database_file_path + ".index")
        if new_db:
            # a new database: build the index over the existing database file
            self._build_index()

    # ------------------------------------------------------------------
    # Provided utilities
    # ------------------------------------------------------------------
    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def insert_records(self, rows: Annotated[np.ndarray, (int, DIMENSION)]):
        """Appends new rows to the database file and rebuilds the index.
        OPTIONAL: the evaluator does not call this. Support it only if you
        want to; it is not required for the project."""
        num_old_records = self._get_num_records()
        num_new_records = len(rows)
        full_shape = (num_old_records + num_new_records, DIMENSION)
        mmap_vectors = np.memmap(self.db_path, dtype=np.float32, mode="r+", shape=full_shape)
        mmap_vectors[num_old_records:] = rows
        mmap_vectors.flush()
        # Insertions are optional. Rebuild the index (or update it incrementally).
        self._build_index()

    def get_one_row(self, row_num: int) -> np.ndarray:
        """Reads ONE row from disk without loading the whole file."""
        offset = row_num * ROW_BYTES
        mmap_vector = np.memmap(self.db_path, dtype=np.float32, mode="r",
                                shape=(1, DIMENSION), offset=offset)
        return np.array(mmap_vector[0])

    def get_all_rows(self) -> np.ndarray:
        """Loads the ENTIRE database into memory at once.

        DANGER: on the 20M-row database this is ~5.12 GB, which by itself
        blows the 200 MB retrieval memory limit many times over. Do not
        call this from _build_index() in a way that keeps the result
        alive into retrieve_one() (that would also be a cache), and never
        call it from retrieve_one() at all. It exists only as a debugging
        / offline-inspection convenience.
        """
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

        write_two_level(self.index_path, C, cent_cb, _pack4(cent_codes), offsets, data_cb, codes, e_id)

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
    def _route(self, ctr, q, knob, meta):
        """Steps 1-3 of one query. Returns the opened lists (centre rows) and q.c for each."""
        n_top, m, ksub = meta
        ds = DIMENSION // m
        eps = knob / 100.0

        # 1. distance to every top centre, from the one-byte values
        top = self._read(ctr, self._file("top_centres"), np.uint8, DIMENSION, (0, None))
        lo, step = self._read(ctr, self._file("top_scale"), np.float32, DIMENSION, (0, None)).astype(np.float64)
        top_norms = self._read(ctr, self._file("top_norms"), np.float32, 1, (0, None)).ravel()
        top_dist = 1.0 + top_norms - 2.0 * (top.astype(np.float64) @ (q * step) + q @ lo)
        ctr.dist_bytes += n_top * DIMENSION

        # 2. approximate distance to every centre of the closest branches, from its PQ code
        branches = np.argsort(top_dist, kind="stable")[:min(n_top, branch_count(knob))]
        bounds = self._read(ctr, self._file("branch_offsets"), np.int64, 1,
                            np.stack([branches, branches + 1], 1).ravel()).reshape(-1, 2)
        codebook = self._read(ctr, self._file("centre_codebook"), np.float32, ksub * ds,
                              (0, None)).reshape(m, ksub, ds)
        table = _byte_table(np.einsum("mkd,md->mk", codebook.astype(np.float64), q.reshape(m, ds)))
        ctr.dist_bytes += m * ksub * ds * FLOAT32_ELEMENT_SIZE
        rows, approx, norms = [], [], []
        for start, stop in bounds:
            start, stop = int(start), int(stop)
            if stop <= start:
                continue
            codes = self._read(ctr, self._file("centre_codes"), np.uint8, m // 2, (start, stop))
            norm = self._read(ctr, self._file("centre_norms"), np.float32, 1, (start, stop)).ravel()
            ctr.dist_bytes += (stop - start) * (m // 2)
            rows.append(np.arange(start, stop, dtype=np.int64))
            approx.append(norm - 2 * _adc(table, codes))
            norms.append(norm)
        by_approx = np.argsort(np.concatenate(approx), kind="stable")
        rows, norms = np.concatenate(rows)[by_approx], np.concatenate(norms)[by_approx]

        # 3. open lists. To choose the i-th list, the first RECHECK_PER_LIST * i centres
        #    (approximate order) are re-checked in float32; the closest re-checked one not
        #    yet opened is opened, unless it is farther than (1 + eps) * d1 (d1 = the first
        #    one opened). At most P_MAX lists.
        max_lists = min(P_MAX, len(rows))
        n_checkable = min(len(rows), RECHECK_PER_LIST * max_lists)
        exact = np.empty(n_checkable, np.float64)
        q_dot_c = np.empty(n_checkable, np.float64)
        taken = np.zeros(n_checkable, bool)
        n_checked, d1, opened = 0, None, []
        while len(opened) < max_lists:
            need = min(len(rows), RECHECK_PER_LIST * (len(opened) + 1))
            if need > n_checked:
                centres = self._read(ctr, self._file("centres"), np.float32, DIMENSION,
                                     rows[n_checked:need])
                q_dot_c[n_checked:need] = centres.astype(np.float64) @ q
                exact[n_checked:need] = 1.0 + norms[n_checked:need] - 2.0 * q_dot_c[n_checked:need]
                ctr.dist_bytes += (need - n_checked) * ROW_BYTES
                n_checked = need
            free = np.flatnonzero(~taken[:n_checked])
            if len(free) == 0:
                break
            i = free[np.argmin(exact[free])]
            if d1 is None:
                d1 = exact[i]
            elif exact[i] > (1.0 + eps) * d1:
                break
            taken[i] = True
            opened.append(i)
        opened = np.array(opened, np.int64)
        return rows[opened], q_dot_c[opened]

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
        knob = max(0, int(eps_pct))
        ctr = _Counters()
        n_top, _, m, ksub, _ = (int(v) for v in
                                self._read(ctr, self._file("meta"), np.int64, 1, (0, None)).ravel())
        ds = DIMENSION // m

        # 1-3. routing
        lists, q_dot_c = self._route(ctr, q, knob, (n_top, m, ksub))

        # 4. scan the codes of the opened lists and keep the best R entries.
        #    score(x) = q.c + q.(x - c), the second term read from the residual's code.
        bounds = self._read(ctr, self._file("list_offsets"), np.int64, 1,
                            np.stack([lists, lists + 1], 1).ravel()).reshape(-1, 2)
        n = int(np.sum(bounds[:, 1] - bounds[:, 0]))
        if n == 0:
            return [], int(ctr.bytes_read), int(ctr.dist_bytes)
        r = rerank_count(n)
        pool = min(n, r)
        codebook = self._read(ctr, self._file("list_codebook"), np.float32, ksub * ds,
                              (0, None)).reshape(m, ksub, ds)
        table = _byte_table(np.einsum("mkd,md->mk", codebook.astype(np.float64), q.reshape(m, ds)))
        ctr.dist_bytes += m * ksub * ds * FLOAT32_ELEMENT_SIZE
        best_score = np.empty(0, np.float32)
        best_pos = np.empty(0, np.int64)
        for qc, (start, stop) in zip(q_dot_c, bounds):
            for a in range(int(start), int(stop), ADC_CHUNK):
                b = min(int(stop), a + ADC_CHUNK)
                codes = self._read(ctr, self._file("list_codes"), np.uint8, m // 2, (a, b))
                ctr.dist_bytes += (b - a) * (m // 2)
                best_score = np.concatenate([best_score, _adc(table, codes) + np.float32(qc)])
                best_pos = np.concatenate([best_pos, np.arange(a, b, dtype=np.int64)])
                if len(best_score) > 4 * pool:          # bound memory: prune to the best pool
                    keep = np.argpartition(-best_score, pool - 1)[:pool]
                    best_score, best_pos = best_score[keep], best_pos[keep]
        if len(best_score) > pool:
            keep = np.argpartition(-best_score, pool - 1)[:pool]
            best_score, best_pos = best_score[keep], best_pos[keep]
        best_pos = best_pos[np.lexsort((best_pos, -best_score))]       # best first

        # 5. their row ids; a spilled row can appear twice, keep its better copy
        ids = self._read(ctr, self._file("list_ids"), np.int32, 1, best_pos).ravel().astype(np.int64)
        _, first = np.unique(ids, return_index=True)
        cand = np.sort(ids[np.sort(first)][:r])

        # 6. exact re-rank on the raw rows; the lower id wins ties
        rows = self._read(ctr, self.db_path, np.float32, DIMENSION, cand)
        scores = rows.astype(np.float64) @ q
        ctr.dist_bytes += len(cand) * ROW_BYTES
        best = np.lexsort((cand, -scores))[:top_k]
        return [int(i) for i in cand[best]], int(ctr.bytes_read), int(ctr.dist_bytes)

    def retrieve(self, queries: Annotated[np.ndarray, (int, DIMENSION)],
                 skip: int, top_k: int = 10) -> Tuple[List[List[int]], int, int]:
        """
        PROVIDED -- DO NOT CHANGE.
        Calls retrieve_one for every query and sums the counters, so costs are
        counted per query.

        Returns
        -------
        results    : list with one list of top_k row ids per query
        bytes_read : sum of bytes_read over all queries
        dist_bytes : sum of dist_bytes over all queries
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

    # ------------------------------------------------------------------
    # Similarity measure (provided; kept for reference / checking)
    # ------------------------------------------------------------------
    def _cal_score(self, vec1, vec2):
        dot_product = np.dot(vec1, vec2)
        norm_vec1 = np.linalg.norm(vec1)
        norm_vec2 = np.linalg.norm(vec2)
        return dot_product / (norm_vec1 * norm_vec2)


    # ------------------------------------------------------------------
    # Measurement helper (used by eval.py / tools, never by retrieval)
    # ------------------------------------------------------------------
    STAGES = {
        "routing": ("top_centres", "top_scale", "top_norms", "branch_offsets", "centre_norms",
                    "centre_codebook", "centre_codes", "centres"),
        "scanning": ("list_codebook", "list_codes"),
        "rerank": ("list_ids", "__db__"),
        "small": ("meta", "list_offsets"),
    }
    SCORED = ("top_centres", "centre_codebook", "centre_codes", "centres", "list_codebook",
              "list_codes", "__db__")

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
        out["lists"] = g("list_offsets") / 16
        out["branches"] = g("branch_offsets") / 16
        out["centres_scored"] = g("centre_codes") / (PQ_M // 2)
        out["rechecked"] = g("centres") / ROW_BYTES
        out["scanned"] = g("list_codes") / (PQ_M // 2)
        out["ids_read"] = g("list_ids") / 4
        out["reranked"] = g("__db__") / ROW_BYTES
        return out


# ----------------------------------------------------------------------
# Cost and recall helpers (use them to check your own numbers)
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


if __name__ == "__main__":
    # Small, self-contained self-test: writes a RANDOM 10,000-row database
    # (unit rows, like the real embeddings) to a temp file, builds this index
    # over it, compares a few knob values with the exact answer, and cleans up.
    # It says nothing about recall/cost on the real data.
    #
    # On the real data, with the index already built next to the database file:
    #     db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)
    import shutil
    import time

    demo_path = "demo_db.dat"
    rng = np.random.default_rng(123)
    demo_rows = rng.normal(size=(10_000, DIMENSION))
    demo_rows = (demo_rows / np.linalg.norm(demo_rows, axis=1, keepdims=True)).astype(np.float32)
    mm = np.memmap(demo_path, dtype=np.float32, mode="w+", shape=demo_rows.shape)
    mm[:] = demo_rows[:]
    mm.flush()
    del mm

    t0 = time.time()
    db = VecDB(database_file_path=demo_path, new_db=True)
    print(f"index built in {time.time() - t0:.1f}s -> {db.index_path}")
    rng = np.random.default_rng(456)
    Q = rng.normal(size=(20, DIMENSION)).astype(np.float32)
    Qn = Q.astype(np.float64) / np.linalg.norm(Q.astype(np.float64), axis=1, keepdims=True)
    S = demo_rows.astype(np.float64) @ Qn.T
    ids = np.arange(len(demo_rows))
    truth = [list(np.lexsort((ids, -S[:, i]))[:10]) for i in range(len(Q))]

    for knob in (0, 10, 40, 100, 1000):
        t0 = time.time()
        res, b, d = db.retrieve(Q, knob, 10)
        print(f"knob={knob:<4d} recall={recall_at_k(res, truth):.3f}  bytes_read={b:,}  "
              f"dist_bytes={d:,}  cost={total_cost(b, d):,.0f}  ({time.time()-t0:.2f}s)")
    os.remove(demo_path)
    shutil.rmtree(db.index_path)
