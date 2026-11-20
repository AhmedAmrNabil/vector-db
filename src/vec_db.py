"""
vec_db.py -- two-level IVF index with spilled lists and 4-bit PQ codes.

The index (written by _build_index):
  * K inverted lists around k-means centres (K = 16,384 on 20M rows). Every row is
    stored in the list of its nearest centre and, when the RAIR rule says so, in
    one second list as well (spilling).
  * Every list entry is a row id plus a 16-byte anisotropic PQ code of its residual
    (row - list centre): 32 sub-vectors of 2 dimensions, 4 bits each.
  * Routing has two levels. T = 256 top centres (k-means over the K centres) are
    stored with one byte per dimension and compared at 64 bytes each. Every centre
    belongs to the branch of its nearest top centre. The centres of the closest
    branches are scored from their own 16-byte PQ codes, and the best of them are
    re-checked in float32 (RECHECK_PER_LIST per list opened).
  * Centres, and therefore lists, are stored in branch order, so a branch is one
    contiguous block of centre rows and list c is the slice
    list_offsets[c] .. list_offsets[c+1] of list_codes and list_ids.
  * The best R entries by code score are re-ranked exactly on the raw rows.

Index files, in <database_file_path>.index/ unless index_file_path is given:
    meta             int64   (5,)        T, K, M, KSUB, E (number of entries)
    top_centres      uint8   (T, 64)     round((t - lo) / step), 0..255
    top_scale        float32 (2, 64)     lo and step of each dimension
    top_norms        float32 (T,)        ||t||^2 of the exact top centres
    branch_offsets   int64   (T+1,)      branch b = centre rows [b_off[b], b_off[b+1])
    centres          float32 (K, 64)     exact centres, in branch order
    centre_codes     uint8   (K, M/2)    4-bit PQ codes of the centres, same order
    centre_norms     float32 (K,)        ||c||^2, same order
    centre_codebook  float32 (M, 16, 2)  PQ codebook of the centres
    list_offsets     int64   (K+1,)      list c = entries [l_off[c], l_off[c+1])
    list_codes       uint8   (E, M/2)    anisotropic PQ code of each entry's residual
    list_ids         int32   (E,)        row id of each entry (a spilled row appears twice)
    list_codebook    float32 (M, 16, 2)  PQ codebook of the residuals

The knob (2nd parameter of retrieve_one), eps_pct >= 0:
    lists whose centre is within (1 + eps_pct/100) * d1 of the query are opened
    (squared distances, d1 = the closest centre), at most P_MAX lists, among the
    centres of the B closest branches:
        B = min(T, max(BRANCH_MIN, ceil(BRANCH_PER_KNOB * eps_pct)))
        R = max(RERANK_MIN, ceil(RERANK_FRAC * entries scanned))

One query (retrieve_one):
    1. read meta, top_centres, top_scale, top_norms; distance to the T top centres
       from the one-byte values: 1 + ||t||^2 - 2 (u . (q * step) + q . lo)
    2. for the B closest branches read their branch_offsets pairs, then their blocks
       of centre_codes and centre_norms; read centre_codebook; approximate distance
       of every centre in those branches
    3. open lists: to choose the i-th list, the first RECHECK_PER_LIST * i centres
       (approximate order) are re-checked in float32, and the closest re-checked one
       not yet opened is opened; stop at the first one farther than (1 + eps) * d1
    4. read the opened lists' list_offsets pairs, read list_codebook, scan the codes
       of the opened lists and keep the best R entries
    5. read those entries' ids (a spilled row can appear twice: it is re-ranked once)
    6. exact re-rank of the distinct rows on the raw database rows

Cost accounting. bytes_read: every read goes through _read, which adds the bytes it
returned. dist_bytes, per comparison: top centre 64 B, centre code 16 B, re-checked
centre 256 B, entry code 16 B, re-ranked row 256 B, and 4096 B for each of the two
lookup tables (32 x 16 inner products of 2 float32 values with the query).

No cache: __init__ stores only two strings; retrieve_one rereads every file it needs
on every call, and its counters live in a _Counters object created by that call.
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, List, Tuple

import numpy as np

DIMENSION = 64
FLOAT32_ELEMENT_SIZE = np.dtype(np.float32).itemsize     # 4 bytes
ROW_BYTES = DIMENSION * FLOAT32_ELEMENT_SIZE             # 256 bytes per stored vector

# ---- index build ------------------------------------------------------------
MAX_LISTS = 16_384            # K on the 20M database
ROWS_PER_LIST = 1220          # sets K (a power of two) on smaller databases
KMEANS_SAMPLE = 2_000_000     # rows the centres are trained on
KMEANS_ITERS = 20
RAIR_LAMBDA = 0.5
RAIR_CANDIDATES = 10          # nearest centres considered for the second list
PQ_M = 32                     # sub-vectors per code (2 dimensions each)
PQ_KSUB = 16                  # 4-bit codes: two sub-vectors per byte
LIST_CB_SAMPLE = 200_000      # residuals the list codebook is trained on
LIST_CB_ITERS = 15
CENTRE_CB_ITERS = 25
ANISO_ETA = 4.0               # weight of the code error along the row's own direction
ANISO_PASSES = 2
TOP_T = 256                   # top centres
TOP_ITERS = 50
BUILD_THREADS = min(16, os.cpu_count() or 1)

# ---- retrieval --------------------------------------------------------------
BRANCH_MIN = 16
BRANCH_PER_KNOB = 3
RECHECK_PER_LIST = 8
P_MAX = 320                   # never open more lists than this
RERANK_MIN = 200
RERANK_FRAC = 0.003
ADC_CHUNK = 65_536            # entry codes scored per read (bounds memory)


class _Counters:
    """Counters of one retrieve_one call. Created inside the call, never stored on self."""
    __slots__ = ("bytes_read", "dist_bytes")

    def __init__(self):
        self.bytes_read = 0
        self.dist_bytes = 0


def default_num_lists(n_rows: int) -> int:
    """Number of lists K: a power of two near n_rows / ROWS_PER_LIST, at most MAX_LISTS.
    The VECDB_K environment variable overrides it at build time (tests)."""
    env = os.environ.get("VECDB_K")
    if env:
        return int(env)
    k = 2 ** int(round(np.log2(max(1.0, n_rows / ROWS_PER_LIST))))
    return int(max(1, min(MAX_LISTS, k, n_rows)))


def branch_count(eps_pct: int) -> int:
    """Branches opened; grows with the knob (a fixed number would cap recall)."""
    return int(max(BRANCH_MIN, math.ceil(eps_pct * BRANCH_PER_KNOB)))


def rerank_count(n_entries: int) -> int:
    """R, the number of entries kept from the code scan for the exact re-rank."""
    return int(max(RERANK_MIN, math.ceil(RERANK_FRAC * n_entries)))


# ---- PQ helpers (build and retrieval) ---------------------------------------
def _pack4(codes: np.ndarray) -> np.ndarray:
    """(n, M) values in 0..15 -> (n, M/2) bytes, low nibble = even sub-vector."""
    c = codes.astype(np.uint8)
    return (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8)


def _byte_table(lut: np.ndarray) -> np.ndarray:
    """(M, 16) lookup table -> (M/2, 256): the value of one code byte (two sub-vectors).
    Only sums of entries already computed; no extra comparison with the query."""
    b = np.arange(256)
    return (lut[0::2][:, b & 15] + lut[1::2][:, b >> 4]).astype(np.float32)


def _adc(table: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Score of each packed code: sum over its bytes of table[byte index, byte value]."""
    return table[np.arange(table.shape[0]), codes].sum(axis=1, dtype=np.float32)


# ---- build helpers (never used by retrieve_one) -----------------------------
def _kmeans_small(X, k, iters, seed=0):
    """Plain Lloyd k-means (PQ codebooks and the top centres)."""
    rng = np.random.default_rng(seed)
    cent = X[rng.choice(len(X), k, replace=len(X) < k)].copy()
    for _ in range(iters):
        a = np.argmin((cent * cent).sum(1)[None] - 2 * X @ cent.T, 1)
        cnt = np.bincount(a, minlength=k)
        s = np.zeros_like(cent)
        np.add.at(s, a, X)
        nz = cnt > 0
        cent[nz] = s[nz] / cnt[nz, None]
    return cent


def _pq_codebook(X, iters, first_seed):
    """(M, KSUB, ds) codebook: one k-means per sub-vector of X."""
    ds = DIMENSION // PQ_M
    return np.stack([_kmeans_small(X[:, j * ds:(j + 1) * ds], PQ_KSUB, iters, seed=first_seed + j)
                     for j in range(PQ_M)]).astype(np.float32)


def _nearest_codes(X, cb):
    """(n, M) index of the nearest codeword of every sub-vector of X."""
    ds = DIMENSION // PQ_M
    return np.stack([np.argmin((cb[j] ** 2).sum(1)[None] - 2 * X[:, j * ds:(j + 1) * ds] @ cb[j].T, 1)
                     for j in range(PQ_M)], 1)


def _parallel(fn, ranges):
    """fn(a, b) for every range, on BUILD_THREADS threads with single-threaded BLAS."""
    from threadpoolctl import threadpool_limits     # build only; retrieval does not need it
    with threadpool_limits(1), ThreadPoolExecutor(BUILD_THREADS) as ex:
        return list(ex.map(lambda r: fn(*r), ranges))


def _ranges(n, step):
    return [(s, min(n, s + step)) for s in range(0, n, step)]


def _nearest_chunked(X, cent, cent_norms):
    """Index of the nearest centre of every row of X (1024 rows per task)."""
    out = np.empty(len(X), np.int64)

    def work(a, b):
        out[a:b] = np.argmin(cent_norms[None] - 2 * X[a:b] @ cent.T, 1)
    _parallel(work, _ranges(len(X), 1024))
    return out


def _train_centroids(db, n, k):
    """k centres: KMEANS_ITERS Lloyd iterations on a random sample of KMEANS_SAMPLE rows;
    an empty cluster gets a random sample row."""
    rng = np.random.default_rng(0)
    sample = min(n, KMEANS_SAMPLE)
    idx = np.sort(rng.choice(n, sample, replace=False))
    X = np.array(db[idx])
    cent = X[rng.choice(sample, k, replace=sample < k)].copy()
    for _ in range(KMEANS_ITERS):
        a = _nearest_chunked(X, cent, (cent * cent).sum(1))
        cnt = np.bincount(a, minlength=k)
        s = np.zeros_like(cent)
        np.add.at(s, a, X)
        empty = cnt == 0
        cent[~empty] = s[~empty] / cnt[~empty, None]
        if empty.any():
            cent[empty] = X[rng.choice(sample, int(empty.sum()), replace=sample < int(empty.sum()))]
    return cent.astype(np.float32)


def _assign_rair(db, n, centres):
    """Own list (nearest centre) and RAIR second list of every row (-1: none).
    Among the RAIR_CANDIDATES nearest centres pick argmin ||r'||^2 + lambda * r.r'
    (r = c1 - x, r' = c' - x); when the own centre wins, the row is not spilled."""
    k = len(centres)
    cn = (centres * centres).sum(1)
    nc = min(RAIR_CANDIDATES, k)
    own = np.empty(n, np.int32)
    second = np.empty(n, np.int32)

    def work(a, b):
        x = np.asarray(db[a:b])
        dist = cn[None] - 2 * (x @ centres.T)
        p = np.argpartition(dist, nc - 1, 1)[:, :nc] if nc < k else np.tile(np.arange(k), (len(x), 1))
        p = np.take_along_axis(p, np.argsort(np.take_along_axis(dist, p, 1), 1), 1)
        R = centres[p] - x[:, None, :]
        loss = (R * R).sum(2) + RAIR_LAMBDA * np.einsum("nd,nkd->nk", R[:, 0], R)
        w = np.argmin(loss, 1)
        own[a:b] = p[:, 0]
        second[a:b] = np.where(w == 0, -1, p[np.arange(len(x)), w])
    _parallel(work, _ranges(n, 512))
    return own, second


def _encode_aniso(db, centres, e_id, e_list, cb):
    """Packed codes of the entries' residuals. Start from the nearest codewords, then
    ANISO_PASSES passes re-pick each sub-code to minimise
    ||e||^2 + (eta - 1) <e, x>^2 (the error along the row counts eta times)."""
    ds = DIMENSION // PQ_M
    out = np.empty((len(e_id), PQ_M // 2), np.uint8)

    def work(a, b):
        ids = e_id[a:b]
        o = np.argsort(ids, kind="stable")              # read the rows in id order
        x = np.empty((b - a, DIMENSION), np.float32)
        x[o] = np.asarray(db[ids[o]])
        r = x - centres[e_list[a:b]]
        codes = _nearest_codes(r, cb)
        e = r - np.concatenate([cb[m][codes[:, m]] for m in range(PQ_M)], 1)
        for _ in range(ANISO_PASSES):
            for m in range(PQ_M):
                sl = slice(m * ds, (m + 1) * ds)
                par0 = (e * x).sum(1) - (e[:, sl] * x[:, sl]).sum(1)
                n0 = (e * e).sum(1) - (e[:, sl] ** 2).sum(1)
                ek = r[:, None, sl] - cb[m][None]
                par = par0[:, None] + (ek * x[:, None, sl]).sum(2)
                kk = np.argmin(n0[:, None] + (ek ** 2).sum(2) + (ANISO_ETA - 1) * par ** 2, 1)
                codes[:, m] = kk
                e[:, sl] = ek[np.arange(len(kk)), kk]
        out[a:b] = _pack4(codes)
    _parallel(work, _ranges(len(e_id), 50_000))
    return out


def quantize_top(top):
    """Per dimension: u = round((t - lo) / step), step = (max - lo) / 255 (1 if flat)."""
    top = top.astype(np.float32)
    lo = top.min(0)
    step = (top.max(0) - lo) / 255
    step = np.where(step > 0, step, 1).astype(np.float32)
    u = np.rint((top - lo) / step).clip(0, 255).astype(np.uint8)
    return u, np.stack([lo, step]).astype(np.float32)


def _write_index(out_dir, centres, centre_cb, centre_codes, list_offsets, list_cb, list_codes, e_id):
    """Builds the top level and writes every index file. The entries (list_codes, e_id)
    come grouped by list in centre order (list_offsets); centres and lists are
    rewritten in branch order."""
    k = len(centres)
    t = min(TOP_T, k)
    top = _kmeans_small(centres, t, TOP_ITERS, seed=0).astype(np.float32)
    top_norms = (top.astype(np.float64) ** 2).sum(1)
    branch = _nearest_chunked(centres, top, top_norms.astype(np.float32))
    perm = np.argsort(branch, kind="stable")             # centre rows in branch order
    branch_off = np.zeros(t + 1, np.int64)
    branch_off[1:] = np.cumsum(np.bincount(branch, minlength=t))
    new_offsets = np.zeros(k + 1, np.int64)
    new_offsets[1:] = np.cumsum(np.diff(list_offsets)[perm])
    top_u8, top_scale = quantize_top(top)

    def write(name, arr):
        arr.tofile(os.path.join(out_dir, name))
    write("meta", np.array([t, k, PQ_M, PQ_KSUB, int(list_offsets[-1])], dtype=np.int64))
    write("top_centres", top_u8)
    write("top_scale", top_scale)
    write("top_norms", top_norms.astype(np.float32))
    write("branch_offsets", branch_off)
    write("centres", centres[perm])
    write("centre_codes", centre_codes[perm])
    write("centre_norms", (centres.astype(np.float64) ** 2).sum(1).astype(np.float32)[perm])
    write("centre_codebook", centre_cb)
    write("list_offsets", new_offsets)
    write("list_codebook", list_cb)
    # entries in branch order, written list by list (bounded memory)
    with open(os.path.join(out_dir, "list_codes"), "wb") as fc, \
            open(os.path.join(out_dir, "list_ids"), "wb") as fi:
        for c in perm:
            a, b = int(list_offsets[c]), int(list_offsets[c + 1])
            list_codes[a:b].tofile(fc)
            e_id[a:b].astype(np.int32).tofile(fi)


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
        db = np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(n, DIMENSION))
        os.makedirs(self.index_path, exist_ok=True)

        # 1. centres; each row's own list and RAIR second list
        centres = _train_centroids(db, n, k)
        own, second = _assign_rair(db, n, centres)

        # 2. entries grouped by list: own copies first, then spilled copies, ids ascending
        ids = np.arange(n, dtype=np.int64)
        spilled = second >= 0
        e_id = np.concatenate([ids, ids[spilled]])
        e_list = np.concatenate([own, second[spilled]])
        order = np.argsort(e_list, kind="stable")
        e_id, e_list = e_id[order], e_list[order]
        list_offsets = np.zeros(k + 1, np.int64)
        list_offsets[1:] = np.cumsum(np.bincount(e_list, minlength=k))
        del ids, spilled, own, second, order

        # 3. residual codebook on a random sample of entries, then the code of every entry
        rng = np.random.default_rng(2)
        s = rng.choice(len(e_id), min(len(e_id), LIST_CB_SAMPLE), replace=False)
        list_cb = _pq_codebook(np.asarray(db[e_id[s]]) - centres[e_list[s]], LIST_CB_ITERS, first_seed=0)
        list_codes = _encode_aniso(db, centres, e_id, e_list, list_cb)

        # 4. PQ codes of the centres themselves (cheap routing)
        centre_cb = _pq_codebook(centres, CENTRE_CB_ITERS, first_seed=40)
        centre_codes = _pack4(_nearest_codes(centres, centre_cb))

        # 5. top level, branch order, all files
        _write_index(self.index_path, centres, centre_cb, centre_codes,
                     list_offsets, list_cb, list_codes, e_id)

    # ------------------------------------------------------------------
    # The ONLY disk read used by retrieval. Counts what it returns.
    # ------------------------------------------------------------------
    @staticmethod
    def _read(ctr: _Counters, path: str, dtype, row_len: int = 1, rows=None) -> np.ndarray:
        """
        Reads rows of `row_len` items of `dtype` from `path` and adds the number of
        bytes returned to ctr.bytes_read.
            rows = None           -> the whole file
            rows = (start, stop)  -> one contiguous range
            rows = int array      -> a gather of those rows (one seek per row)
        """
        itemsize = np.dtype(dtype).itemsize
        n_rows = os.path.getsize(path) // (itemsize * row_len)
        mm = np.memmap(path, dtype=dtype, mode="r", shape=(n_rows, row_len))
        if rows is None:
            out = np.array(mm)
        elif isinstance(rows, tuple):
            out = np.array(mm[rows[0]:rows[1]])
        else:
            out = np.array(mm[np.asarray(rows, dtype=np.int64)])
        del mm
        ctr.bytes_read += out.nbytes
        return out

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def _query_table(self, ctr, name, q, m, ksub):
        """Reads a PQ codebook and returns the byte table of q against it
        (m * ksub inner products of ds float32 values: 4096 bytes compared)."""
        ds = DIMENSION // m
        codebook = self._read(ctr, self._file(name), np.float32, ksub * ds).reshape(m, ksub, ds)
        ctr.dist_bytes += m * ksub * ds * FLOAT32_ELEMENT_SIZE
        return _byte_table(np.einsum("mkd,md->mk", codebook.astype(np.float64), q.reshape(m, ds)))

    def _route(self, ctr, q, knob, n_top, m, ksub):
        """Steps 1-3. Returns the opened lists (centre rows) and q . centre for each."""
        # 1. distance to every top centre, from its one-byte values
        top = self._read(ctr, self._file("top_centres"), np.uint8, DIMENSION)
        lo, step = self._read(ctr, self._file("top_scale"), np.float32, DIMENSION).astype(np.float64)
        top_norms = self._read(ctr, self._file("top_norms"), np.float32).ravel()
        top_dist = 1.0 + top_norms - 2.0 * (top.astype(np.float64) @ (q * step) + q @ lo)
        ctr.dist_bytes += n_top * DIMENSION

        # 2. approximate distance to every centre of the closest branches, from its PQ code
        branches = np.argsort(top_dist, kind="stable")[:min(n_top, branch_count(knob))]
        bounds = self._read(ctr, self._file("branch_offsets"), np.int64, 1,
                            np.stack([branches, branches + 1], 1).ravel()).reshape(-1, 2)
        table = self._query_table(ctr, "centre_codebook", q, m, ksub)
        rows, approx, norms = [], [], []
        for start, stop in bounds:
            start, stop = int(start), int(stop)
            codes = self._read(ctr, self._file("centre_codes"), np.uint8, m // 2, (start, stop))
            norm = self._read(ctr, self._file("centre_norms"), np.float32, 1, (start, stop)).ravel()
            ctr.dist_bytes += (stop - start) * (m // 2)
            rows.append(np.arange(start, stop, dtype=np.int64))
            approx.append(norm - 2 * _adc(table, codes))
            norms.append(norm)
        by_approx = np.argsort(np.concatenate(approx), kind="stable")
        rows, norms = np.concatenate(rows)[by_approx], np.concatenate(norms)[by_approx]

        # 3. open lists. Before choosing the i-th list, the first RECHECK_PER_LIST * i
        #    centres (approximate order) have been re-checked in float32; the closest
        #    re-checked one not yet opened is opened, unless it is farther than
        #    (1 + eps) * d1 (d1 = the first one opened). At most P_MAX lists.
        eps = knob / 100.0
        max_lists = min(P_MAX, len(rows))
        n_checkable = min(len(rows), RECHECK_PER_LIST * max_lists)
        exact = np.empty(n_checkable, np.float64)
        q_dot_c = np.empty(n_checkable, np.float64)
        taken = np.zeros(n_checkable, bool)
        n_checked, opened = 0, []
        while len(opened) < max_lists:
            need = min(len(rows), RECHECK_PER_LIST * (len(opened) + 1))
            if need > n_checked:
                centres = self._read(ctr, self._file("centres"), np.float32, DIMENSION,
                                     rows[n_checked:need])
                q_dot_c[n_checked:need] = centres.astype(np.float64) @ q
                exact[n_checked:need] = 1.0 + norms[n_checked:need] - 2.0 * q_dot_c[n_checked:need]
                ctr.dist_bytes += (need - n_checked) * ROW_BYTES
                n_checked = need
            # n_checked > len(opened), so at least one re-checked centre is still free
            free = np.flatnonzero(~taken[:n_checked])
            i = free[np.argmin(exact[free])]
            if opened and exact[i] > (1.0 + eps) * exact[opened[0]]:
                break
            taken[i] = True
            opened.append(i)
        opened = np.array(opened, np.int64)
        return rows[opened], q_dot_c[opened]

    def _scan(self, ctr, q, lists, q_dot_c, m, ksub):
        """Step 4. Scores every entry of the opened lists from its code,
        q . x = q . c + q . (x - c), and returns the positions of the best R."""
        bounds = self._read(ctr, self._file("list_offsets"), np.int64, 1,
                            np.stack([lists, lists + 1], 1).ravel()).reshape(-1, 2)
        n = int(np.sum(bounds[:, 1] - bounds[:, 0]))
        if n == 0:
            return np.empty(0, np.int64)
        pool = min(n, rerank_count(n))
        table = self._query_table(ctr, "list_codebook", q, m, ksub)

        def keep_best(score, pos):
            keep = np.argpartition(-score, pool - 1)[:pool]
            return score[keep], pos[keep]

        best_score = np.empty(0, np.float32)
        best_pos = np.empty(0, np.int64)
        for qc, (start, stop) in zip(q_dot_c, bounds):
            for a in range(int(start), int(stop), ADC_CHUNK):
                b = min(int(stop), a + ADC_CHUNK)
                codes = self._read(ctr, self._file("list_codes"), np.uint8, m // 2, (a, b))
                ctr.dist_bytes += (b - a) * (m // 2)
                best_score = np.concatenate([best_score, _adc(table, codes) + np.float32(qc)])
                best_pos = np.concatenate([best_pos, np.arange(a, b, dtype=np.int64)])
                if len(best_score) > 4 * pool:          # bound memory
                    best_score, best_pos = keep_best(best_score, best_pos)
        if len(best_score) > pool:
            best_score, best_pos = keep_best(best_score, best_pos)
        return np.sort(best_pos)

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
        n_top, _, m, ksub, _ = (int(v) for v in self._read(ctr, self._file("meta"), np.int64).ravel())

        lists, q_dot_c = self._route(ctr, q, knob, n_top, m, ksub)    # steps 1-3
        pos = self._scan(ctr, q, lists, q_dot_c, m, ksub)              # step 4
        if len(pos) == 0:
            return [], int(ctr.bytes_read), int(ctr.dist_bytes)

        # 5. the entries' row ids; a spilled row kept twice is re-ranked once
        ids = self._read(ctr, self._file("list_ids"), np.int32, 1, pos).ravel().astype(np.int64)
        cand = np.unique(ids)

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
    # Small self-test: writes a RANDOM 10,000-row database (unit rows, like the real
    # embeddings), builds this index over it, compares a few knob values with the
    # exact answer, and cleans up. It says nothing about recall/cost on the real data.
    #
    # On the real data, with the index already built next to the database file:
    #     db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)
    import shutil
    import time

    demo_path = "demo_db.dat"
    rng = np.random.default_rng(123)
    demo_rows = rng.normal(size=(10_000, DIMENSION))
    demo_rows = (demo_rows / np.linalg.norm(demo_rows, axis=1, keepdims=True)).astype(np.float32)
    demo_rows.tofile(demo_path)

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
