"""Two-level Spilled IVF-PQ16, with codes read in stages and an int8 re-rank.

A query (search_width is the knob):
  1. score the T = 256 top centers, keep the max(16, 3 * search_width) closest branches
     (a branch is the centers under one top center)
  2. score the centers of those branches with the first 8 bytes of their PQ codes, and the best
     max(512, half) of them again with the last 8 bytes
  3. re-check the best centers on their int8 copy and open every list whose center is at most
     0.003 * search_width farther than the nearest one (plain distances, not squared)
  4. score every entry of those lists with the first 4 bytes of its PQ code, the best
     max(W, 40%) with the next 4 bytes, and the best W = max(R, 2500, 10%) with the last 8.
     From knob 75 on, every entry gets the first 8 bytes.
  5. score the best R = max(300, 0.3%) rows on the int8 copy of the database
  6. re-rank the best max(40, 20%) of those exactly from the database file
  7. read the stored neighbours of the top_k rows found, score the ones not seen yet on the int8
     copy, and re-rank exactly the ones that could still enter the top_k. Repeat from the top_k
     rows not expanded yet, until there are none

A code is 16 bytes and byte j holds sub-vectors 2j and 2j + 1, so its first bytes describe the
first dimensions. Each stage of a code lives in its own file, so a stage reads only the bytes of
the entries that reach it. The stages add up to the same score as the whole code.

Index files in <database_file_path>.index/, raw binary:
    top_centres         uint8   (T, 64)     round((t - lo) / step)
    top_scale           float32 (2, 64)     lo, step
    top_norms           float32 (T,)        ||t||^2, before rounding
    branch_offsets      int64   (T+1,)      branch b = center rows [off[b], off[b+1])
    centre_codes_0      uint8   (K, 8)      bytes 0-7 of the 32 x 4-bit PQ code, in branch order
    centre_codes_1      uint8   (K, 8)      bytes 8-15
    centre_norm_bytes   uint8   (K,)        round((||c||^2 - lo) / step)
    centre_norm_scale   float32 (2,)        lo, step
    centre_norms        float32 (K,)        ||c||^2
    centres_int8        uint8   (K, 64)     round((c - lo) / step)
    centres_int8_scale  float32 (2, 64)     lo, step
    centre_codebook     float32 (32, 16, 2)
    list_offsets        int64   (K+1,)      list c = entries [off[c], off[c+1])
    list_codes_0        uint8   (E, 4)      bytes 0-3 of the PQ code of row - center
    list_codes_1        uint8   (E, 4)      bytes 4-7
    list_codes_2        uint8   (E, 8)      bytes 8-15
    list_ids            int32   (E,)        a spilled row appears twice
    list_codebook       float32 (32, 16, 2)
    rows_int8           uint8   (N, 64)     round((x - lo) / step), the whole database
    rows_int8_scale     float32 (2, 64)     lo, step
    row_neighbours_<p>  int32   (N, 32)     the 32 most similar rows among the rows of the lists a
                                            row is stored in, nearest first, -1 if fewer. Split
                                            into files of NEIGHBOUR_FILE_ROWS rows (p = row // that)

Bytes per comparison (every byte of these files that a query reads is also compared):
    top center          64 + 4 (norm), plus 512 once per query for lo and step
    center code         8 + 1 (norm), plus 8 for the refined centers, plus 8 once for lo and step
    re-checked center   64 + 4 (norm), plus 512 once per query for lo and step
    list entry code     4, plus 4 and 8 for the entries that reach the later stages
    int8 row            64, plus 512 once per query for lo and step (also for expanded rows)
    re-ranked row       256
    lookup table        4096, two per query
Offsets, row ids and neighbour ids are read but never compared.
"""

import math
import os
from typing import Annotated, List, Tuple

import numpy as np

DIMENSION = 64
FLOAT32_ELEMENT_SIZE = np.dtype(np.float32).itemsize
ROW_BYTES = DIMENSION * FLOAT32_ELEMENT_SIZE
NORM_BYTES = FLOAT32_ELEMENT_SIZE

# Build settings
MAX_LISTS = 16_384            # K on 20M
ROWS_PER_LIST = 1000
KMEANS_SAMPLE = 2_000_000
KMEANS_ITERS = 20
RAIR_LAMBDA = 0.5
RAIR_CANDIDATES = 10
PQ_M = 32                     # sub-vectors per code
PQ_KSUB = 16                  # 4 bits
PQ_DS = DIMENSION // PQ_M     # dimensions per sub-vector
CODE_BYTES = PQ_M // 2
LIST_CB_SAMPLE = 200_000
LIST_CB_ITERS = 15
CENTRE_CB_ITERS = 25
ANISO_ETA = 4.0               # weight of the error along x
ANISO_PASSES = 2
TOP_T = 256
TOP_ITERS = 50

# Retrieval settings
# branches searched = max(BRANCH_MIN, BRANCH_PER_KNOB * search_width)
BRANCH_MIN = 16
BRANCH_PER_KNOB = 3
RECHECK_PER_LIST = 8
P_MAX = 320                   # most lists one query opens
# centers scored with the whole code: max(CENTRE_REFINE_MIN, CENTRE_REFINE_SHARE * centers)
CENTRE_SPLITS = (8, 16)       # end byte of each stage of a center code
CENTRE_REFINE_MIN = 512
CENTRE_REFINE_SHARE = 0.5
# lists open while sqrt(d) <= sqrt(d1) + OPEN_GAP_PER_KNOB * search_width
OPEN_GAP_PER_KNOB = 0.003
# entries that reach stage s of their code: max(W, LIST_STAGE_SHARE[s] * n), and W for the last
LIST_SPLITS = (4, 8, 16)      # end byte of each stage of a list code
LIST_STAGE_SHARE = (1.0, 0.4)
# From this knob on, every entry gets the first two stages (8 bytes). The widest searches sit at the
# recall ceiling, where more lists cannot win back true answers that a 4-byte score dropped.
FULL_FIRST_STAGE_KNOB = 75
# W = max(R, REFINE_MIN, REFINE_FRAC * n), the entries scored with the whole code
REFINE_MIN = 2500
REFINE_FRAC = 0.1
# rows scored on the int8 copy: R = max(RERANK_MIN, RERANK_FRAC * n)
RERANK_MIN = 300
RERANK_FRAC = 0.003
# rows re-ranked in float32: max(EXACT_MIN, EXACT_FRAC * R)
EXACT_MIN = 40
EXACT_FRAC = 0.2
# neighbour expansion: rows stored per row, and how far below the k-th best exact score an int8
# score may be and still get an exact re-rank (largest int8 error seen on true answers: 0.0053)
NEIGHBOURS = 32
EXPAND_INT8_MARGIN = 0.006
EXPAND_ROUNDS_MAX = 10             # a safety cap, the loop stops when no top_k row is left to expand
NEIGHBOUR_FILE_ROWS = 10_000_000   # rows per neighbour file, 1.28 GB, under Git LFS's 2 GB per file
CODES_PER_READ = 65_536            # codes read at a time
ROWS_PER_PASS = 2_000_000          # database rows quantized at a time


class _Counters:
    def __init__(self):
        self.bytes_read = 0
        self.dist_bytes = 0


def num_lists(n_rows: int) -> int:
    """K: a power of two near n_rows / ROWS_PER_LIST, at most MAX_LISTS."""
    k = 2 ** int(round(np.log2(max(1.0, n_rows / ROWS_PER_LIST))))
    return int(max(1, min(MAX_LISTS, k, n_rows)))


def branch_count(search_width: int) -> int:
    """Grows with the knob, a fixed count caps recall."""
    return int(max(BRANCH_MIN, math.ceil(search_width * BRANCH_PER_KNOB)))


def rerank_count(n_entries: int) -> int:
    return int(max(RERANK_MIN, math.ceil(RERANK_FRAC * n_entries)))


def stage_counts(n_entries: int, search_width: int) -> List[int]:
    """Entries scored by each stage of a list code, never more than the stage before."""
    w = min(n_entries, max(rerank_count(n_entries), REFINE_MIN, math.ceil(REFINE_FRAC * n_entries)))
    shares = LIST_STAGE_SHARE if search_width < FULL_FIRST_STAGE_KNOB else (1.0,) * len(LIST_STAGE_SHARE)
    counts = [min(n_entries, max(w, math.ceil(share * n_entries))) for share in shares]
    return counts + [w]


def exact_count(n_rows: int) -> int:
    return int(max(EXACT_MIN, math.ceil(EXACT_FRAC * n_rows)))


# PQ helpers

def _pack4(codes: np.ndarray) -> np.ndarray:
    """(n, M) 4-bit codes -> (n, M/2) bytes, even sub-vector in the low 4 bits."""
    c = codes.astype(np.uint8)
    return (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8)


def _byte_table(table: np.ndarray) -> np.ndarray:
    """(M, 16) table -> (M/2, 256) table indexed by a whole code byte."""
    b = np.arange(256)
    return (table[0::2][:, b & 15] + table[1::2][:, b >> 4]).astype(np.float32)


def _score_codes(table: np.ndarray, codes: np.ndarray) -> np.ndarray:
    return table[np.arange(table.shape[0]), codes].sum(axis=1, dtype=np.float32)


# Build helpers

def _kmeans_small(X, k, iters, seed=0):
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
    return np.stack([_kmeans_small(X[:, j * PQ_DS:(j + 1) * PQ_DS], PQ_KSUB, iters, seed=first_seed + j)
                     for j in range(PQ_M)]).astype(np.float32)


def _nearest_codes(X, cb):
    return np.stack([np.argmin((cb[j] ** 2).sum(1)[None] - 2 * X[:, j * PQ_DS:(j + 1) * PQ_DS] @ cb[j].T, 1)
                     for j in range(PQ_M)], 1)


def _nearest_chunked(X, cent, cent_norms, chunk=16_384):
    out = np.empty(len(X), np.int64)
    for a in range(0, len(X), chunk):
        out[a:a + chunk] = np.argmin(cent_norms[None] - 2 * X[a:a + chunk] @ cent.T, 1)
    return out


def _train_centres(db, n, k):
    """k-means on a sample. Empty clusters restart at a random row."""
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


def _assign_lists(db, n, centres):
    """Own list and second list (-1 = no copy) of every row.
    RAIR (Yang and Chen): among the nearest centers pick argmin ||r2||^2 + lambda <r1, r2>,
    r = center - x. No copy if the own center wins."""
    centre_norms = (centres * centres).sum(1)
    n_cand = min(RAIR_CANDIDATES, len(centres))
    own = np.empty(n, np.int32)
    second = np.empty(n, np.int32)

    for a in range(0, n, 8192):
        b = min(n, a + 8192)
        x = np.asarray(db[a:b])
        dist = centre_norms[None] - 2 * (x @ centres.T)
        cand = np.argpartition(dist, n_cand - 1, 1)[:, :n_cand]
        # column 0 = nearest center
        cand = np.take_along_axis(cand, np.argsort(np.take_along_axis(dist, cand, 1), 1), 1)
        resid = centres[cand] - x[:, None, :]
        loss = (resid * resid).sum(2) + RAIR_LAMBDA * np.einsum("nd,nkd->nk", resid[:, 0], resid)
        best = np.argmin(loss, 1)
        own[a:b] = cand[:, 0]
        second[a:b] = np.where(best == 0, -1, cand[np.arange(len(x)), best])
    return own, second


def _encode_entries(db, centres, entry_ids, entry_lists, cb):
    """PQ codes of the residuals, picked with ScaNN's anisotropic loss
    ||err||^2 + (eta - 1) <err, x>^2. The codebook itself is plain k-means."""
    out = np.empty((len(entry_ids), CODE_BYTES), np.uint8)

    for a in range(0, len(entry_ids), 800_000):
        b = min(len(entry_ids), a + 800_000)
        ids = entry_ids[a:b]
        order = np.argsort(ids, kind="stable")        # file order
        x = np.empty((b - a, DIMENSION), np.float32)
        x[order] = np.asarray(db[ids[order]])
        resid = x - centres[entry_lists[a:b]]
        codes = _nearest_codes(resid, cb)
        err = resid - np.concatenate([cb[m][codes[:, m]] for m in range(PQ_M)], 1)
        for _ in range(ANISO_PASSES):
            for m in range(PQ_M):
                sl = slice(m * PQ_DS, (m + 1) * PQ_DS)
                # error of the other sub-vectors
                other_par = (err * x).sum(1) - (err[:, sl] * x[:, sl]).sum(1)
                other_sq = (err * err).sum(1) - (err[:, sl] ** 2).sum(1)
                # error of this one for each codeword
                sub_err = resid[:, None, sl] - cb[m][None]
                par = other_par[:, None] + (sub_err * x[:, None, sl]).sum(2)
                best = np.argmin(other_sq[:, None] + (sub_err ** 2).sum(2) + (ANISO_ETA - 1) * par ** 2, 1)
                codes[:, m] = best
                err[:, sl] = sub_err[np.arange(len(best)), best]
        out[a:b] = _pack4(codes)
    return out


def _scale(lo, hi):
    """lo and step that map [lo, hi] onto 0..255. A constant column gets step 1."""
    lo = np.asarray(lo, np.float32)
    step = (np.asarray(hi, np.float32) - lo) / 255
    return np.stack([lo, np.where(step > 0, step, 1)]).astype(np.float32)


def _to_uint8(x, scale):
    return np.rint((np.asarray(x, np.float64) - scale[0]) / scale[1]).clip(0, 255).astype(np.uint8)


def quantize_top(top):
    top = top.astype(np.float32)
    scale = _scale(top.min(0), top.max(0))
    return _to_uint8(top, scale), scale


def _write_split(out_dir, name, codes, splits):
    """Writes byte columns [start, end) of codes to name_0, name_1, ..., one file per stage."""
    start = 0
    for s, end in enumerate(splits):
        np.ascontiguousarray(codes[:, start:end]).tofile(os.path.join(out_dir, f"{name}_{s}"))
        start = end


def _write_centre_files(out_dir, centres, centre_codes):
    """Center files, for centers already in branch order."""
    norms = (centres.astype(np.float64) ** 2).sum(1).astype(np.float32)
    norm_scale = _scale(norms.min(), norms.max())
    cent_scale = _scale(centres.min(0), centres.max(0))
    _write_split(out_dir, "centre_codes", centre_codes, CENTRE_SPLITS)
    _to_uint8(norms, norm_scale).tofile(os.path.join(out_dir, "centre_norm_bytes"))
    norm_scale.tofile(os.path.join(out_dir, "centre_norm_scale"))
    norms.tofile(os.path.join(out_dir, "centre_norms"))
    _to_uint8(centres, cent_scale).tofile(os.path.join(out_dir, "centres_int8"))
    cent_scale.tofile(os.path.join(out_dir, "centres_int8_scale"))


def _write_rows_int8(out_dir, db):
    """The database in int8, one lowest value and one step per dimension. Two passes over the file."""
    n = len(db)
    lo = np.full(DIMENSION, np.inf, np.float32)
    hi = np.full(DIMENSION, -np.inf, np.float32)
    for a in range(0, n, ROWS_PER_PASS):
        x = np.asarray(db[a:a + ROWS_PER_PASS])
        lo, hi = np.minimum(lo, x.min(0)), np.maximum(hi, x.max(0))
    scale = _scale(lo, hi)
    with open(os.path.join(out_dir, "rows_int8"), "wb") as f:
        for a in range(0, n, ROWS_PER_PASS):
            _to_uint8(db[a:a + ROWS_PER_PASS], scale).tofile(f)
    scale.tofile(os.path.join(out_dir, "rows_int8_scale"))


def _write_neighbours(out_dir, db, list_offsets, entry_ids):
    """row_neighbours: for every row, the NEIGHBOURS most similar other rows among the rows of the
    lists it is stored in, nearest first. Answers sit in crowds, so the rows a search finds point
    to the true answers it missed. Exact float32 similarity inside each list, merged over the
    lists of a spilled row. Rows are indexed by id, so the order of the lists does not matter."""
    n = len(db)
    best_ids = np.full((n, NEIGHBOURS), -1, np.int32)
    best_sim = np.full((n, NEIGHBOURS), -np.inf, np.float32)
    for c in range(len(list_offsets) - 1):
        rows = np.unique(entry_ids[list_offsets[c]:list_offsets[c + 1]]).astype(np.int64)
        if len(rows) < 2:
            continue
        x = np.asarray(db[rows], dtype=np.float32)
        sim = x @ x.T
        np.fill_diagonal(sim, -np.inf)
        k = min(NEIGHBOURS, len(rows) - 1)
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ids = np.concatenate([best_ids[rows], rows[top].astype(np.int32)], axis=1)
        sims = np.concatenate([best_sim[rows], np.take_along_axis(sim, top, axis=1)], axis=1)
        # a row stored in two lists can meet the same neighbour twice, keep it once
        order = np.argsort(ids, axis=1, kind="stable")
        ids, sims = np.take_along_axis(ids, order, axis=1), np.take_along_axis(sims, order, axis=1)
        again = np.zeros(ids.shape, bool)
        again[:, 1:] = ids[:, 1:] == ids[:, :-1]
        sims[again | (ids < 0)] = -np.inf
        keep = np.argpartition(-sims, NEIGHBOURS - 1, axis=1)[:, :NEIGHBOURS]
        best_ids[rows] = np.take_along_axis(ids, keep, axis=1)
        best_sim[rows] = np.take_along_axis(sims, keep, axis=1)
    best_ids[~np.isfinite(best_sim)] = -1
    # nearest first, a block of rows at a time so the sort needs little memory
    for p, start in enumerate(range(0, n, NEIGHBOUR_FILE_ROWS)):
        stop = min(n, start + NEIGHBOUR_FILE_ROWS)
        with open(os.path.join(out_dir, f"row_neighbours_{p}"), "wb") as f:
            for a in range(start, stop, ROWS_PER_PASS):
                b = min(stop, a + ROWS_PER_PASS)
                order = np.argsort(-best_sim[a:b], axis=1, kind="stable")
                np.take_along_axis(best_ids[a:b], order, axis=1).tofile(f)


def _write_index(out_dir, centres, centre_cb, centre_codes, list_offsets, list_cb, list_codes, entry_ids):
    """Writes all files except rows_int8, with centers and lists reordered by branch."""
    k = len(centres)
    t = min(TOP_T, k)
    top = _kmeans_small(centres, t, TOP_ITERS, seed=0).astype(np.float32)
    top_norms = (top.astype(np.float64) ** 2).sum(1)
    branch = _nearest_chunked(centres, top, top_norms.astype(np.float32))
    perm = np.argsort(branch, kind="stable")
    branch_off = np.zeros(t + 1, np.int64)
    branch_off[1:] = np.cumsum(np.bincount(branch, minlength=t))
    new_offsets = np.zeros(k + 1, np.int64)
    new_offsets[1:] = np.cumsum(np.diff(list_offsets)[perm])
    top_u8, top_scale = quantize_top(top)

    def write(name, arr):
        arr.tofile(os.path.join(out_dir, name))
    write("top_centres", top_u8)
    write("top_scale", top_scale)
    write("top_norms", top_norms.astype(np.float32))
    write("branch_offsets", branch_off)
    _write_centre_files(out_dir, centres[perm], centre_codes[perm])
    write("centre_codebook", centre_cb)
    write("list_offsets", new_offsets)
    write("list_codebook", list_cb)
    # list_ids marks a finished build, so it gets its name last
    ids_path = os.path.join(out_dir, "list_ids")
    if os.path.exists(ids_path):
        os.remove(ids_path)
    stage_files = [open(os.path.join(out_dir, f"list_codes_{s}"), "wb") for s in range(len(LIST_SPLITS))]
    with open(ids_path + ".tmp", "wb") as fi:
        for c in perm:
            a, b = int(list_offsets[c]), int(list_offsets[c + 1])
            start = 0
            for f, end in zip(stage_files, LIST_SPLITS):
                np.ascontiguousarray(list_codes[a:b, start:end]).tofile(f)
                start = end
            entry_ids[a:b].astype(np.int32).tofile(fi)
    for f in stage_files:
        f.close()
    os.replace(ids_path + ".tmp", ids_path)


class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        # the evaluator only passes the database path
        self.db_path = database_file_path
        self.index_path = index_file_path or (database_file_path + ".index")
        # never overwrite a finished index
        if new_db and not os.path.exists(os.path.join(self.index_path, "list_ids")):
            self._build_index()

    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def insert_records(self, rows: Annotated[np.ndarray, (int, DIMENSION)]):
        """Appends rows and rebuilds the index."""
        num_old_records = self._get_num_records()
        num_new_records = len(rows)
        full_shape = (num_old_records + num_new_records, DIMENSION)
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
        """Loads all 5 GB. For debugging only, never in retrieval."""
        num_records = self._get_num_records()
        vectors = np.memmap(self.db_path, dtype=np.float32, mode="r",
                            shape=(num_records, DIMENSION))
        return np.array(vectors)

    def _file(self, name: str) -> str:
        return os.path.join(self.index_path, name)

    def _build_index(self):
        n = self._get_num_records()
        k = num_lists(n)
        db = np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(n, DIMENSION))
        os.makedirs(self.index_path, exist_ok=True)

        # 1. centers and lists of each row
        centres = _train_centres(db, n, k)
        own, second = _assign_lists(db, n, centres)

        # 2. group by list, own copies before spilled ones
        ids = np.arange(n, dtype=np.int64)
        spilled = second >= 0
        entry_ids = np.concatenate([ids, ids[spilled]])
        entry_lists = np.concatenate([own, second[spilled]])
        order = np.argsort(entry_lists, kind="stable")
        entry_ids, entry_lists = entry_ids[order], entry_lists[order]
        list_offsets = np.zeros(k + 1, np.int64)
        list_offsets[1:] = np.cumsum(np.bincount(entry_lists, minlength=k))
        del ids, spilled, own, second, order

        # 3. residual codes
        rng = np.random.default_rng(2)
        s = rng.choice(len(entry_ids), min(len(entry_ids), LIST_CB_SAMPLE), replace=False)
        list_cb = _pq_codebook(np.asarray(db[entry_ids[s]]) - centres[entry_lists[s]],
                               LIST_CB_ITERS, first_seed=0)
        list_codes = _encode_entries(db, centres, entry_ids, entry_lists, list_cb)

        # 4. center codes
        centre_cb = _pq_codebook(centres, CENTRE_CB_ITERS, first_seed=40)
        centre_codes = _pack4(_nearest_codes(centres, centre_cb))

        # 5. int8 copy of the database, top level and the other files
        _write_rows_int8(self.index_path, db)
        _write_neighbours(self.index_path, db, list_offsets, entry_ids)
        _write_index(self.index_path, centres, centre_cb, centre_codes,
                     list_offsets, list_cb, list_codes, entry_ids)

    @staticmethod
    def _read(ctr: _Counters, path: str, dtype, row_len: int = 1, rows=None) -> np.ndarray:
        """All retrieval reads, counted. rows: None (whole file), (start, stop) or row numbers in
        any order. Row numbers are read in file order, and a run of neighboring rows in one read,
        which reads exactly the same bytes as one read per row. A row asked for twice is read twice.
        Plain reads, because on Linux a memory-mapped file counts a big block around
        every row we touch as used RAM, which can pass 200 MB."""
        row_bytes = np.dtype(dtype).itemsize * row_len
        if rows is None:
            rows = (0, os.path.getsize(path) // row_bytes)
        order = None
        if isinstance(rows, tuple):
            starts, counts = [int(rows[0])], [int(rows[1]) - int(rows[0])]
        else:
            rows = np.asarray(rows, np.int64).ravel()
            order = np.argsort(rows, kind="stable")
            ranked = rows[order]
            breaks = np.flatnonzero(np.diff(ranked) != 1) + 1
            starts = ranked[np.concatenate([[0], breaks])].tolist() if len(ranked) else []
            counts = np.diff(np.concatenate([[0], breaks, [len(ranked)]])).tolist() if len(ranked) else []
        out = np.empty((sum(counts), row_len), dtype)
        buf = out.reshape(-1).view(np.uint8)
        with open(path, "rb", buffering=0) as f:
            done = 0
            for start, count in zip(starts, counts):
                part = buf[done:done + count * row_bytes]
                if hasattr(os, "preadv"):
                    got = os.preadv(f.fileno(), [part], start * row_bytes)
                else:
                    f.seek(start * row_bytes)
                    got = f.readinto(part)
                if got != part.nbytes:
                    raise IOError(f"{path} is too short (run git lfs pull if it is an index file)")
                done += part.nbytes
        if order is not None:
            unsorted = np.empty_like(out)
            unsorted[order] = out
            out = unsorted
        ctr.bytes_read += out.nbytes
        return out

    def _read_neighbours(self, ctr, rows):
        """Stored neighbours of the given rows, from the file that holds each row. Reads the same
        bytes as one file would, 128 per row."""
        rows = np.asarray(rows, np.int64)
        out = np.empty((len(rows), NEIGHBOURS), np.int32)
        part = rows // NEIGHBOUR_FILE_ROWS
        for p in np.unique(part).tolist():
            sel = part == p
            out[sel] = self._read(ctr, self._file(f"row_neighbours_{p}"), np.int32, NEIGHBOURS,
                                  rows[sel] - p * NEIGHBOUR_FILE_ROWS)
        return out

    def _query_table(self, ctr, name, q):
        codebook = self._read(ctr, self._file(name), np.float32, PQ_KSUB * PQ_DS).reshape(PQ_M, PQ_KSUB, PQ_DS)
        ctr.dist_bytes += PQ_M * PQ_KSUB * PQ_DS * FLOAT32_ELEMENT_SIZE
        return _byte_table(np.einsum("mkd,md->mk", codebook.astype(np.float64), q.reshape(PQ_M, PQ_DS)))

    def _candidate_centres(self, ctr, q, search_width):
        """Steps 1-2: centers of the closest branches, best first by their PQ distance."""
        # 1. ||q - t||^2 with ||q|| = 1 and t rounded to lo + u * step
        top = self._read(ctr, self._file("top_centres"), np.uint8, DIMENSION)
        n_top = len(top)
        lo, step = self._read(ctr, self._file("top_scale"), np.float32, DIMENSION).astype(np.float64)
        top_norms = self._read(ctr, self._file("top_norms"), np.float32).ravel()
        top_dist = 1.0 + top_norms - 2.0 * (top.astype(np.float64) @ (q * step) + q @ lo)
        ctr.dist_bytes += n_top * (DIMENSION + NORM_BYTES) + 2 * ROW_BYTES    # + lo and step
        branches = np.argsort(top_dist, kind="stable")[:min(n_top, branch_count(search_width))]

        # 2. the first stage of every center code, with a 1-byte norm
        bounds = self._read(ctr, self._file("branch_offsets"), np.int64, 1,
                            np.stack([branches, branches + 1], 1).ravel()).reshape(-1, 2)
        table = self._query_table(ctr, "centre_codebook", q)
        norm_lo, norm_step = self._read(ctr, self._file("centre_norm_scale"), np.float32).ravel().astype(np.float64)
        ctr.dist_bytes += 2 * FLOAT32_ELEMENT_SIZE
        first = CENTRE_SPLITS[0]
        rows, dist = [], []
        for start, stop in bounds:
            start, stop = int(start), int(stop)
            codes = self._read(ctr, self._file("centre_codes_0"), np.uint8, first, (start, stop))
            norm = self._read(ctr, self._file("centre_norm_bytes"), np.uint8, 1, (start, stop)).ravel()
            ctr.dist_bytes += (stop - start) * (first + 1)
            rows.append(np.arange(start, stop, dtype=np.int64))
            dist.append(norm_lo + norm_step * norm - 2.0 * _score_codes(table[:first], codes))
        rows, dist = np.concatenate(rows), np.concatenate(dist)
        order = np.argsort(dist, kind="stable")

        # the later stages only for the best centers. Re-checks that go past them use the
        # order from the first stage.
        n_refined = min(len(order), max(CENTRE_REFINE_MIN, math.ceil(CENTRE_REFINE_SHARE * len(order))))
        head = order[:n_refined]
        start = first
        for s, end in enumerate(CENTRE_SPLITS[1:], 1):
            codes = self._read(ctr, self._file(f"centre_codes_{s}"), np.uint8, end - start, rows[head])
            ctr.dist_bytes += len(head) * (end - start)
            dist[head] -= 2.0 * _score_codes(table[start:end], codes)
            start = end
        head = head[np.argsort(dist[head], kind="stable")]
        return rows[np.concatenate([head, order[n_refined:]])]

    def _open_lists(self, ctr, q, rows, search_width):
        """Step 3. Re-checks 8 more centers before each list and stops at the first center more than
        gap = OPEN_GAP_PER_KNOB * search_width farther from the query than the first list opened (plain
        distances, the first list is the closest re-checked center, not always the true nearest).
        A true answer at distance a from the query, stored at distance r from its center, has its
        center within a + r of the query, so the room needed beyond the nearest center depends on
        the list sizes and not on how close the query happens to be to a center. A re-check uses
        the int8 copy of the center and its exact norm."""
        gap = OPEN_GAP_PER_KNOB * search_width
        max_lists = min(P_MAX, len(rows))
        n_checkable = min(len(rows), RECHECK_PER_LIST * max_lists)
        exact = np.empty(n_checkable, np.float64)
        q_dot_c = np.empty(n_checkable, np.float64)
        taken = np.zeros(n_checkable, bool)
        n_checked, opened = 0, []
        lo = step = None
        while len(opened) < max_lists:
            need = min(len(rows), RECHECK_PER_LIST * (len(opened) + 1))
            if need > n_checked:
                if lo is None:
                    lo, step = self._read(ctr, self._file("centres_int8_scale"), np.float32,
                                          DIMENSION).astype(np.float64)
                    ctr.dist_bytes += 2 * ROW_BYTES
                new = rows[n_checked:need]
                centres = self._read(ctr, self._file("centres_int8"), np.uint8, DIMENSION, new)
                norms = self._read(ctr, self._file("centre_norms"), np.float32, 1, new).ravel()
                q_dot_c[n_checked:need] = centres.astype(np.float64) @ (q * step) + q @ lo
                exact[n_checked:need] = 1.0 + norms - 2.0 * q_dot_c[n_checked:need]
                ctr.dist_bytes += (need - n_checked) * (DIMENSION + NORM_BYTES)
                n_checked = need
            # never empty, we check more than we open
            free = np.flatnonzero(~taken[:n_checked])
            i = free[np.argmin(exact[free])]
            if opened and math.sqrt(max(exact[i], 0.0)) > math.sqrt(max(exact[opened[0]], 0.0)) + gap:
                break
            taken[i] = True
            opened.append(i)
        opened = np.array(opened, np.int64)
        return rows[opened], q_dot_c[opened]

    def _scan(self, ctr, q, lists, q_dot_c, search_width):
        """Step 4: positions of the R best entries by q.c + q.residual, best first.
        Every entry gets the first stage of its code, and each later stage goes only to the best
        entries by the score so far (stage_counts)."""
        bounds = self._read(ctr, self._file("list_offsets"), np.int64, 1,
                            np.stack([lists, lists + 1], 1).ravel()).reshape(-1, 2)
        n = int(np.sum(bounds[:, 1] - bounds[:, 0]))
        if n == 0:
            return np.empty(0, np.int64)
        table = self._query_table(ctr, "list_codebook", q)
        counts = stage_counts(n, search_width)

        first = LIST_SPLITS[0]
        score = np.empty(n, np.float32)
        pos = np.empty(n, np.int64)
        done = 0
        for qc, (start, stop) in zip(q_dot_c, bounds):
            for a in range(int(start), int(stop), CODES_PER_READ):
                b = min(int(stop), a + CODES_PER_READ)
                codes = self._read(ctr, self._file("list_codes_0"), np.uint8, first, (a, b))
                ctr.dist_bytes += (b - a) * first
                score[done:done + b - a] = _score_codes(table[:first], codes) + np.float32(qc)
                pos[done:done + b - a] = np.arange(a, b, dtype=np.int64)
                done += b - a

        keep = np.arange(n)
        start = first
        for s, end in enumerate(LIST_SPLITS[1:], 1):
            if counts[s] < len(keep):
                keep = keep[np.argpartition(-score[keep], counts[s] - 1)[:counts[s]]]
            codes = self._read(ctr, self._file(f"list_codes_{s}"), np.uint8, end - start, pos[keep])
            ctr.dist_bytes += len(keep) * (end - start)
            score[keep] += _score_codes(table[start:end], codes)
            start = end
        pool = min(len(keep), rerank_count(n))
        if pool < len(keep):
            keep = keep[np.argpartition(-score[keep], pool - 1)[:pool]]
        keep = keep[np.lexsort((pos[keep], -score[keep]))]
        return pos[keep]

    def retrieve_one(self, query: Annotated[np.ndarray, (DIMENSION,)],
                     search_width: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        """search_width is the knob: the distance gap for opening lists is 0.003 * search_width,
        and it also sets how many groups are searched. Returns (ids, bytes_read, dist_bytes)."""
        query = np.asarray(query, dtype=np.float32)
        if query.size != DIMENSION:
            raise ValueError(f"retrieve_one takes ONE query of {DIMENSION} values, "
                             f"got shape {query.shape}")
        q = query.reshape(-1).astype(np.float64)
        q /= np.linalg.norm(q)
        ctr = _Counters()

        rows = self._candidate_centres(ctr, q, search_width)
        lists, q_dot_c = self._open_lists(ctr, q, rows, search_width)
        pos = self._scan(ctr, q, lists, q_dot_c, search_width)
        if len(pos) == 0:
            return [], int(ctr.bytes_read), int(ctr.dist_bytes)

        # 5. distinct rows, best first. A spilled row can come twice, its better copy counts.
        ids = self._read(ctr, self._file("list_ids"), np.int32, 1, pos).ravel().astype(np.int64)
        _, first_copy = np.unique(ids, return_index=True)
        cand = ids[np.sort(first_copy)]
        # the int8 copy decides which rows are worth a float32 read
        scale8 = None

        def int8_scores(rows):
            nonlocal scale8
            if scale8 is None:
                scale8 = self._read(ctr, self._file("rows_int8_scale"), np.float32, DIMENSION).astype(np.float64)
                ctr.dist_bytes += 2 * ROW_BYTES
            rows8 = self._read(ctr, self._file("rows_int8"), np.uint8, DIMENSION, rows)
            ctr.dist_bytes += len(rows) * DIMENSION
            return rows8.astype(np.float64) @ (q * scale8[1]) + q @ scale8[0]

        def exact_scores(rows):
            vectors = self._read(ctr, self.db_path, np.float32, DIMENSION, rows)
            ctr.dist_bytes += len(rows) * ROW_BYTES
            return vectors.astype(np.float64) @ q

        n_exact = exact_count(len(cand))
        if len(cand) > n_exact:
            approx = int8_scores(cand)
            cand = cand[np.argpartition(-approx, n_exact - 1)[:n_exact]]

        # 6. exact re-rank. Rows have norm 1, so dot = cosine. Lower id wins ties.
        scores = exact_scores(cand)
        order = np.lexsort((cand, -scores))

        # 7. neighbour expansion from the rows we would return. Only a new row whose int8 score is
        # within the int8 error of the current k-th best can still enter the top_k. A row that
        # enters the top_k is expanded in the next round, so a crowd is followed until it is covered.
        expanded = set()
        seen = set(cand.tolist())
        for _ in range(EXPAND_ROUNDS_MAX):
            seeds = np.array([r for r in cand[order[:top_k]].tolist() if r not in expanded], np.int64)
            if len(seeds) == 0:
                break
            expanded.update(seeds.tolist())
            nbrs = self._read_neighbours(ctr, seeds).ravel()
            new = np.array(sorted(set(nbrs[nbrs >= 0].tolist()) - seen), np.int64)
            if len(new) == 0:
                break
            seen.update(new.tolist())
            kth = scores[order[min(top_k, len(order)) - 1]]
            new = new[int8_scores(new) >= kth - EXPAND_INT8_MARGIN]
            if len(new):
                cand = np.concatenate([cand, new])
                scores = np.concatenate([scores, exact_scores(new)])
                order = np.lexsort((cand, -scores))
        best = order[:top_k]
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

    def _cal_score(self, vec1, vec2):
        dot_product = np.dot(vec1, vec2)
        norm_vec1 = np.linalg.norm(vec1)
        norm_vec2 = np.linalg.norm(vec2)
        return dot_product / (norm_vec1 * norm_vec2)


C = 100
FLOAT32_VECTOR_BYTES = 256


def total_cost(bytes_read: int, dist_bytes: int) -> float:
    return bytes_read + C * dist_bytes / FLOAT32_VECTOR_BYTES


def recall_at_k(results: List[List[int]], truth: List[List[int]]) -> float:
    hits = [len(set(r) & set(t)) / len(t) for r, t in zip(results, truth)]
    return float(np.mean(hits))


if __name__ == "__main__":
    # self-test on 10,000 random unit vectors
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

    for knob in (6, 12, 18, 26, 42, 56, 76):
        t0 = time.time()
        res, b, d = db.retrieve(Q, knob, 10)
        print(f"knob={knob:<4d} recall={recall_at_k(res, truth):.3f}  bytes_read={b:,}  "
              f"dist_bytes={d:,}  cost={total_cost(b, d):,.0f}  ({time.time()-t0:.2f}s)")
    os.remove(demo_path)
    shutil.rmtree(db.index_path)
