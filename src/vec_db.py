"""On-disk HNSW-L2 Graph with Hadamard 4-bit Scalar Quantization, int8 rerank, and 32-neighbour expansion.

A query (beam_width is the knob, i.e. layer-0 HNSW beam size L):
  1. transform query q with the fixed 64x64 Walsh-Hadamard butterfly (pure arithmetic, no disk read)
  2. read graph_meta (entry_point, max_level, upper_stride) and rows_sq4_scale
  3. greedily descend HNSW upper layers (max_level .. 1), scoring neighbours on rows_sq4 (32 B/vec)
  4. run layer-0 HNSW beam search with width L = beam_width, scoring unvisited neighbours on rows_sq4
  5. re-rank top candidates with rows_int8 (64 B/vec) when beam > float32 rerank budget, then score
     the best candidates exactly in float32 from the database file
  6. when beam_width >= EXPAND_FROM_KNOB, expand the top_k exact winners through their stored
     32 exact nearest neighbours (row_neighbours), filtering by int8 margin and re-ranking in float32

Index files in <database_file_path>.graph.index/, raw binary:
    graph_meta          int64   (3,)         [entry_point, max_level, upper_stride]
    graph_offsets       int64   (N + 1,)     CSR offsets into graph_nbrs for layer 0
    graph_nbrs          int32   (E0,)        flat layer-0 neighbour IDs
    upper_pos           int32   (N,)         -1 if layer-0 only, else row index 0..U-1
    upper_offsets       int64   (U*S + 1,)   CSR offsets for upper layers
    upper_nbrs          int32   (EU,)        flat upper-layer neighbour IDs
    rows_sq4            uint8   (N, 32)      packed 4-bit Hadamard-rotated scalar-quantized vectors
    rows_sq4_scale      float32 (2, 64)      [lo, step] for rows_sq4
    rows_int8           uint8   (N, 64)      round((x - lo) / step), the whole database
    rows_int8_scale     float32 (2, 64)      [lo, step] for rows_int8
    row_neighbours_<p>  int32   (N, 32)      32 nearest neighbours per row (-1 if fewer), split at 10M

Bytes per comparison (every byte of these files read by a query is also counted in dist_bytes):
    rows_sq4_scale      512 once per query (lo, step)
    rows_sq4            32 per candidate scored in SQ4
    rows_int8_scale     512 once per query when int8 scoring is used (lo, step)
    rows_int8           64 per candidate scored in int8
    database row        256 per candidate scored exactly in float32
Graph metadata, offsets, upper_pos, neighbour IDs, and row_neighbours IDs are read (bytes_read)
but never compared (dist_bytes += 0).
"""

import heapq
import math
import os
from typing import Annotated, List, Tuple

import numpy as np

DIMENSION = 64
FLOAT32_ELEMENT_SIZE = np.dtype(np.float32).itemsize
ROW_BYTES = DIMENSION * FLOAT32_ELEMENT_SIZE
SQ4_BYTES = DIMENSION // 2

# Build settings (used by pure-NumPy _build_index on small/new databases)
HNSW_M = 16
HNSW_DEG0 = 2 * HNSW_M
HNSW_EFC = 128
NEIGHBOURS = 32
NEIGHBOUR_FILE_ROWS = 10_000_000
ROWS_PER_PASS = 2_000_000

# Retrieval settings
EXPAND_FROM_KNOB = 135
EXPAND_FULL_FROM_KNOB = 420
EXPAND_INT8_MARGIN = 0.006


class _Counters:
    def __init__(self):
        self.bytes_read = 0
        self.dist_bytes = 0


def _fwht_64(x: np.ndarray) -> np.ndarray:
    """Orthonormal 64-point Walsh-Hadamard transform (exact butterfly, zero stored weights)."""
    v = np.asarray(x, dtype=np.float64).copy()
    h = 1
    while h < DIMENSION:
        v = v.reshape(-1, 2 * h)
        a = v[:, :h].copy()
        b = v[:, h:]
        v[:, :h] = a + b
        v[:, h:] = a - b
        h *= 2
    return v.reshape(DIMENSION) / 8.0


def _fwht_64_batch(X: np.ndarray) -> np.ndarray:
    """Batch orthonormal 64-point Walsh-Hadamard transform on (n, 64)."""
    v = np.asarray(X, dtype=np.float32).copy()
    n = v.shape[0]
    h = 1
    while h < DIMENSION:
        v = v.reshape(n, -1, 2 * h)
        a = v[:, :, :h].copy()
        b = v[:, :, h:]
        v[:, :, :h] = a + b
        v[:, :, h:] = a - b
        h *= 2
    return (v.reshape(n, DIMENSION) / 8.0).astype(np.float32)


def _scale_u8(lo, hi):
    lo = np.asarray(lo, np.float32)
    step = (np.asarray(hi, np.float32) - lo) / 255.0
    return np.stack([lo, np.where(step > 0, step, 1.0)]).astype(np.float32)


def _write_rows_int8(out_dir, db):
    n = len(db)
    lo = np.full(DIMENSION, np.inf, np.float32)
    hi = np.full(DIMENSION, -np.inf, np.float32)
    for a in range(0, n, ROWS_PER_PASS):
        x = np.asarray(db[a:min(n, a + ROWS_PER_PASS)], np.float32)
        lo, hi = np.minimum(lo, x.min(0)), np.maximum(hi, x.max(0))
    scale = _scale_u8(lo, hi)
    with open(os.path.join(out_dir, "rows_int8"), "wb") as f:
        for a in range(0, n, ROWS_PER_PASS):
            x = np.asarray(db[a:min(n, a + ROWS_PER_PASS)], np.float64)
            np.rint((x - scale[0]) / scale[1]).clip(0, 255).astype(np.uint8).tofile(f)
    scale.tofile(os.path.join(out_dir, "rows_int8_scale"))


def _write_rows_sq4(out_dir, db):
    n = len(db)
    step_idx = max(1, n // 400_000)
    sample = _fwht_64_batch(np.asarray(db[:n:step_idx], np.float32))
    lo = np.percentile(sample, 0.05, axis=0).astype(np.float32)
    hi = np.percentile(sample, 99.95, axis=0).astype(np.float32)
    step = np.maximum((hi - lo) / 15.0, 1e-8).astype(np.float32)
    np.stack([lo, step], axis=0).astype(np.float32).tofile(os.path.join(out_dir, "rows_sq4_scale"))
    with open(os.path.join(out_dir, "rows_sq4"), "wb") as f:
        for a in range(0, n, ROWS_PER_PASS):
            rot = _fwht_64_batch(np.asarray(db[a:min(n, a + ROWS_PER_PASS)], np.float32))
            q = np.clip(np.rint((rot - lo) / step), 0, 15).astype(np.uint8)
            (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8).tofile(f)


def _hnsw_select_neighbors(db_x, u_vec, cand_ids, max_deg):
    """Heuristic L2 diversity pruning for HNSW edges on unit-normalized vectors."""
    if not cand_ids:
        return []
    c_arr = np.asarray(cand_ids, dtype=np.int64)
    c_vecs = db_x[c_arr]
    # On unit vectors: ||u - c||^2 = 2 - 2 * <u, c>
    d2_u = 2.0 - 2.0 * (c_vecs @ u_vec)
    order = np.argsort(d2_u)
    sel = []
    sel_vecs = []
    for idx in order:
        cid = int(c_arr[idx])
        v = c_vecs[idx]
        d_uc = float(d2_u[idx])
        ok = True
        for sv in sel_vecs:
            if 2.0 - 2.0 * float(np.dot(sv, v)) < d_uc:
                ok = False
                break
        if ok:
            sel.append(cid)
            sel_vecs.append(v)
            if len(sel) >= max_deg:
                break
    return sel


def _build_hnsw_pure_python(out_dir, db):
    """Pure-NumPy HNSW-L2 builder (used for self-tests or small/new DBs)."""
    n = len(db)
    db_x = np.asarray(db, dtype=np.float32)
    rng = np.random.default_rng(0)
    m_l = 1.0 / math.log(HNSW_M)
    levels = [min(8, int(-math.log(max(rng.random(), 1e-12)) * m_l)) for _ in range(n)]
    max_lvl = max(levels) if n > 0 else 0
    adj = [[[] for _ in range(levels[u] + 1)] for u in range(n)]
    ep = 0

    def search_layer(q_vec, entry_id, ef, lvl):
        visited = {entry_id}
        s0 = float(np.dot(db_x[entry_id], q_vec))
        cand = [(-s0, entry_id)]
        top = [(s0, entry_id)]
        while cand:
            neg_s, u = heapq.heappop(cand)
            if len(top) >= ef and -neg_s < top[0][0]:
                break
            for nb in adj[u][lvl]:
                if nb not in visited:
                    visited.add(nb)
                    sn = float(np.dot(db_x[nb], q_vec))
                    if len(top) < ef or sn > top[0][0]:
                        heapq.heappush(cand, (-sn, nb))
                        if len(top) < ef:
                            heapq.heappush(top, (sn, nb))
                        else:
                            heapq.heapreplace(top, (sn, nb))
        top.sort(reverse=True)
        return [u for _, u in top]

    for u in range(1, n):
        u_vec = db_x[u]
        lu = levels[u]
        curr = ep
        curr_sim = float(np.dot(db_x[curr], u_vec))
        for lvl in range(levels[ep], lu, -1):
            changed = True
            while changed:
                changed = False
                for nb in adj[curr][lvl]:
                    sn = float(np.dot(db_x[nb], u_vec))
                    if sn > curr_sim:
                        curr_sim = sn
                        curr = nb
                        changed = True
        for lvl in range(min(lu, levels[ep]), -1, -1):
            max_d = HNSW_DEG0 if lvl == 0 else HNSW_M
            cands = search_layer(u_vec, curr, HNSW_EFC, lvl)
            sel = _hnsw_select_neighbors(db_x, u_vec, cands, max_d)
            adj[u][lvl] = sel
            for v in sel:
                adj[v][lvl].append(u)
                if len(adj[v][lvl]) > max_d:
                    adj[v][lvl] = _hnsw_select_neighbors(db_x, db_x[v], adj[v][lvl], max_d)
            if cands:
                curr = cands[0]
        if lu > levels[ep]:
            ep = u

    max_lvl = levels[ep]
    # Write layer-0 CSR
    l0_offs = np.zeros(n + 1, np.int64)
    l0_list = []
    for u in range(n):
        row = np.asarray(adj[u][0], np.int32)
        l0_list.append(row)
        l0_offs[u + 1] = l0_offs[u] + len(row)
    l0_offs.tofile(os.path.join(out_dir, "graph_offsets"))
    (np.concatenate(l0_list) if l0_list else np.empty(0, np.int32)).tofile(os.path.join(out_dir, "graph_nbrs"))

    # Write upper layers
    upper_nodes = [u for u in range(n) if levels[u] >= 1]
    upper_pos = np.full(n, -1, np.int32)
    for pos, u in enumerate(upper_nodes):
        upper_pos[u] = pos
    upper_pos.tofile(os.path.join(out_dir, "upper_pos"))

    stride = max(1, max_lvl)
    up_offs = np.zeros(len(upper_nodes) * stride + 1, np.int64)
    up_list = []
    ptr = 0
    total_u = 0
    for u in upper_nodes:
        for l in range(1, stride + 1):
            if l <= levels[u]:
                row = np.asarray(adj[u][l], np.int32)
                up_list.append(row)
                total_u += len(row)
            ptr += 1
            up_offs[ptr] = total_u
    up_offs.tofile(os.path.join(out_dir, "upper_offsets"))
    (np.concatenate(up_list) if up_list else np.empty(0, np.int32)).tofile(os.path.join(out_dir, "upper_nbrs"))
    np.array([ep, max_lvl, stride], dtype=np.int64).tofile(os.path.join(out_dir, "graph_meta"))

    # Write exact top-32 neighbours per row (from layer-0 + 2-hop candidates on small DBs)
    for p, start in enumerate(range(0, n, NEIGHBOUR_FILE_ROWS)):
        stop = min(n, start + NEIGHBOUR_FILE_ROWS)
        out_n = np.full((stop - start, NEIGHBOURS), -1, np.int32)
        for i, u in enumerate(range(start, stop)):
            cand = set(adj[u][0])
            for nb in adj[u][0]:
                cand.update(adj[nb][0])
            cand.discard(u)
            if cand:
                c_arr = np.array(sorted(cand), np.int64)
                sims = db_x[c_arr] @ db_x[u]
                k = min(NEIGHBOURS, len(c_arr))
                top = np.argsort(-sims)[:k]
                out_n[i, :k] = c_arr[top].astype(np.int32)
        out_n.tofile(os.path.join(out_dir, f"row_neighbours_{p}"))


class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        # Only store paths in __init__ (no file reads, no caches).
        self.db_path = database_file_path
        self.index_path = index_file_path or (database_file_path + ".graph.index")
        if new_db and not os.path.exists(os.path.join(self.index_path, "graph_meta")):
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
        num_records = self._get_num_records()
        vectors = np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(num_records, DIMENSION))
        return np.array(vectors)

    def _file(self, name: str) -> str:
        return os.path.join(self.index_path, name)

    def _build_index(self):
        n = self._get_num_records()
        db = np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(n, DIMENSION))
        os.makedirs(self.index_path, exist_ok=True)
        _write_rows_sq4(self.index_path, db)
        _write_rows_int8(self.index_path, db)
        _build_hnsw_pure_python(self.index_path, db)

    @staticmethod
    def _read(ctr: _Counters, path: str, dtype, row_len: int = 1, rows=None, f=None) -> np.ndarray:
        """All retrieval reads, counted. Accepts either a slice (start, stop) or row indices."""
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

        def _do_read(fp):
            done = 0
            for start, count in zip(starts, counts):
                part = buf[done:done + count * row_bytes]
                if hasattr(os, "preadv"):
                    got = os.preadv(fp.fileno(), [part], start * row_bytes)
                else:
                    fp.seek(start * row_bytes)
                    got = fp.readinto(part)
                if got != part.nbytes:
                    raise IOError(f"{path} is too short")
                done += part.nbytes

        if f is not None:
            _do_read(f)
        else:
            with open(path, "rb", buffering=0) as fp:
                _do_read(fp)

        if order is not None:
            unsorted = np.empty_like(out)
            unsorted[order] = out
            out = unsorted
        ctr.bytes_read += out.nbytes
        return out

    def retrieve_one(self, query: Annotated[np.ndarray, (DIMENSION,)],
                     beam_width: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        """beam_width is the knob (layer-0 HNSW beam size L). Returns (ids, bytes_read, dist_bytes)."""
        query = np.asarray(query, dtype=np.float32)
        if query.size != DIMENSION:
            raise ValueError(f"retrieve_one takes ONE query of {DIMENSION} values, got shape {query.shape}")
        q = query.reshape(-1).astype(np.float64)
        q /= np.linalg.norm(q)
        q_rot = _fwht_64(q)
        L = max(1, int(beam_width))
        ctr = _Counters()

        # Open files locally for the duration of this single query only (no caching on self).
        open_files = {}
        try:
            def fp(path):
                h = open_files.get(path)
                if h is None:
                    h = open(path, "rb", buffering=0)
                    open_files[path] = h
                return h

            def read(path, dtype, row_len=1, rows=None):
                return self._read(ctr, path, dtype, row_len, rows, f=fp(path))

            p_meta = self._file("graph_meta")
            p_sq4_sc = self._file("rows_sq4_scale")
            p_sq4 = self._file("rows_sq4")
            p_up_pos = self._file("upper_pos")
            p_up_off = self._file("upper_offsets")
            p_up_nbr = self._file("upper_nbrs")
            p_l0_off = self._file("graph_offsets")
            p_l0_nbr = self._file("graph_nbrs")
            p_i8_sc = self._file("rows_int8_scale")
            p_i8 = self._file("rows_int8")

            ep, max_lvl, stride = read(p_meta, np.int64, 1, (0, 3)).ravel().tolist()
            sq4_lo, sq4_step = read(p_sq4_sc, np.float32, DIMENSION, (0, 2)).astype(np.float64)
            ctr.dist_bytes += 2 * ROW_BYTES
            w_even = q_rot[0::2] * sq4_step[0::2]
            w_odd = q_rot[1::2] * sq4_step[1::2]
            sq4_bias = float(q_rot @ sq4_lo)

            def score_sq4(ids):
                raw = read(p_sq4, np.uint8, SQ4_BYTES, ids)
                ctr.dist_bytes += len(ids) * SQ4_BYTES
                low = (raw & 0x0F).astype(np.float64)
                high = (raw >> 4).astype(np.float64)
                return low @ w_even + high @ w_odd + sq4_bias

            def get_upper_nbrs(u, lvl):
                pos = int(read(p_up_pos, np.int32, 1, [u]).ravel()[0])
                if pos < 0:
                    return []
                idx = pos * stride + (lvl - 1)
                a, b = read(p_up_off, np.int64, 1, (idx, idx + 2)).ravel().tolist()
                if b <= a:
                    return []
                return read(p_up_nbr, np.int32, 1, (a, b)).ravel().tolist()

            def get_l0_nbrs(u):
                a, b = read(p_l0_off, np.int64, 1, (u, u + 2)).ravel().tolist()
                if b <= a:
                    return []
                return read(p_l0_nbr, np.int32, 1, (a, b)).ravel().tolist()

            # Upper-layer greedy descent
            curr = ep
            curr_sim = float(score_sq4([curr])[0])
            for lvl in range(max_lvl, 0, -1):
                changed = True
                while changed:
                    changed = False
                    ns = get_upper_nbrs(curr, lvl)
                    if ns:
                        sims = score_sq4(ns)
                        bi = int(np.argmax(sims))
                        if float(sims[bi]) > curr_sim:
                            curr_sim = float(sims[bi])
                            curr = ns[bi]
                            changed = True

            # Layer-0 beam search
            visited = {curr}
            cand_heap = [(-curr_sim, curr)]
            top_heap = [(curr_sim, curr)]
            while cand_heap:
                neg_s, nxt = heapq.heappop(cand_heap)
                if len(top_heap) >= L and -neg_s < top_heap[0][0]:
                    break
                ns = get_l0_nbrs(nxt)
                new_ids = [x for x in ns if x not in visited]
                if new_ids:
                    visited.update(new_ids)
                    sims = score_sq4(new_ids)
                    thresh = top_heap[0][0] if len(top_heap) >= L else -1e18
                    for x, s in zip(new_ids, sims):
                        sf = float(s)
                        if len(top_heap) < L or sf > thresh:
                            heapq.heappush(cand_heap, (-sf, x))
                            if len(top_heap) < L:
                                heapq.heappush(top_heap, (sf, x))
                            else:
                                heapq.heapreplace(top_heap, (sf, x))
                            thresh = top_heap[0][0]

            top_heap.sort(reverse=True)
            beam_ids = [u for _, u in top_heap]

            i8_scale = None

            def score_i8(ids):
                nonlocal i8_scale
                if i8_scale is None:
                    i8_scale = read(p_i8_sc, np.float32, DIMENSION, (0, 2)).astype(np.float64)
                    ctr.dist_bytes += 2 * ROW_BYTES
                raw = read(p_i8, np.uint8, DIMENSION, ids)
                ctr.dist_bytes += len(ids) * DIMENSION
                return raw.astype(np.float64) @ (q * i8_scale[1]) + float(q @ i8_scale[0])

            def score_f32(ids):
                raw = read(self.db_path, np.float32, DIMENSION, ids)
                ctr.dist_bytes += len(ids) * ROW_BYTES
                return raw.astype(np.float64) @ q

            k_f32 = min(len(beam_ids), max(22, min(95, 18 + L // 35)))
            if len(beam_ids) <= k_f32 + 12:
                cand = np.array(beam_ids, dtype=np.int64)
            else:
                frac = 0.52 if L >= 1000 else 0.38
                k_i8 = min(len(beam_ids), max(k_f32 + 10, int(frac * L)))
                sub_ids = beam_ids[:k_i8]
                i8_sims = score_i8(sub_ids)
                top_idx = np.argpartition(-i8_sims, k_f32 - 1)[:k_f32]
                cand = np.array([sub_ids[i] for i in top_idx], dtype=np.int64)

            scores = score_f32(cand)
            order = np.lexsort((cand, -scores))

            if L >= EXPAND_FROM_KNOB:
                max_rounds = 10 if L >= EXPAND_FULL_FROM_KNOB else 2
                expanded = set()
                seen = set(cand.tolist())
                for _ in range(max_rounds):
                    seeds = [int(r) for r in cand[order[:top_k]] if int(r) not in expanded]
                    if not seeds:
                        break
                    expanded.update(seeds)
                    new_set = set()
                    r_arr = np.asarray(seeds, dtype=np.int64)
                    parts = r_arr // NEIGHBOUR_FILE_ROWS
                    for p in np.unique(parts).tolist():
                        sel = r_arr[parts == p] - p * NEIGHBOUR_FILE_ROWS
                        nbrs = read(self._file(f"row_neighbours_{p}"), np.int32, NEIGHBOURS, sel)
                        for x in nbrs.ravel():
                            xi = int(x)
                            if xi >= 0 and xi not in seen:
                                new_set.add(xi)
                    if not new_set:
                        break
                    new_list = sorted(new_set)
                    seen.update(new_list)
                    kth = scores[order[min(top_k, len(order)) - 1]]
                    nsims = score_i8(new_list)
                    keep = [new_list[i] for i, s in enumerate(nsims) if s >= kth - EXPAND_INT8_MARGIN]
                    if keep:
                        cand = np.concatenate([cand, np.array(keep, dtype=np.int64)])
                        scores = np.concatenate([scores, score_f32(keep)])
                        order = np.lexsort((cand, -scores))

            best = order[:top_k]
            return [int(cand[i]) for i in best], int(ctr.bytes_read), int(ctr.dist_bytes)
        finally:
            for f in open_files.values():
                f.close()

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


C = 100
FLOAT32_VECTOR_BYTES = 256


def total_cost(bytes_read: int, dist_bytes: int) -> float:
    return bytes_read + C * dist_bytes / FLOAT32_VECTOR_BYTES


def recall_at_k(results: List[List[int]], truth: List[List[int]]) -> float:
    hits = [len(set(r) & set(t)) / len(t) for r, t in zip(results, truth)]
    return float(np.mean(hits))


if __name__ == "__main__":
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

    for knob in (20, 40, 80, 150, 300):
        t0 = time.time()
        res, b, d = db.retrieve(Q, knob, 10)
        print(f"knob={knob:<4d} recall={recall_at_k(res, truth):.3f}  bytes_read={b:,}  "
              f"dist_bytes={d:,}  cost={total_cost(b, d):,.0f}  ({time.time()-t0:.2f}s)")
    os.remove(demo_path)
    shutil.rmtree(db.index_path)
