"""
benchmark_quantization.py -- Benchmark Scalar Quantization (SQ8), Two-Stage Reranking,
and Direct Multi-Assignment (Multi-IVF).

Features:
1. Fast offline index converter: Converts existing unquantized 1-Level IVF (K=8192, K=16384)
   into SQ8 format in seconds without needing GPU training.
   - Vector quantization: float32 (256B) -> signed int8 (64B)
   - Optional Centroid quantization (--quant-centroids): float32 (256B) -> signed int8 (64B)
2. Direct Multi-Assignment Index Builder (--build-multi):
   - Loads centroids from K=8,192 (or K=16,384)
   - Uses data-driven boundary threshold (12% duplication, tau = 0.00681)
   - Assigns 5M vectors in safe 20k GPU batches, duplicating boundary vectors into Top-2 clusters
   - Writes directly to index_sq8_c8_multi_K{K}.bin (381 MB) in one fast ~45s pass
3. Query Evaluator with Two Search Modes (Zero-Cache, PER QUERY accounting):
   - Mode A: Pure SQ8 (Direct int8 scoring)
   - Mode B: SQ8 + Two-Stage Rerank (Top-M candidates refined using exact float32 vectors from DB_FILE)
"""

import os
import sys
import time
import json
import struct
import argparse
from typing import List, Tuple, Dict
import numpy as np
import torch

DIMENSION = 64
FLOAT32_SIZE = 4
ROW_BYTES = DIMENSION * FLOAT32_SIZE  # 256 bytes per raw vector
SQ8_ROW_BYTES = DIMENSION * 1         # 64 bytes per quantized int8 vector

DATA_DIR = "/home/omar/vector-db/src"
DB_FILE = os.path.join(DATA_DIR, "OpenSubtitles_en_20M_emb_64.dat")
TEST_FILE = os.path.join(DATA_DIR, "test_42_500_emb_64.dat")
GT_FILE = os.path.join(DATA_DIR, "ground_truth_500_top10.npy")
THRESHOLDS_FILE = os.path.join(DATA_DIR, "boundary_thresholds.json")


def get_num_records(filepath: str) -> int:
    return os.path.getsize(filepath) // ROW_BYTES


def run_kmeans_gpu(
    vectors: np.ndarray,
    num_clusters: int,
    num_iters: int = 15,
    batch_size: int = 50_000,
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[KMeans] Training {num_clusters} clusters on {len(vectors):,} vectors using {device}...")
    rng = np.random.default_rng(42)
    init_indices = rng.choice(len(vectors), size=num_clusters, replace=False)
    centroids = torch.tensor(vectors[init_indices], dtype=torch.float32, device=device)

    for it in range(num_iters):
        t_it = time.time()
        cluster_sums = torch.zeros((num_clusters, DIMENSION), dtype=torch.float32, device=device)
        cluster_counts = torch.zeros(num_clusters, dtype=torch.float32, device=device)
        for b_start in range(0, len(vectors), batch_size):
            b_end = min(b_start + batch_size, len(vectors))
            batch = torch.tensor(vectors[b_start:b_end], dtype=torch.float32, device=device)
            sim = torch.matmul(batch, centroids.T)
            assigned = torch.argmax(sim, dim=1)
            del sim
            cluster_sums.index_add_(0, assigned, batch)
            counts = torch.bincount(assigned, minlength=num_clusters).float()
            cluster_counts += counts

        mask = cluster_counts > 0
        centroids[mask] = cluster_sums[mask] / cluster_counts[mask].unsqueeze(1)
        norms = torch.norm(centroids, dim=1, keepdim=True).clamp(min=1e-9)
        centroids = centroids / norms
        print(f"  Iter {it+1}/{num_iters} took {time.time()-t_it:.2f}s")

    return centroids.cpu().numpy()


def load_or_compute_ground_truth(chunk_size: int = 50_000) -> np.ndarray:
    num_records = get_num_records(DB_FILE)
    gt_name = f"ground_truth_{num_records // 1_000_000}M_500_top10.npy"
    gt_path = os.path.join(DATA_DIR, gt_name)
    if os.path.exists(gt_path):
        print(f"[GroundTruth] Found cached ground truth at {gt_path}")
        return np.load(gt_path)

    # Check fallback GT_FILE if it matches database row count
    if os.path.exists(GT_FILE):
        cached_gt = np.load(GT_FILE)
        if cached_gt.max() < num_records and (num_records == 5_000_000 or num_records < 6_000_000):
            print(f"[GroundTruth] Using existing {GT_FILE}")
            return cached_gt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[GroundTruth] Computing brute-force Top-10 ground truth for 500 test queries on {num_records:,} vectors using GPU ({device})...")
    queries_np = np.memmap(TEST_FILE, dtype=np.float32, mode="r", shape=(500, DIMENSION))
    queries_t = torch.tensor(queries_np, dtype=torch.float32, device=device)  # (500, 64)

    best_scores = torch.full((500, 10), -float("inf"), dtype=torch.float32, device=device)
    best_ids = torch.full((500, 10), -1, dtype=torch.long, device=device)

    t0 = time.time()
    for chunk_start in range(0, num_records, chunk_size):
        chunk_end = min(chunk_start + chunk_size, num_records)
        n = chunk_end - chunk_start
        rows_np = np.memmap(DB_FILE, dtype=np.float32, mode="r", offset=chunk_start * ROW_BYTES, shape=(n, DIMENSION))
        rows_t = torch.tensor(rows_np, dtype=torch.float32, device=device)

        # Batch dot product: (500, 64) x (64, n) -> (500, n)
        scores = torch.matmul(queries_t, rows_t.T)
        del rows_t

        k_chunk = min(10, n)
        chunk_top_scores, chunk_top_idx = torch.topk(scores, k=k_chunk, dim=1, largest=True)
        del scores

        chunk_top_ids = chunk_start + chunk_top_idx.long()

        # Merge with running top-10
        merged_scores = torch.cat([best_scores, chunk_top_scores], dim=1)
        merged_ids = torch.cat([best_ids, chunk_top_ids], dim=1)

        best_scores, select_idx = torch.topk(merged_scores, k=10, dim=1, largest=True)
        best_ids = torch.gather(merged_ids, 1, select_idx)

        if (chunk_start // chunk_size) % 40 == 0 and chunk_start > 0:
            pct = (chunk_end / num_records) * 100.0
            print(f"  Processed {chunk_end:,}/{num_records:,} vectors ({pct:.1f}%) in {time.time()-t0:.1f}s...")

    print(f"[GroundTruth] Completed in {time.time()-t0:.1f}s! Saving to {gt_path}...")
    result_np = best_ids.cpu().numpy()
    np.save(gt_path, result_np)
    return result_np


# ----------------------------------------------------------------------
# 1A. Fast Index Converter: Float32 IVF -> SQ8 IVF
# ----------------------------------------------------------------------
def convert_ivf_to_sq8(input_index_path: str, output_sq8_path: str, quantize_centroids: bool = False) -> str:
    """
    Reads an existing unquantized 1-Level IVF index and converts all cluster
    vectors from 256-byte float32 to 64-byte signed int8.
    If quantize_centroids is True, centroids are also quantized to signed int8.
    """
    if os.path.exists(output_sq8_path):
        print(f"[SQ8 Convert] Output index already exists at {output_sq8_path}")
        return output_sq8_path

    if not os.path.exists(input_index_path):
        raise FileNotFoundError(f"Input index not found at {input_index_path}")

    t0 = time.time()
    mode_str = "int8 vectors + int8 centroids" if quantize_centroids else "int8 vectors + float32 centroids"
    print(f"\n[SQ8 Convert] Converting {os.path.basename(input_index_path)} -> {os.path.basename(output_sq8_path)} ({mode_str})...")

    with open(input_index_path, "rb") as fin:
        # 1. Read Header
        k_bytes = fin.read(4)
        K = struct.unpack("<i", k_bytes)[0]

        centroids_bytes = fin.read(K * DIMENSION * FLOAT32_SIZE)
        centroids = np.frombuffer(centroids_bytes, dtype=np.float32).reshape(K, DIMENSION)

        offsets_bytes = fin.read(K * 8)
        in_offsets = np.frombuffer(offsets_bytes, dtype=np.uint64)

        counts_bytes = fin.read(K * 4)
        counts = np.frombuffer(counts_bytes, dtype=np.uint32)

        # 2. Prepare new SQ8 header
        c_entry_size = SQ8_ROW_BYTES if quantize_centroids else (DIMENSION * FLOAT32_SIZE)
        header_size = 4 + (K * c_entry_size) + (K * 8) + (K * 4)
        new_offsets = np.zeros(K, dtype=np.uint64)
        current_offset = header_size

        for c_id in range(K):
            cnt = int(counts[c_id])
            new_offsets[c_id] = current_offset
            current_offset += cnt * (4 + SQ8_ROW_BYTES)

        # 3. Stream clusters, quantize, and write to new file
        with open(output_sq8_path, "wb") as fout:
            k_val = -K if quantize_centroids else K
            fout.write(struct.pack("<i", k_val))

            if quantize_centroids:
                centroids_int8 = np.clip(np.round(centroids * 127.0), -127, 127).astype(np.int8)
                fout.write(centroids_int8.tobytes())
            else:
                fout.write(centroids.tobytes())

            fout.write(new_offsets.tobytes())
            fout.write(counts.tobytes())

            total_vectors_quantized = 0
            for c_id in range(K):
                cnt = int(counts[c_id])
                if cnt == 0:
                    continue

                fin.seek(int(in_offsets[c_id]))
                id_bytes = fin.read(cnt * 4)
                vec_bytes = fin.read(cnt * ROW_BYTES)

                vecs_f32 = np.frombuffer(vec_bytes, dtype=np.float32).reshape(cnt, DIMENSION)
                vecs_int8 = np.clip(np.round(vecs_f32 * 127.0), -127, 127).astype(np.int8)

                fout.write(id_bytes)
                fout.write(vecs_int8.tobytes())
                total_vectors_quantized += cnt

    in_size_mb = os.path.getsize(input_index_path) / (1024**2)
    out_size_mb = os.path.getsize(output_sq8_path) / (1024**2)
    saved_pct = (1.0 - out_size_mb / in_size_mb) * 100.0

    print(f"[SQ8 Convert] Done in {time.time()-t0:.2f}s!")
    print(f"  Input size:  {in_size_mb:,.1f} MB")
    print(f"  Output size: {out_size_mb:,.1f} MB (Reduced by {saved_pct:.1f}%)")
    return output_sq8_path


# ----------------------------------------------------------------------
# 1B. Direct Single-Assignment SQ8+c8 Index Builder (No Float32 Index Needed)
# ----------------------------------------------------------------------
def build_direct_sq8_single_index(
    K: int = 16384,
    sample_size: int = 200_000,
    output_path: str = None,
) -> str:
    """
    Builds a direct Single-Assignment SQ8 index with quantized (c8) centroids:
    1. Trains K centroids directly on GPU from a random sample of DB_FILE.
    2. Streams all vectors from DB_FILE in safe batches of 20,000 on GPU.
    3. Finds top-1 centroid per vector (single assignment).
    4. Writes index_sq8_c8_K{K}.bin in int8 format directly (~1.36 GB for 20M).
    """
    if output_path is None:
        output_path = os.path.join(DATA_DIR, f"index_sq8_c8_K{K}.bin")

    if os.path.exists(output_path):
        print(f"[SQ8 Direct] Index already exists at {output_path}")
        return output_path

    num_records = get_num_records(DB_FILE)
    print(f"\n[SQ8 Direct] Building direct SQ8+c8 index for K={K} on {num_records:,} vectors...")
    t0 = time.time()

    # 1. Train centroids directly from DB_FILE sample
    actual_sample = min(sample_size, num_records)
    print(f"[SQ8 Direct] Sampling {actual_sample:,} vectors for KMeans training...")
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(num_records, size=actual_sample, replace=False)
    db_mm = np.memmap(DB_FILE, dtype=np.float32, mode="r", shape=(num_records, DIMENSION))
    sample_vectors = np.array(db_mm[sample_indices])

    centroids = run_kmeans_gpu(sample_vectors, num_clusters=K, num_iters=15)
    del sample_vectors

    # 2. Assign vectors in GPU batches
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SQ8 Direct] Assigning {num_records:,} vectors using GPU ({device})...")
    c_tensor = torch.tensor(centroids, dtype=torch.float32, device=device)

    cluster_ids = [[] for _ in range(K)]
    batch_size = 20_000  # Safe GPU batch size for 4GB VRAM

    for b_start in range(0, num_records, batch_size):
        b_end = min(b_start + batch_size, num_records)
        batch_np = db_mm[b_start:b_end]
        batch_t = torch.tensor(batch_np, dtype=torch.float32, device=device)

        sim = torch.matmul(batch_t, c_tensor.T)
        assigned = torch.argmax(sim, dim=1).cpu().numpy()
        del sim, batch_t

        for i, c_id in enumerate(assigned):
            cluster_ids[c_id].append(b_start + i)

        if (b_start // batch_size) % 100 == 0 and b_start > 0:
            pct = (b_end / num_records) * 100.0
            print(f"  Assigned {b_end:,}/{num_records:,} vectors ({pct:.1f}%) in {time.time()-t0:.1f}s...")

    print(f"[SQ8 Direct] Assignment complete in {time.time()-t0:.1f}s!")

    # 3. Offsets and counts
    header_size = 4 + (K * SQ8_ROW_BYTES) + (K * 8) + (K * 4)
    offsets = np.zeros(K, dtype=np.uint64)
    counts = np.zeros(K, dtype=np.uint32)
    current_offset = header_size

    for c_id in range(K):
        cnt = len(cluster_ids[c_id])
        counts[c_id] = cnt
        offsets[c_id] = current_offset
        current_offset += cnt * (4 + SQ8_ROW_BYTES)

    # 4. Write quantized index directly
    print(f"[SQ8 Direct] Writing quantized index to {output_path}...")
    centroids_int8 = np.clip(np.round(centroids * 127.0), -127, 127).astype(np.int8)

    with open(output_path, "wb") as fout:
        fout.write(struct.pack("<i", -K))
        fout.write(centroids_int8.tobytes())
        fout.write(offsets.tobytes())
        fout.write(counts.tobytes())

        for c_id in range(K):
            ids = np.array(cluster_ids[c_id], dtype=np.int32)
            cnt = len(ids)
            if cnt == 0:
                continue

            vecs_f32 = db_mm[ids]
            vecs_int8 = np.clip(np.round(vecs_f32 * 127.0), -127, 127).astype(np.int8)
            fout.write(ids.tobytes())
            fout.write(vecs_int8.tobytes())

    out_mb = os.path.getsize(output_path) / (1024**2)
    print(f"[SQ8 Direct] Built successfully! File size: {out_mb:.1f} MB (Total time: {time.time()-t0:.1f}s)")
    return output_path


# ----------------------------------------------------------------------
# 1C. Direct Quantized Multi-Assignment Index Builder
# ----------------------------------------------------------------------
def build_direct_sq8_multi_index(
    K: int = 8192,
    threshold: float = None,
    output_path: str = None,
) -> str:
    """
    Builds a direct Multi-Assignment SQ8 index with quantized (c8) centroids:
    1. Loads trained centroids from index_1level_K{K}.bin.
    2. Streams 5M vectors from DB_FILE in safe batches of 20,000 on GPU.
    3. Finds top-2 centroids per vector. Assigns to cluster 1, and if (s1 - s2) <= threshold,
       also duplicates into cluster 2.
    4. Writes index_sq8_c8_multi_K{K}.bin in int8 format directly (~380 MB).
    """
    if output_path is None:
        output_path = os.path.join(DATA_DIR, f"index_sq8_c8_multi_K{K}.bin")

    if os.path.exists(output_path):
        print(f"[SQ8 Multi] Multi-assignment index already exists at {output_path}")
        return output_path

    # Determine threshold
    if threshold is None:
        if os.path.exists(THRESHOLDS_FILE):
            with open(THRESHOLDS_FILE, "r") as f:
                t_data = json.load(f)
                threshold = float(t_data.get("recommended_threshold_12pct", 0.006806))
        else:
            threshold = 0.006806
    print(f"[SQ8 Multi] Building Multi-Assignment SQ8 index for K={K} (threshold = {threshold:.6f})...")

    # Load centroids from existing K index
    centroids_src = os.path.join(DATA_DIR, f"index_1level_K{K}.bin")
    if not os.path.exists(centroids_src):
        raise FileNotFoundError(f"Centroids source index not found at {centroids_src}")

    with open(centroids_src, "rb") as f:
        _ = f.read(4)
        c_bytes = f.read(K * DIMENSION * FLOAT32_SIZE)
        centroids = np.frombuffer(c_bytes, dtype=np.float32).reshape(K, DIMENSION)

    num_records = get_num_records(DB_FILE)
    db_mm = np.memmap(DB_FILE, dtype=np.float32, mode="r", shape=(num_records, DIMENSION))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SQ8 Multi] Assigning {num_records:,} vectors using GPU ({device})...")
    c_tensor = torch.tensor(centroids, dtype=torch.float32, device=device)

    cluster_ids = [[] for _ in range(K)]
    batch_size = 40_000
    total_entries = 0
    duplicated_count = 0
    t0 = time.time()

    for b_start in range(0, num_records, batch_size):
        b_end = min(b_start + batch_size, num_records)
        batch_np = db_mm[b_start:b_end]
        batch_t = torch.tensor(batch_np, dtype=torch.float32, device=device)

        sim = torch.matmul(batch_t, c_tensor.T)
        top2_sim, top2_idx = torch.topk(sim, k=2, dim=1)
        del sim

        t1 = top2_idx[:, 0].cpu().numpy()
        t2 = top2_idx[:, 1].cpu().numpy()
        gaps = (top2_sim[:, 0] - top2_sim[:, 1]).cpu().numpy()
        del top2_sim, top2_idx

        n_batch = b_end - b_start
        for i in range(n_batch):
            vid = b_start + i
            c1 = int(t1[i])
            cluster_ids[c1].append(vid)
            total_entries += 1

            if gaps[i] <= threshold:
                c2 = int(t2[i])
                cluster_ids[c2].append(vid)
                total_entries += 1
                duplicated_count += 1

        if (b_start // batch_size) % 50 == 0:
            pct = (b_end / num_records) * 100.0
            print(f"  Assigned {b_end:,}/{num_records:,} vectors ({pct:.1f}%) in {time.time()-t0:.1f}s...")

    dup_pct = (duplicated_count / num_records) * 100.0
    print(f"[SQ8 Multi] Assignment complete in {time.time()-t0:.1f}s!")
    print(f"  Total vector entries: {total_entries:,} (Base: {num_records:,}, Duplicated: {duplicated_count:,} [{dup_pct:.2f}%])")

    # Header calculations
    header_size = 4 + (K * SQ8_ROW_BYTES) + (K * 8) + (K * 4)
    offsets = np.zeros(K, dtype=np.uint64)
    counts = np.zeros(K, dtype=np.uint32)
    current_offset = header_size

    for c_id in range(K):
        cnt = len(cluster_ids[c_id])
        counts[c_id] = cnt
        offsets[c_id] = current_offset
        current_offset += cnt * (4 + SQ8_ROW_BYTES)

    print(f"[SQ8 Multi] Writing quantized index to {output_path}...")
    centroids_int8 = np.clip(np.round(centroids * 127.0), -127, 127).astype(np.int8)

    with open(output_path, "wb") as fout:
        # Header (negative K indicates int8 centroids)
        fout.write(struct.pack("<i", -K))
        fout.write(centroids_int8.tobytes())
        fout.write(offsets.tobytes())
        fout.write(counts.tobytes())

        # Clusters
        for c_id in range(K):
            ids = np.array(cluster_ids[c_id], dtype=np.int32)
            cnt = len(ids)
            if cnt == 0:
                continue

            vecs_f32 = db_mm[ids]
            vecs_int8 = np.clip(np.round(vecs_f32 * 127.0), -127, 127).astype(np.int8)
            fout.write(ids.tobytes())
            fout.write(vecs_int8.tobytes())

    out_mb = os.path.getsize(output_path) / (1024**2)
    print(f"[SQ8 Multi] Built successfully! File size: {out_mb:.1f} MB (Total time: {time.time()-t0:.1f}s)")
    return output_path


# ----------------------------------------------------------------------
# 2. SQ8 Query Evaluator (Zero-Cache, Pure SQ8 vs Two-Stage Rerank)
# ----------------------------------------------------------------------
class QueryEvaluatorSQ8:
    def __init__(self, index_file: str, db_file: str = DB_FILE):
        self.index_file = index_file
        self.db_file = db_file
        # Zero cache: no state retained across queries

    def retrieve_one(
        self,
        query: np.ndarray,
        W: int,
        rerank_m: int = 0,
        top_k: int = 10,
    ) -> Tuple[List[int], int, int]:
        """
        Executes search for a single query.
        Returns:
            result: list of top_k vector IDs
            bytes_read: total physical bytes read from disk
            dist_bytes: distance computation volume
        """
        q_f64 = np.asarray(query, dtype=np.float64).reshape(-1)
        q_f32 = np.asarray(query, dtype=np.float32).reshape(-1)
        bytes_read = 0
        dist_bytes = 0

        with open(self.index_file, "rb") as f:
            # 1. Read Header
            k_bytes = f.read(4)
            bytes_read += 4
            raw_k = struct.unpack("<i", k_bytes)[0]
            quantize_centroids = (raw_k < 0)
            K = abs(raw_k)

            if quantize_centroids:
                # Centroids stored as signed int8 (K * 64 bytes)
                c_bytes = f.read(K * SQ8_ROW_BYTES)
                bytes_read += len(c_bytes)
                centroids = np.frombuffer(c_bytes, dtype=np.int8).reshape(K, DIMENSION).astype(np.float32) * (1.0 / 127.0)
                # Score centroids (K int8 comparisons)
                c_scores = np.dot(centroids, q_f32)
                dist_bytes += K * SQ8_ROW_BYTES
            else:
                # Centroids stored as float32 (K * 256 bytes)
                c_bytes = f.read(K * DIMENSION * FLOAT32_SIZE)
                bytes_read += len(c_bytes)
                centroids = np.frombuffer(c_bytes, dtype=np.float32).reshape(K, DIMENSION).astype(np.float64)
                # Score centroids (K float32 comparisons)
                c_scores = np.dot(centroids, q_f64)
                dist_bytes += K * ROW_BYTES

            off_bytes = f.read(K * 8)
            bytes_read += len(off_bytes)
            offsets = np.frombuffer(off_bytes, dtype=np.uint64)

            cnt_bytes = f.read(K * 4)
            bytes_read += len(cnt_bytes)
            counts = np.frombuffer(cnt_bytes, dtype=np.uint32)

            # Select Top W clusters
            top_w_clusters = np.argsort(-c_scores)[:W]

            # 2. Read W Quantized Posting Lists
            cand_ids = []
            cand_vectors_int8 = []

            for c_id in top_w_clusters:
                cnt = int(counts[c_id])
                if cnt == 0:
                    continue
                off = int(offsets[c_id])
                f.seek(off)

                # Read IDs (4 bytes each)
                id_data = f.read(cnt * 4)
                bytes_read += len(id_data)
                ids = np.frombuffer(id_data, dtype=np.int32)

                # Read Quantized vectors (64 bytes each)
                vec_data = f.read(cnt * SQ8_ROW_BYTES)
                bytes_read += len(vec_data)
                vecs_int8 = np.frombuffer(vec_data, dtype=np.int8).reshape(cnt, DIMENSION)

                cand_ids.append(ids)
                cand_vectors_int8.append(vecs_int8)

        if not cand_ids:
            return [], bytes_read, dist_bytes

        all_cand_ids = np.concatenate(cand_ids)
        all_cand_vecs_int8 = np.concatenate(cand_vectors_int8)

        # De-duplicate candidate IDs if multi-assigned vectors were read from multiple clusters
        unique_ids, unique_indices = np.unique(all_cand_ids, return_index=True)
        unique_vecs_int8 = all_cand_vecs_int8[unique_indices]
        num_candidates = len(unique_ids)

        # 3. Approximate scoring in int8
        cand_vecs_f32 = unique_vecs_int8.astype(np.float32) * (1.0 / 127.0)
        approx_scores = np.dot(cand_vecs_f32, q_f32)
        dist_bytes += num_candidates * SQ8_ROW_BYTES

        # Mode A: Pure SQ8 (No reranking)
        if rerank_m <= 0:
            order = np.lexsort((unique_ids, -approx_scores))[:top_k]
            result = [int(unique_ids[i]) for i in order]
            return result, bytes_read, dist_bytes

        # Mode B: Two-Stage Search (Exact float32 Reranking of Top-M)
        M = min(rerank_m, num_candidates)
        top_m_indices = np.argsort(-approx_scores)[:M]
        top_m_ids = unique_ids[top_m_indices]

        # Read exact float32 vectors from raw DB_FILE for only these M candidates
        exact_vecs = np.zeros((M, DIMENSION), dtype=np.float32)
        with open(self.db_file, "rb") as db_f:
            for i, vid in enumerate(top_m_ids):
                db_f.seek(int(vid) * ROW_BYTES)
                raw_bytes = db_f.read(ROW_BYTES)
                bytes_read += len(raw_bytes)
                exact_vecs[i] = np.frombuffer(raw_bytes, dtype=np.float32)

        exact_scores = np.dot(exact_vecs.astype(np.float64), q_f64)
        dist_bytes += M * ROW_BYTES

        final_order = np.lexsort((top_m_ids, -exact_scores))[:top_k]
        result = [int(top_m_ids[i]) for i in final_order]
        return result, bytes_read, dist_bytes


# ----------------------------------------------------------------------
# 3. Evaluation Routine
# ----------------------------------------------------------------------
def evaluate_sq8_configuration(
    evaluator: QueryEvaluatorSQ8,
    params_list: List[Dict],
    method_name: str,
    ground_truth: np.ndarray,
    queries: np.ndarray,
) -> List[Dict]:
    results = []
    num_queries = len(queries)
    top_k = ground_truth.shape[1]

    print(f"\n--- Evaluating {method_name} ({len(params_list)} configurations) ---")

    for p in params_list:
        W = p["W"]
        rerank_m = p.get("rerank_m", 0)

        t0 = time.time()
        recalls = []
        bytes_read_list = []
        dist_bytes_list = []
        costs = []

        for q_idx in range(num_queries):
            q = queries[q_idx]
            gt = ground_truth[q_idx]

            res, b_read, d_bytes = evaluator.retrieve_one(q, W=W, rerank_m=rerank_m, top_k=top_k)

            hits = len(set(res).intersection(set(gt)))
            recalls.append(hits / top_k)

            cost = b_read + 100.0 * (d_bytes / 256.0)
            bytes_read_list.append(b_read)
            dist_bytes_list.append(d_bytes)
            costs.append(cost)

        avg_recall = float(np.mean(recalls))
        avg_bytes = float(np.mean(bytes_read_list))
        avg_dist = float(np.mean(dist_bytes_list))
        avg_cost = float(np.mean(costs))
        avg_latency_ms = (time.time() - t0) * 1000.0 / num_queries

        entry = {
            "name": method_name,
            "params": p,
            "recall": avg_recall,
            "bytes_read": avg_bytes,
            "dist_bytes": avg_dist,
            "cost": avg_cost,
            "latency_ms": avg_latency_ms,
        }
        results.append(entry)

        param_str = ", ".join(f"{k}={v}" for k, v in p.items())
        print(f"[{param_str:<26}] Recall: {avg_recall*100:5.2f}% | "
              f"Cost: {avg_cost/1024**2:6.2f} MB | "
              f"BytesRead: {avg_bytes/1024**2:5.2f} MB | "
              f"Time: {avg_latency_ms:5.1f} ms/q")

    return results


# ----------------------------------------------------------------------
# 4. Main CLI
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Benchmark Scalar Quantization (SQ8) & Reranking")
    parser.add_argument("--convert-only", action="store_true", help="Only convert K=8192 and K=16384 indices to SQ8 and exit")
    parser.add_argument("--build-direct", action="store_true", help="Build direct Single-Assignment SQ8+c8 index for K values and exit")
    parser.add_argument("--build-multi", action="store_true", help="Build direct Multi-Assignment SQ8 index (c8) for K values and exit")
    parser.add_argument("--multi", action="store_true", help="Benchmark Multi-Assignment SQ8 index (index_sq8_c8_multi_K{K}.bin)")
    parser.add_argument("--dup-threshold", type=float, default=None, help="Boundary gap threshold for Multi-Assignment (default from boundary_thresholds.json)")
    parser.add_argument("--ks", nargs="+", type=int, default=[8192, 16384], help="List of K values to benchmark")
    parser.add_argument("--rerank-m", type=int, default=50, help="Number of candidate vectors to exact-rerank from DB_FILE (default 50)")
    parser.add_argument("--quant-centroids", action="store_true", help="Quantize centroids header to int8 (saves 75% on header I/O)")
    parser.add_argument("--rerank-only", action="store_true", help="Only run SQ8 + Rerank (skip Pure SQ8)")
    args = parser.parse_args()

    # Direct Single-Assignment Index Build
    if args.build_direct:
        for K in args.ks:
            build_direct_sq8_single_index(K=K)
        print("\nDirect Single-Assignment SQ8+c8 index build complete!")
        return

    # Direct Multi-Assignment Index Build
    if args.build_multi:
        for K in args.ks:
            build_direct_sq8_multi_index(K=K, threshold=args.dup_threshold)
        print("\nMulti-Assignment index build complete!")
        return

    # Normal SQ8 Conversion (Single Assignment)
    if not args.multi:
        suffix = "_c8" if args.quant_centroids else ""
        for K in args.ks:
            out_path = os.path.join(DATA_DIR, f"index_sq8{suffix}_K{K}.bin")
            if not os.path.exists(out_path):
                in_path = os.path.join(DATA_DIR, f"index_1level_K{K}.bin")
                if os.path.exists(in_path):
                    convert_ivf_to_sq8(in_path, out_path, quantize_centroids=args.quant_centroids)
                elif args.quant_centroids:
                    print(f"[Info] Building missing {out_path} directly...")
                    build_direct_sq8_single_index(K=K)

        if args.convert_only:
            print("\nConversion complete! Exiting as requested by --convert-only.")
            return

    # Benchmark Execution
    gt = load_or_compute_ground_truth()
    queries = np.memmap(TEST_FILE, dtype=np.float32, mode="r", shape=(500, DIMENSION))
    fractions = [0.001, 0.002, 0.004, 0.008, 0.012, 0.016, 0.025, 0.040, 0.060]

    all_results = {}
    out_file = os.path.join(DATA_DIR, "results_quantization.json")
    if os.path.exists(out_file):
        with open(out_file, "r") as f:
            all_results = json.load(f)

    for K in args.ks:
        if args.multi:
            sq8_path = os.path.join(DATA_DIR, f"index_sq8_c8_multi_K{K}.bin")
            if not os.path.exists(sq8_path):
                print(f"[Warning] Multi-assignment index {sq8_path} not found. Building it now...")
                build_direct_sq8_multi_index(K=K, threshold=args.dup_threshold)
            key_tag = "SQ8_Multi"
            method_desc = f"SQ8 Multi (c8) (K={K})"
        else:
            suffix = "_c8" if args.quant_centroids else ""
            sq8_path = os.path.join(DATA_DIR, f"index_sq8{suffix}_K{K}.bin")
            # Auto-detect _c8 if unquantized index doesn't exist
            if not os.path.exists(sq8_path) and os.path.exists(os.path.join(DATA_DIR, f"index_sq8_c8_K{K}.bin")):
                sq8_path = os.path.join(DATA_DIR, f"index_sq8_c8_K{K}.bin")
                suffix = "_c8"
            key_tag = f"SQ8{suffix}"
            c_tag = " (c8)" if suffix == "_c8" else ""
            method_desc = f"SQ8{c_tag} (K={K})"

        evaluator = QueryEvaluatorSQ8(sq8_path, db_file=DB_FILE)

        # Mode A: Pure SQ8 (skipped if --rerank-only)
        if not args.rerank_only:
            params_pure = [{"W": max(1, int(round(f * K))), "fraction": f, "rerank_m": 0} for f in fractions]
            res_pure = evaluate_sq8_configuration(evaluator, params_pure, f"{method_desc} Pure", gt, queries)
            all_results[f"{key_tag}_Pure_K{K}"] = res_pure

        # Mode B: SQ8 + Top-M Rerank
        params_rerank = [{"W": max(1, int(round(f * K))), "fraction": f, "rerank_m": args.rerank_m} for f in fractions]
        res_rerank = evaluate_sq8_configuration(evaluator, params_rerank, f"{method_desc} + Rerank-{args.rerank_m}", gt, queries)
        all_results[f"{key_tag}_Rerank{args.rerank_m}_K{K}"] = res_rerank

    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[Benchmarking Complete] All SQ8 results saved to {out_file}")


if __name__ == "__main__":
    main()
