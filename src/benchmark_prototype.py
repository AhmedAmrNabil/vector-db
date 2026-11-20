"""
benchmark_prototype.py -- Benchmarking 1-Level Flat IVF vs 2-Level Hierarchical IVF.

Strictly follows project rules:
- Hardware cost: Cost = bytes_read + 100 * (dist_bytes / 256)
- Evaluates Recall@10 on 500 test queries.
- Zero cache during query evaluation (file seek & read per query).
"""

import os
import time
import json
import struct
from typing import List, Tuple, Dict
import numpy as np
import torch

DIMENSION = 64
FLOAT32_SIZE = 4
ROW_BYTES = DIMENSION * FLOAT32_SIZE  # 256 bytes

DATA_DIR = "/home/omar/vector-db/src"
DB_FILE = os.path.join(DATA_DIR, "OpenSubtitles_en_20M_emb_64.dat")
TEST_FILE = os.path.join(DATA_DIR, "test_42_500_emb_64.dat")
GT_FILE = os.path.join(DATA_DIR, "ground_truth_500_top10.npy")

INDEX_1LEVEL_FILE = os.path.join(DATA_DIR, "index_1level.bin")
INDEX_2LEVEL_FILE = os.path.join(DATA_DIR, "index_2level.bin")


def get_num_records(filepath: str) -> int:
    return os.path.getsize(filepath) // ROW_BYTES


# ----------------------------------------------------------------------
# 1. Ground Truth Generator (Brute Force Top-10)
# ----------------------------------------------------------------------
def compute_ground_truth(chunk_size: int = 50_000) -> np.ndarray:
    if os.path.exists(GT_FILE):
        print(f"[GroundTruth] Found cached ground truth at {GT_FILE}")
        return np.load(GT_FILE)

    print("[GroundTruth] Computing brute-force Top-10 ground truth for 500 test queries...")
    num_records = get_num_records(DB_FILE)
    queries = np.memmap(TEST_FILE, dtype=np.float32, mode="r", shape=(500, DIMENSION))
    num_queries = len(queries)

    # We will maintain top-10 for each query
    best_scores = np.full((num_queries, 10), -np.inf, dtype=np.float64)
    best_ids = np.full((num_queries, 10), -1, dtype=np.int64)

    t0 = time.time()
    for chunk_start in range(0, num_records, chunk_size):
        chunk_end = min(chunk_start + chunk_size, num_records)
        n = chunk_end - chunk_start
        rows = np.memmap(DB_FILE, dtype=np.float32, mode="r", offset=chunk_start * ROW_BYTES, shape=(n, DIMENSION))

        # dot products: (500, 64) x (64, n) -> (500, n)
        scores = np.dot(queries.astype(np.float64), rows.astype(np.float64).T)
        chunk_ids = np.arange(chunk_start, chunk_end, dtype=np.int64)

        # Merge for each query
        for q_idx in range(num_queries):
            all_scores = np.concatenate([best_scores[q_idx], scores[q_idx]])
            all_ids = np.concatenate([best_ids[q_idx], chunk_ids])
            order = np.lexsort((all_ids, -all_scores))[:10]
            best_scores[q_idx] = all_scores[order]
            best_ids[q_idx] = all_ids[order]

        if (chunk_start // chunk_size) % 20 == 0:
            pct = (chunk_end / num_records) * 100
            print(f"  Processed {chunk_end:,}/{num_records:,} vectors ({pct:.1f}%) in {time.time()-t0:.1f}s")

    print(f"[GroundTruth] Completed in {time.time()-t0:.1f}s. Saving to {GT_FILE}...")
    np.save(GT_FILE, best_ids)
    return best_ids


# ----------------------------------------------------------------------
# 2. Fast GPU / PyTorch KMeans
# ----------------------------------------------------------------------
def run_kmeans_gpu(
    vectors: np.ndarray,
    num_clusters: int,
    num_iters: int = 15,
    batch_size: int = 50_000,
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[KMeans] Training {num_clusters} clusters on {len(vectors):,} vectors using {device}..."
    )
    # Initialize centroids with random subset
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
            # Dot product similarity (since normalized / unit-sphere MiniLM embeddings)
            # sim: (batch_size, num_clusters)
            sim = torch.matmul(batch, centroids.T)
            assigned = torch.argmax(sim, dim=1)
            # Accumulate
            del sim
            cluster_sums.index_add_(0, assigned, batch)
            counts = torch.bincount(assigned, minlength=num_clusters).float()
            cluster_counts += counts

        # Update centroids
        mask = cluster_counts > 0
        centroids[mask] = cluster_sums[mask] / cluster_counts[mask].unsqueeze(1)
        # Normalize centroids for cosine dot product
        norms = torch.norm(centroids, dim=1, keepdim=True).clamp(min=1e-9)
        centroids = centroids / norms
        print(f"  Iter {it+1}/{num_iters} took {time.time()-t_it:.2f}s")

    return centroids.cpu().numpy()


# ----------------------------------------------------------------------
# 3. Build 1-Level Flat IVF Index
# ----------------------------------------------------------------------
def build_1level_index(K: int = 2048, sample_size: int = 200_000, output_file: str = None):
    if output_file is None:
        output_file = os.path.join(DATA_DIR, f"index_1level_K{K}.bin") if K != 2048 else INDEX_1LEVEL_FILE

    if os.path.exists(output_file):
        print(f"[1-Level] Index already exists at {output_file}")
        return output_file

    num_records = get_num_records(DB_FILE)
    print(f"[1-Level] Building 1-Level IVF with K={K} on {num_records:,} vectors...")

    # Train centroids on sample
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(num_records, size=min(sample_size, num_records), replace=False)
    sample_vectors = np.memmap(DB_FILE, dtype=np.float32, mode="r", shape=(num_records, DIMENSION))[sample_indices]
    centroids = run_kmeans_gpu(sample_vectors, num_clusters=K, num_iters=12)

    # Assign all 5M vectors to closest centroid in batches
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c_tensor = torch.tensor(centroids, dtype=torch.float32, device=device)

    print("[1-Level] Assigning vectors to clusters...")
    assignments = []
    batch_size = 50_000
    for b_start in range(0, num_records, batch_size):
        b_end = min(b_start + batch_size, num_records)
        batch = np.memmap(
            DB_FILE,
            dtype=np.float32,
            mode="r",
            offset=b_start * ROW_BYTES,
            shape=(b_end - b_start, DIMENSION),
        )
        batch_t = torch.tensor(batch, dtype=torch.float32, device=device)
        sim = torch.matmul(batch_t, c_tensor.T)
        assigned = torch.argmax(sim, dim=1).cpu().numpy()
        del sim
        del batch_t
        assignments.append(assigned)
    assignments = np.concatenate(assignments)

    # Group IDs by cluster
    print("[1-Level] Grouping vectors by cluster...")
    cluster_ids = [[] for _ in range(K)]
    for vec_id, c_id in enumerate(assignments):
        cluster_ids[c_id].append(vec_id)

    # Index File Format:
    # Header:
    #   num_clusters (int32)
    #   centroids: shape (K, 64) float32
    #   offsets: shape (K,) uint64  (file byte offset where cluster starts)
    #   counts:  shape (K,) uint32  (number of vectors in cluster)
    # Cluster Data:
    #   For each cluster:
    #     ids: count * int32
    #     vectors: count * 64 * float32
    print(f"[1-Level] Writing index to {output_file}...")
    db_mm = np.memmap(DB_FILE, dtype=np.float32, mode="r", shape=(num_records, DIMENSION))

    header_size = 4 + (K * DIMENSION * 4) + (K * 8) + (K * 4)
    current_offset = header_size

    offsets = np.zeros(K, dtype=np.uint64)
    counts = np.zeros(K, dtype=np.uint32)

    # Write data section first or calculate offsets
    for c_id in range(K):
        cnt = len(cluster_ids[c_id])
        counts[c_id] = cnt
        offsets[c_id] = current_offset
        # each vector entry: 4 bytes (id) + 256 bytes (vector) = 260 bytes
        current_offset += cnt * (4 + ROW_BYTES)

    with open(output_file, "wb") as f:
        # Write header
        f.write(struct.pack("<i", K))
        f.write(centroids.astype(np.float32).tobytes())
        f.write(offsets.tobytes())
        f.write(counts.tobytes())

        # Write clusters
        for c_id in range(K):
            ids = np.array(cluster_ids[c_id], dtype=np.int32)
            if len(ids) > 0:
                vecs = db_mm[ids]
                # Write IDs followed by vectors
                f.write(ids.tobytes())
                f.write(vecs.astype(np.float32).tobytes())

    print(f"[1-Level] Index built successfully! Total size: {os.path.getsize(output_file) / 1024**2:.2f} MB")
    return output_file


# ----------------------------------------------------------------------
# 4. Build 2-Level Hierarchical IVF Index
# ----------------------------------------------------------------------
def build_2level_index(K1: int = 64, K2: int = 32, sample_size: int = 200_000):
    if os.path.exists(INDEX_2LEVEL_FILE):
        print(f"[2-Level] Index already exists at {INDEX_2LEVEL_FILE}")
        return

    total_leaves = K1 * K2
    num_records = get_num_records(DB_FILE)
    print(f"[2-Level] Building 2-Level IVF (K1={K1}, K2={K2}, total leaves={total_leaves}) on {num_records:,} vectors...")

    rng = np.random.default_rng(42)
    sample_indices = rng.choice(num_records, size=min(sample_size, num_records), replace=False)
    sample_vectors = np.memmap(DB_FILE, dtype=np.float32, mode="r", shape=(num_records, DIMENSION))[sample_indices]

    # Level 1: Train K1 root centroids
    print("[2-Level] Training Level 1 root centroids...")
    root_centroids = run_kmeans_gpu(sample_vectors, num_clusters=K1, num_iters=10)

    # Assign sample vectors to roots to train sub-centroids
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r_tensor = torch.tensor(root_centroids, dtype=torch.float32, device=device)
    s_tensor = torch.tensor(sample_vectors, dtype=torch.float32, device=device)
    sim = torch.matmul(s_tensor, r_tensor.T)
    assigned_roots = torch.argmax(sim, dim=1).cpu().numpy()

    # Train K2 sub-centroids for each root
    leaf_centroids = np.zeros((K1, K2, DIMENSION), dtype=np.float32)
    print("[2-Level] Training Level 2 leaf centroids for each root...")
    for r in range(K1):
        r_indices = np.where(assigned_roots == r)[0]
        if len(r_indices) < K2:
            # fallback: random initialization
            init_idx = rng.choice(num_records, size=K2, replace=False)
            leaf_centroids[r] = np.memmap(DB_FILE, dtype=np.float32, mode="r", shape=(num_records, DIMENSION))[init_idx]
        else:
            sub_vecs = sample_vectors[r_indices]
            leaf_centroids[r] = run_kmeans_gpu(sub_vecs, num_clusters=K2, num_iters=6)

    # Assign all 5M vectors into (root, leaf)
    print("[2-Level] Assigning 5M vectors to 2-level hierarchy...")
    # Flat leaf centroids: shape (total_leaves, 64)
    flat_leaf_centroids = leaf_centroids.reshape(total_leaves, DIMENSION)
    leaf_tensor = torch.tensor(flat_leaf_centroids, dtype=torch.float32, device=device)

    assignments = []
    batch_size = 50_000
    for b_start in range(0, num_records, batch_size):
        b_end = min(b_start + batch_size, num_records)
        batch = np.memmap(DB_FILE, dtype=np.float32, mode="r", offset=b_start * ROW_BYTES, shape=(b_end - b_start, DIMENSION))
        batch_t = torch.tensor(batch, dtype=torch.float32, device=device)

        # 2-stage hierarchical routing:
        # First find closest root
        sim_root = torch.matmul(batch_t, r_tensor.T)
        best_roots = torch.argmax(sim_root, dim=1) # (batch,)

        # Next find closest leaf among that root's K2 leaves
        # For batch efficiency: compute sim against all leaves, but mask to valid root
        sim_all_leaves = torch.matmul(batch_t, leaf_tensor.T) # (batch, K1 * K2)
        # Reshape to (batch, K1, K2)
        sim_leaves_grid = sim_all_leaves.view(-1, K1, K2)
        # Gather the slices for best_roots:
        # best_roots_expanded: (batch, 1, K2)
        gather_idx = best_roots.view(-1, 1, 1).expand(-1, 1, K2)
        root_leaf_sims = torch.gather(sim_leaves_grid, 1, gather_idx).squeeze(1) # (batch, K2)
        best_sub_leaf = torch.argmax(root_leaf_sims, dim=1) # (batch,)

        global_leaf_id = best_roots * K2 + best_sub_leaf
        assignments.append(global_leaf_id.cpu().numpy())

    assignments = np.concatenate(assignments)

    # Group IDs
    print("[2-Level] Grouping vectors by leaf cluster...")
    cluster_ids = [[] for _ in range(total_leaves)]
    for vec_id, l_id in enumerate(assignments):
        cluster_ids[l_id].append(vec_id)

    # Write 2-Level Index File
    # Header:
    #   K1 (int32), K2 (int32)
    #   root_centroids: shape (K1, 64) float32
    #   leaf_centroids: shape (K1, K2, 64) float32
    #   offsets: shape (total_leaves,) uint64
    #   counts:  shape (total_leaves,) uint32
    # Data:
    #   clusters: ids + vectors
    print(f"[2-Level] Writing index to {INDEX_2LEVEL_FILE}...")
    db_mm = np.memmap(DB_FILE, dtype=np.float32, mode="r", shape=(num_records, DIMENSION))
    
    header_size = (
        8 +  # K1, K2
        (K1 * DIMENSION * 4) +
        (total_leaves * DIMENSION * 4) +
        (total_leaves * 8) +
        (total_leaves * 4)
    )
    current_offset = header_size
    offsets = np.zeros(total_leaves, dtype=np.uint64)
    counts = np.zeros(total_leaves, dtype=np.uint32)

    for l_id in range(total_leaves):
        cnt = len(cluster_ids[l_id])
        counts[l_id] = cnt
        offsets[l_id] = current_offset
        current_offset += cnt * (4 + ROW_BYTES)

    with open(INDEX_2LEVEL_FILE, "wb") as f:
        f.write(struct.pack("<ii", K1, K2))
        f.write(root_centroids.astype(np.float32).tobytes())
        f.write(leaf_centroids.astype(np.float32).tobytes())
        f.write(offsets.tobytes())
        f.write(counts.tobytes())

        for l_id in range(total_leaves):
            ids = np.array(cluster_ids[l_id], dtype=np.int32)
            if len(ids) > 0:
                vecs = db_mm[ids]
                f.write(ids.tobytes())
                f.write(vecs.astype(np.float32).tobytes())

    print(f"[2-Level] Index built successfully! Total size: {os.path.getsize(INDEX_2LEVEL_FILE) / 1024**2:.2f} MB")


# ----------------------------------------------------------------------
# 5. Query Runners (Zero-Cache, Accurate Hardware Accounting)
# ----------------------------------------------------------------------
class QueryEvaluator1Level:
    def __init__(self, index_file: str):
        self.index_file = index_file
        # Note: Do not load index here. Everything read per query to obey zero-cache.

    def retrieve_one(self, query: np.ndarray, W: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        q = np.asarray(query, dtype=np.float64).reshape(-1)
        bytes_read = 0
        dist_bytes = 0

        with open(self.index_file, "rb") as f:
            # 1. Read Header
            k_bytes = f.read(4)
            bytes_read += 4
            K = struct.unpack("<i", k_bytes)[0]

            c_bytes = f.read(K * DIMENSION * 4)
            bytes_read += len(c_bytes)
            centroids = np.frombuffer(c_bytes, dtype=np.float32).reshape(K, DIMENSION).astype(np.float64)

            off_bytes = f.read(K * 8)
            bytes_read += len(off_bytes)
            offsets = np.frombuffer(off_bytes, dtype=np.uint64)

            cnt_bytes = f.read(K * 4)
            bytes_read += len(cnt_bytes)
            counts = np.frombuffer(cnt_bytes, dtype=np.uint32)

            # Score centroids
            # dist_bytes: K comparisons * 256 bytes
            c_scores = np.dot(centroids, q)
            dist_bytes += K * ROW_BYTES

            # Top W clusters
            top_w_clusters = np.argsort(-c_scores)[:W]

            # 2. Read W Posting Lists
            cand_ids = []
            cand_vectors = []

            for c_id in top_w_clusters:
                cnt = int(counts[c_id])
                if cnt == 0:
                    continue
                off = int(offsets[c_id])
                f.seek(off)
                
                # read IDs
                id_data = f.read(cnt * 4)
                bytes_read += len(id_data)
                ids = np.frombuffer(id_data, dtype=np.int32)

                # read vectors
                vec_data = f.read(cnt * ROW_BYTES)
                bytes_read += len(vec_data)
                vecs = np.frombuffer(vec_data, dtype=np.float32).reshape(cnt, DIMENSION)

                cand_ids.append(ids)
                cand_vectors.append(vecs)

        if not cand_ids:
            return [], bytes_read, dist_bytes

        all_cand_ids = np.concatenate(cand_ids)
        all_cand_vecs = np.concatenate(cand_vectors).astype(np.float64)

        # Score candidate vectors
        scores = np.dot(all_cand_vecs, q)
        dist_bytes += len(all_cand_ids) * ROW_BYTES

        # Top-K with lowest ID tie breaking
        order = np.lexsort((all_cand_ids, -scores))[:top_k]
        result = [int(all_cand_ids[i]) for i in order]

        return result, bytes_read, dist_bytes


class QueryEvaluator2Level:
    def __init__(self, index_file: str):
        self.index_file = index_file

    def retrieve_one(self, query: np.ndarray, W_roots: int, W_leaves: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        q = np.asarray(query, dtype=np.float64).reshape(-1)
        bytes_read = 0
        dist_bytes = 0

        with open(self.index_file, "rb") as f:
            # 1. Read K1, K2
            hdr = f.read(8)
            bytes_read += 8
            K1, K2 = struct.unpack("<ii", hdr)
            total_leaves = K1 * K2

            # 2. Read K1 root centroids
            root_bytes = f.read(K1 * DIMENSION * 4)
            bytes_read += len(root_bytes)
            root_centroids = np.frombuffer(root_bytes, dtype=np.float32).reshape(K1, DIMENSION).astype(np.float64)

            # Score root centroids
            root_scores = np.dot(root_centroids, q)
            dist_bytes += K1 * ROW_BYTES
            top_roots = np.argsort(-root_scores)[:W_roots]

            # 3. Read ONLY leaf centroids for probed roots
            # Leaf centroids start at byte offset: 8 + K1 * DIMENSION * 4
            leaf_base_offset = 8 + (K1 * DIMENSION * 4)
            selected_leaves = []
            selected_leaf_scores = []

            for r_id in top_roots:
                r_offset = leaf_base_offset + (r_id * K2 * DIMENSION * 4)
                f.seek(r_offset)
                sub_bytes = f.read(K2 * DIMENSION * 4)
                bytes_read += len(sub_bytes)
                sub_centroids = np.frombuffer(sub_bytes, dtype=np.float32).reshape(K2, DIMENSION).astype(np.float64)
                
                sub_scores = np.dot(sub_centroids, q)
                dist_bytes += K2 * ROW_BYTES

                for sub_id, score in enumerate(sub_scores):
                    global_leaf_id = r_id * K2 + sub_id
                    selected_leaves.append(global_leaf_id)
                    selected_leaf_scores.append(score)

            # Sort selected leaves and pick top W_leaves
            selected_leaves = np.array(selected_leaves)
            selected_leaf_scores = np.array(selected_leaf_scores)
            leaf_order = np.argsort(-selected_leaf_scores)[:W_leaves]
            top_leaf_ids = selected_leaves[leaf_order]

            # Read offsets and counts table
            # offsets start at: leaf_base_offset + total_leaves * DIMENSION * 4
            table_offset = leaf_base_offset + (total_leaves * DIMENSION * 4)
            f.seek(table_offset)
            off_bytes = f.read(total_leaves * 8)
            bytes_read += len(off_bytes)
            offsets = np.frombuffer(off_bytes, dtype=np.uint64)

            cnt_bytes = f.read(total_leaves * 4)
            bytes_read += len(cnt_bytes)
            counts = np.frombuffer(cnt_bytes, dtype=np.uint32)

            # Read candidate postings
            cand_ids = []
            cand_vectors = []

            for l_id in top_leaf_ids:
                cnt = int(counts[l_id])
                if cnt == 0:
                    continue
                off = int(offsets[l_id])
                f.seek(off)

                id_data = f.read(cnt * 4)
                bytes_read += len(id_data)
                ids = np.frombuffer(id_data, dtype=np.int32)

                vec_data = f.read(cnt * ROW_BYTES)
                bytes_read += len(vec_data)
                vecs = np.frombuffer(vec_data, dtype=np.float32).reshape(cnt, DIMENSION)

                cand_ids.append(ids)
                cand_vectors.append(vecs)

        if not cand_ids:
            return [], bytes_read, dist_bytes

        all_cand_ids = np.concatenate(cand_ids)
        all_cand_vecs = np.concatenate(cand_vectors).astype(np.float64)

        scores = np.dot(all_cand_vecs, q)
        dist_bytes += len(all_cand_ids) * ROW_BYTES

        order = np.lexsort((all_cand_ids, -scores))[:top_k]
        result = [int(all_cand_ids[i]) for i in order]

        return result, bytes_read, dist_bytes


# ----------------------------------------------------------------------
# 6. Evaluation Loop
# ----------------------------------------------------------------------
def evaluate_method(evaluator, params_list, name: str, ground_truth: np.ndarray) -> List[Dict]:
    queries = np.memmap(TEST_FILE, dtype=np.float32, mode="r", shape=(500, DIMENSION))
    num_queries = len(queries)
    results = []

    print(f"\n=======================================================")
    print(f"Benchmarking: {name}")
    print(f"=======================================================")

    for params in params_list:
        t0 = time.time()
        recalls = []
        bytes_read_list = []
        dist_bytes_list = []
        costs = []

        for q_idx in range(num_queries):
            q = queries[q_idx]
            if isinstance(evaluator, QueryEvaluator1Level):
                res, b_read, d_bytes = evaluator.retrieve_one(q, W=params["W"], top_k=10)
            else:
                res, b_read, d_bytes = evaluator.retrieve_one(q, W_roots=params["W_roots"], W_leaves=params["W_leaves"], top_k=10)

            # Recall@10
            true_top10 = ground_truth[q_idx]
            hits = len(set(res) & set(true_top10))
            recalls.append(hits / 10.0)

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
            "name": name,
            "params": params,
            "recall": avg_recall,
            "bytes_read": avg_bytes,
            "dist_bytes": avg_dist,
            "cost": avg_cost,
            "latency_ms": avg_latency_ms,
        }
        results.append(entry)

        param_str = ", ".join(f"{k}={v}" for k, v in params.items())
        print(f"[{param_str:<18}] Recall: {avg_recall*100:5.2f}% | "
              f"Cost: {avg_cost/1024**2:6.2f} MB | "
              f"Read: {avg_bytes/1024**2:5.2f} MB | "
              f"Dist: {avg_dist/1024**2:5.2f} MB | "
              f"Time: {avg_latency_ms:5.1f} ms/q")

    return results


def sweep_k_values(K_list: List[int] = [2048, 4096, 8192]):
    gt = compute_ground_truth()
    fractions = [0.001, 0.002, 0.004, 0.008, 0.012, 0.016, 0.025, 0.040, 0.060]
    out_file = os.path.join(DATA_DIR, "results_k_sweep.json")
    if os.path.exists(out_file):
        with open(out_file, "r") as f:
            all_k_results = json.load(f)
    else:
        all_k_results = {}

    for K in K_list:
        print(f"\n=======================================================")
        print(f"Sweeping K = {K} (Probing based on dataset fraction)")
        print(f"=======================================================")
        idx_path = os.path.join(DATA_DIR, f"index_1level_K{K}.bin") if K != 2048 else INDEX_1LEVEL_FILE
        build_1level_index(K=K, output_file=idx_path)

        evaluator = QueryEvaluator1Level(idx_path)
        params_list = []
        for f in fractions:
            w = max(1, int(round(f * K)))
            params_list.append({"W": w, "fraction": f})

        res = evaluate_method(evaluator, params_list, f"1-Level IVF (K={K})", gt)
        all_k_results[f"K_{K}"] = res

    out_file = os.path.join(DATA_DIR, "results_k_sweep.json")
    with open(out_file, "w") as f:
        json.dump(all_k_results, f, indent=2)
    print(f"\n[Sweep Complete] All results saved to {out_file}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark Vector Search Architectures")
    parser.add_argument("--sweep-k", action="store_true", help="Run normalized probe sweep across K in [2048, 4096, 8192]")
    parser.add_argument("--ks", nargs="+", type=int, default=[2048, 4096, 8192], help="List of K values to sweep")
    args = parser.parse_args()

    if args.sweep_k:
        sweep_k_values(K_list=args.ks)
        return

    # Default run: 1-Level vs 2-Level
    gt = compute_ground_truth()
    build_1level_index(K=2048)
    build_2level_index(K1=64, K2=32)

    eval_1level = QueryEvaluator1Level(INDEX_1LEVEL_FILE)
    params_1level = [{"W": w} for w in [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128]]
    res_1level = evaluate_method(eval_1level, params_1level, "1-Level Flat IVF", gt)

    eval_2level = QueryEvaluator2Level(INDEX_2LEVEL_FILE)
    params_2level = [
        {"W_roots": 2, "W_leaves": 4},
        {"W_roots": 4, "W_leaves": 8},
        {"W_roots": 6, "W_leaves": 16},
        {"W_roots": 8, "W_leaves": 24},
        {"W_roots": 12, "W_leaves": 32},
        {"W_roots": 16, "W_leaves": 48},
        {"W_roots": 24, "W_leaves": 64},
        {"W_roots": 32, "W_leaves": 96},
        {"W_roots": 48, "W_leaves": 128},
    ]
    res_2level = evaluate_method(eval_2level, params_2level, "2-Level Hierarchical IVF", gt)

    out_file = os.path.join(DATA_DIR, "results_1level_vs_2level.json")
    with open(out_file, "w") as f:
        json.dump({"1level": res_1level, "2level": res_2level}, f, indent=2)
    print(f"\nAll benchmark results saved to {out_file}")


if __name__ == "__main__":
    main()
