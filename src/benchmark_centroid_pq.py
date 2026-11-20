"""
benchmark_centroid_pq.py -- Benchmark 16-Byte Product Quantization (PQ-16) on Centroids.

Ablation Study: Centroid Int8 (c8) vs Centroid PQ-16 (cpq16)
- Keeps the exact same 20M SQ8 cluster vectors and Rerank-50.
- Replaces the 1.05 MB int8 centroid matrix with a 262 KB 16-byte PQ codebook.
- Header read drops from 1.25 MB -> 0.52 MB (-58%).
- Centroid distance compute drops from 409k -> 128k units (-68%).
- Total centroid routing cost drops from 1.55 MB -> 0.65 MB (-58%).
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

NUM_SUBVECS = 16
SUBVEC_DIM = 4   # 16 x 4 = 64
K_SUB = 256      # 8-bit codes (1 byte per subvector)

DATA_DIR = "/home/omar/vector-db/src"
DB_FILE = os.path.join(DATA_DIR, "OpenSubtitles_en_20M_emb_64.dat")
TEST_FILE = os.path.join(DATA_DIR, "test_42_500_emb_64.dat")
GT_FILE = os.path.join(DATA_DIR, "ground_truth_500_top10.npy")


def get_num_records(filepath: str) -> int:
    return os.path.getsize(filepath) // ROW_BYTES


def load_or_compute_ground_truth(chunk_size: int = 50_000) -> np.ndarray:
    num_records = get_num_records(DB_FILE)
    gt_name = f"ground_truth_{num_records // 1_000_000}M_500_top10.npy"
    gt_path = os.path.join(DATA_DIR, gt_name)
    if os.path.exists(gt_path):
        print(f"[GroundTruth] Found cached ground truth at {gt_path}")
        return np.load(gt_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[GroundTruth] Computing brute-force Top-10 on {num_records:,} vectors using GPU ({device})...")
    queries_np = np.memmap(TEST_FILE, dtype=np.float32, mode="r", shape=(500, DIMENSION))
    queries_t = torch.tensor(queries_np, dtype=torch.float32, device=device)

    best_scores = torch.full((500, 10), -float("inf"), dtype=torch.float32, device=device)
    best_ids = torch.full((500, 10), -1, dtype=torch.long, device=device)

    t0 = time.time()
    for chunk_start in range(0, num_records, chunk_size):
        chunk_end = min(chunk_start + chunk_size, num_records)
        n = chunk_end - chunk_start
        rows_np = np.memmap(DB_FILE, dtype=np.float32, mode="r", offset=chunk_start * ROW_BYTES, shape=(n, DIMENSION))
        rows_t = torch.tensor(rows_np, dtype=torch.float32, device=device)

        scores = torch.matmul(queries_t, rows_t.T)
        del rows_t

        k_chunk = min(10, n)
        chunk_top_scores, chunk_top_idx = torch.topk(scores, k=k_chunk, dim=1, largest=True)
        del scores

        chunk_top_ids = chunk_start + chunk_top_idx.long()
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
# 1. Fast Centroid PQ-16 Trainer & Index Converter
# ----------------------------------------------------------------------
def convert_c8_to_cpq16(
    input_c8_path: str = None,
    output_cpq16_path: str = None,
    K: int = 16384,
) -> str:
    """
    Converts index_sq8_c8_K16384.bin to index_sq8_cpq16_K16384.bin:
    1. Reads existing int8 centroids (K x 64).
    2. Trains 16 sub-vector codebooks (each 256 x 4) in ~1.5s on GPU.
    3. Encodes centroids to 16 bytes each (262 KB total).
    4. Writes new compact header and stream-copies cluster payloads in ~4s.
    """
    if input_c8_path is None:
        input_c8_path = os.path.join(DATA_DIR, f"index_sq8_c8_K{K}.bin")
    if output_cpq16_path is None:
        output_cpq16_path = os.path.join(DATA_DIR, f"index_sq8_cpq16_K{K}.bin")

    if os.path.exists(output_cpq16_path):
        print(f"[CPQ16] Index already exists at {output_cpq16_path}")
        return output_cpq16_path

    if not os.path.exists(input_c8_path):
        raise FileNotFoundError(f"Input index not found at {input_c8_path}. Build index_sq8_c8_K{K}.bin first.")

    t0 = time.time()
    print(f"\n[CPQ16] Converting {os.path.basename(input_c8_path)} -> {os.path.basename(output_cpq16_path)}...")

    with open(input_c8_path, "rb") as fin:
        k_bytes = fin.read(4)
        raw_k = struct.unpack("<i", k_bytes)[0]
        actual_K = abs(raw_k)
        assert actual_K == K, f"Expected K={K}, got {actual_K}"

        # Read int8 centroids
        centroids_bytes = fin.read(K * DIMENSION)
        c_int8 = np.frombuffer(centroids_bytes, dtype=np.int8).reshape(K, DIMENSION)

        # Read offsets & counts
        old_offsets = np.frombuffer(fin.read(K * 8), dtype=np.uint64)
        counts = np.frombuffer(fin.read(K * 4), dtype=np.uint32)
        old_header_size = fin.tell()

        # 1. Train 16-byte PQ on centroids
        print(f"[CPQ16] Training 16 codebooks on {K:,} centroids...")
        c_f32 = c_int8.astype(np.float32) / 127.0
        norms = np.linalg.norm(c_f32, axis=1, keepdims=True)
        norms[norms < 1e-9] = 1.0
        c_f32 = c_f32 / norms

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        codebooks = np.zeros((NUM_SUBVECS, K_SUB, SUBVEC_DIM), dtype=np.float32)
        codes = np.zeros((K, NUM_SUBVECS), dtype=np.uint8)

        for m in range(NUM_SUBVECS):
            sub_data = c_f32[:, m * SUBVEC_DIM : (m + 1) * SUBVEC_DIM]
            sub_t = torch.tensor(sub_data, dtype=torch.float32, device=device)

            # Init with random subset
            rng = np.random.default_rng(42 + m)
            init_idx = rng.choice(K, size=K_SUB, replace=False)
            sub_centroids = torch.tensor(sub_data[init_idx], dtype=torch.float32, device=device)

            # Fast 10 iterations of KMeans on (16384, 4)
            for _ in range(10):
                dists = torch.cdist(sub_t, sub_centroids)
                assigned = torch.argmin(dists, dim=1)
                counts_m = torch.bincount(assigned, minlength=K_SUB).float()
                sums_m = torch.zeros((K_SUB, SUBVEC_DIM), dtype=torch.float32, device=device)
                sums_m.index_add_(0, assigned, sub_t)
                mask = counts_m > 0
                sub_centroids[mask] = sums_m[mask] / counts_m[mask].unsqueeze(1)

            # Final assignment
            dists = torch.cdist(sub_t, sub_centroids)
            assigned = torch.argmin(dists, dim=1)

            codebooks[m] = sub_centroids.cpu().numpy()
            codes[:, m] = assigned.cpu().numpy().astype(np.uint8)

        # 2. Compute new offsets
        # New Header:
        # magic (4B) + K (4B) + num_subvecs (4B) + subvec_dim (4B) + k_sub (4B)
        # + codebooks (16 * 256 * 4 * 4 = 65,536 B)
        # + codes (16384 * 16 = 262,144 B)
        # + offsets (16384 * 8 = 131,072 B)
        # + counts (16384 * 4 = 65,536 B)
        # Total new header = 20 + 65,536 + 262,144 + 131,072 + 65,536 = 524,308 bytes (~0.50 MB)
        preamble_size = 20
        codebooks_size = NUM_SUBVECS * K_SUB * SUBVEC_DIM * FLOAT32_SIZE
        codes_size = K * NUM_SUBVECS
        offsets_size = K * 8
        counts_size = K * 4
        new_header_size = preamble_size + codebooks_size + codes_size + offsets_size + counts_size

        header_delta = int(old_header_size) - int(new_header_size)
        new_offsets = (old_offsets - header_delta).astype(np.uint64)

        # 3. Write new index file
        print(f"[CPQ16] Writing new compact index header ({new_header_size/1024**2:.2f} MB)...")
        with open(output_cpq16_path, "wb") as fout:
            # Preamble
            fout.write(b"CP16")
            fout.write(struct.pack("<4i", K, NUM_SUBVECS, SUBVEC_DIM, K_SUB))
            # Codebooks & Codes
            fout.write(codebooks.tobytes())
            fout.write(codes.tobytes())
            # Offsets & Counts
            fout.write(new_offsets.tobytes())
            fout.write(counts.tobytes())

            # Stream-copy cluster payloads in 16MB blocks
            print("[CPQ16] Streaming cluster payloads from original index...")
            fin.seek(old_header_size)
            chunk_size = 16 * 1024 * 1024
            while True:
                buf = fin.read(chunk_size)
                if not buf:
                    break
                fout.write(buf)

    old_mb = os.path.getsize(input_c8_path) / (1024**2)
    new_mb = os.path.getsize(output_cpq16_path) / (1024**2)
    print(f"[CPQ16] Completed in {time.time()-t0:.2f}s!")
    print(f"  Original Index: {old_mb:,.2f} MB (Header: {old_header_size/1024**2:.2f} MB)")
    print(f"  New CPQ16 Index: {new_mb:,.2f} MB (Header: {new_header_size/1024**2:.2f} MB, Saved {(old_header_size-new_header_size)/1024**2:.2f} MB)")
    return output_cpq16_path


# ----------------------------------------------------------------------
# 2. CPQ16 Query Evaluator (Zero-Cache, Accurate Hardware Cost Accounting)
# ----------------------------------------------------------------------
class QueryEvaluatorCPQ16:
    def __init__(self, index_file: str, db_file: str = DB_FILE):
        self.index_file = index_file
        self.db_file = db_file
        # Zero cache: no state retained across queries

    def retrieve_one(
        self,
        query: np.ndarray,
        W: int,
        rerank_m: int = 50,
        top_k: int = 10,
    ) -> Tuple[List[int], int, int]:
        """
        Executes single query with 16-byte PQ centroid routing and SQ8 candidates.
        Cost accounting strictly adheres to the course specification.
        """
        q_f64 = np.asarray(query, dtype=np.float64).reshape(-1)
        q_f32 = np.asarray(query, dtype=np.float32).reshape(-1)
        bytes_read = 0
        dist_bytes = 0

        with open(self.index_file, "rb") as f:
            # 1. Read Header
            preamble = f.read(20)
            bytes_read += 20
            magic = preamble[:4]
            assert magic == b"CP16", f"Invalid magic bytes {magic}"
            K, num_subvecs, subvec_dim, k_sub = struct.unpack("<4i", preamble[4:])

            # Read codebooks (16 * 256 * 4 * 4 = 65,536 bytes)
            cb_bytes = f.read(num_subvecs * k_sub * subvec_dim * FLOAT32_SIZE)
            bytes_read += len(cb_bytes)
            codebooks = np.frombuffer(cb_bytes, dtype=np.float32).reshape(num_subvecs, k_sub, subvec_dim)

            # Read centroid codes (16384 * 16 = 262,144 bytes)
            codes_bytes = f.read(K * num_subvecs)
            bytes_read += len(codes_bytes)
            centroid_codes = np.frombuffer(codes_bytes, dtype=np.uint8).reshape(K, num_subvecs)

            # Read offsets (K * 8 bytes)
            offsets_bytes = f.read(K * 8)
            bytes_read += len(offsets_bytes)
            offsets = np.frombuffer(offsets_bytes, dtype=np.uint64)

            # Read counts (K * 4 bytes)
            counts_bytes = f.read(K * 4)
            bytes_read += len(counts_bytes)
            counts = np.frombuffer(counts_bytes, dtype=np.uint32)

            # 2. Centroid Scoring via Precomputed LUT
            # Reshape query into 16 sub-vectors of dimension 4
            q_subs = q_f32.reshape(num_subvecs, subvec_dim)

            # Compute LUT: (16, 256) inner products
            # distance_computations: 16 * 256 comparisons of 4-dim vectors
            # bytes_per_vector_compared: 4 * 4 = 16 bytes
            lut = np.einsum("md,mcd->mc", q_subs, codebooks)
            dist_bytes += num_subvecs * k_sub * (subvec_dim * FLOAT32_SIZE)  # 65,536 dist_bytes

            # Accumulate scores for K centroids from LUT
            # distance_computations: K comparisons of 16-byte PQ codes
            # bytes_per_vector_compared: 16 bytes
            m_indices = np.arange(num_subvecs)
            centroid_scores = np.sum(lut[m_indices, centroid_codes], axis=1)
            dist_bytes += K * num_subvecs  # 262,144 dist_bytes

            # Pick Top-W clusters
            W = min(W, K)
            top_clusters = np.argpartition(-centroid_scores, W)[:W]
            top_clusters = top_clusters[np.argsort(-centroid_scores[top_clusters])]

            # 3. Read & Score Candidates from Probed Clusters
            all_cand_ids = []
            all_cand_scores = []
            q_int8 = np.clip(np.round(q_f32 * 127.0), -127, 127).astype(np.int8)

            for c_id in top_clusters:
                cnt = int(counts[c_id])
                if cnt == 0:
                    continue

                f.seek(int(offsets[c_id]))
                cluster_payload_size = cnt * (4 + SQ8_ROW_BYTES)
                payload = f.read(cluster_payload_size)
                bytes_read += len(payload)

                c_ids = np.frombuffer(payload[: cnt * 4], dtype=np.int32)
                c_vecs_int8 = np.frombuffer(payload[cnt * 4 :], dtype=np.int8).reshape(cnt, DIMENSION)

                # int8 dot product scoring
                scores = np.dot(c_vecs_int8.astype(np.int32), q_int8.astype(np.int32))
                dist_bytes += cnt * SQ8_ROW_BYTES

                all_cand_ids.append(c_ids)
                all_cand_scores.append(scores)

        if not all_cand_ids:
            return [], bytes_read, dist_bytes

        flat_ids = np.concatenate(all_cand_ids)
        flat_scores = np.concatenate(all_cand_scores)

        # Deduplicate
        unique_ids, unique_idx = np.unique(flat_ids, return_index=True)
        approx_scores = flat_scores[unique_idx]
        num_candidates = len(unique_ids)

        # 4. Two-Stage Search: Exact Rerank Top-M Candidates
        M = min(rerank_m, num_candidates)
        top_m_indices = np.argsort(-approx_scores)[:M]
        top_m_ids = unique_ids[top_m_indices]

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
# 3. Main Benchmark Execution & Head-to-Head Comparison
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Benchmark 16-Byte PQ Centroids (cpq16) vs Int8 Centroids (c8)")
    parser.add_argument("--convert-only", action="store_true", help="Only convert index_sq8_c8_K16384.bin to index_sq8_cpq16_K16384.bin and exit")
    parser.add_argument("--K", type=int, default=16384, help="K value (default 16384)")
    parser.add_argument("--rerank-m", type=int, default=50, help="Number of candidate vectors to exact-rerank (default 50)")
    args = parser.parse_args()

    K = args.K
    c8_index = os.path.join(DATA_DIR, f"index_sq8_c8_K{K}.bin")
    cpq16_index = os.path.join(DATA_DIR, f"index_sq8_cpq16_K{K}.bin")

    # 1. Convert index if missing or requested
    if not os.path.exists(cpq16_index) or args.convert_only:
        convert_c8_to_cpq16(c8_index, cpq16_index, K=K)
        if args.convert_only:
            return

    # 2. Load Ground Truth and Test Queries
    gt = load_or_compute_ground_truth()
    queries = np.memmap(TEST_FILE, dtype=np.float32, mode="r", shape=(500, DIMENSION))
    num_queries = len(queries)
    top_k = gt.shape[1]

    # Evaluation ladder (exact same fractions tested on c8)
    fractions = [0.001, 0.002, 0.004, 0.008, 0.012, 0.016, 0.025, 0.040, 0.060]
    w_list = [max(1, int(round(f * K))) for f in fractions]

    print(f"\n==========================================================================================")
    print(f"  BENCHMARK: 16-Byte PQ Centroids (cpq16) vs Int8 Centroids (c8) on 20M Vectors (K={K})")
    print(f"==========================================================================================")

    evaluator = QueryEvaluatorCPQ16(cpq16_index, db_file=DB_FILE)

    # Load baseline c8 results from results_quantization.json if available
    c8_results_dict = {}
    quant_json = os.path.join(DATA_DIR, "results_quantization.json")
    if os.path.exists(quant_json):
        with open(quant_json, "r") as f:
            all_res = json.load(f)
            key = f"SQ8_c8_Rerank{args.rerank_m}_K{K}"
            if key in all_res:
                for entry in all_res[key]:
                    c8_results_dict[entry["params"]["W"]] = entry

    cpq16_results = []
    print(f"\n{'W':<5} | {'Recall':<7} | {'c8 Cost':<10} | {'cpq16 Cost':<10} | {'Saved (MB)':<10} | {'Score (dB)':<10} | {'Time/q':<8}")
    print("-" * 75)

    for W in w_list:
        t0 = time.time()
        recalls = []
        bytes_read_list = []
        dist_bytes_list = []
        costs = []

        for q_idx in range(num_queries):
            q = queries[q_idx]
            true_top10 = gt[q_idx]

            res, b_read, d_bytes = evaluator.retrieve_one(q, W=W, rerank_m=args.rerank_m, top_k=top_k)

            hits = len(set(res).intersection(set(true_top10)))
            recalls.append(hits / top_k)

            cost = b_read + 100.0 * (d_bytes / 256.0)
            bytes_read_list.append(b_read)
            dist_bytes_list.append(d_bytes)
            costs.append(cost)

        avg_recall = float(np.mean(recalls))
        avg_cost = float(np.mean(costs))
        avg_bytes = float(np.mean(bytes_read_list))
        avg_latency_ms = (time.time() - t0) * 1000.0 / num_queries
        score_db = 10.0 * np.log10(avg_cost)

        c8_cost_str = "N/A"
        saved_str = "N/A"
        if W in c8_results_dict:
            c8_cost = c8_results_dict[W]["cost"]
            c8_cost_str = f"{c8_cost/1024**2:6.2f} MB"
            saved_mb = (c8_cost - avg_cost) / (1024**2)
            saved_str = f"{saved_mb:6.2f} MB"

        print(f"{W:<5} | {avg_recall*100:5.2f}% | {c8_cost_str:<10} | {avg_cost/1024**2:6.2f} MB | {saved_str:<10} | {score_db:6.2f} dB | {avg_latency_ms:5.1f} ms")

        cpq16_results.append({
            "W": W,
            "recall": avg_recall,
            "cost": avg_cost,
            "bytes_read": avg_bytes,
            "score_db": score_db,
            "latency_ms": avg_latency_ms,
        })

    # Summary: Compute the 7-target score
    targets = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
    milestone_scores = []
    print(f"\n==========================================================================================")
    print(f"  FINAL COURSE SCORES (10 log10(cost)) ACROSS THE 7 RECALL MILESTONES")
    print(f"==========================================================================================")
    print(f"{'Target':<8} | {'Cheapest W':<10} | {'Recall':<8} | {'Cost':<12} | {'Score (dB)':<10}")
    print("-" * 55)

    for tgt in targets:
        best_entry = None
        for entry in cpq16_results:
            if entry["recall"] >= tgt:
                if best_entry is None or entry["cost"] < best_entry["cost"]:
                    best_entry = entry
        if best_entry is not None:
            milestone_scores.append(best_entry["score_db"])
            print(f">={tgt*100:4.1f}%  | W={best_entry['W']:<8} | {best_entry['recall']*100:5.2f}%  | {best_entry['cost']/1024**2:6.2f} MB   | {best_entry['score_db']:6.2f} dB")
        else:
            print(f">={tgt*100:4.1f}%  | MISSED (Penalized with Brute Force 98.5 dB)")
            milestone_scores.append(98.52)

    final_avg = float(np.mean(milestone_scores))
    print("-" * 55)
    print(f"FINAL AVERAGE SCORE: {final_avg:.2f} dB (Lower is better)")
    print(f"==========================================================================================")


if __name__ == "__main__":
    main()
