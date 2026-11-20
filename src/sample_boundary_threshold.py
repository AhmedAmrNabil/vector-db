"""
sample_boundary_threshold.py -- Analyze boundary gap distribution to find the optimal
threshold for Multi-Assignment (Multi-IVF) on K=8,192.

Takes a random sample of 50,000 vectors, computes similarities to the top-2 centroids,
and prints the exact percentile thresholds corresponding to 5%, 8%, 10%, 12%, 15%, 20%
vector duplication.
"""

import os
import time
import struct
import json
import numpy as np
import torch
from typing import Tuple
DIMENSION = 64
FLOAT32_SIZE = 4
ROW_BYTES = DIMENSION * FLOAT32_SIZE

DATA_DIR = "/home/omar/vector-db/src"
DB_FILE = os.path.join(DATA_DIR, "OpenSubtitles_en_20M_emb_64.dat")
INDEX_FILE = os.path.join(DATA_DIR, "index_1level_K8192.bin")


def get_num_records(filepath: str) -> int:
    return os.path.getsize(filepath) // ROW_BYTES


def load_centroids(index_file: str) -> Tuple[int, np.ndarray]:
    """Reads centroids from unquantized 1-Level IVF index."""
    with open(index_file, "rb") as f:
        k_bytes = f.read(4)
        K = struct.unpack("<i", k_bytes)[0]
        c_bytes = f.read(K * DIMENSION * FLOAT32_SIZE)
        centroids = np.frombuffer(c_bytes, dtype=np.float32).reshape(K, DIMENSION)
    return K, centroids


def analyze_boundary_distribution(sample_size: int = 50_000):
    t0 = time.time()
    num_records = get_num_records(DB_FILE)
    print(f"Loading centroids from {os.path.basename(INDEX_FILE)}...")
    K, centroids = load_centroids(INDEX_FILE)
    print(f"Loaded {K} centroids.")

    print(f"Sampling {sample_size:,} random vectors from {num_records:,} vectors in DB...")
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(num_records, size=sample_size, replace=False)
    db_mm = np.memmap(DB_FILE, dtype=np.float32, mode="r", shape=(num_records, DIMENSION))
    sample_vectors = db_mm[sample_indices]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Computing top-2 centroid similarities on {device}...")

    c_tensor = torch.tensor(centroids, dtype=torch.float32, device=device)
    batch_t = torch.tensor(sample_vectors, dtype=torch.float32, device=device)

    # sim shape: (sample_size, K)
    sim = torch.matmul(batch_t, c_tensor.T)
    top2_sim, top2_idx = torch.topk(sim, k=2, dim=1)

    # Top-1 and Top-2 similarities
    s1 = top2_sim[:, 0].cpu().numpy()
    s2 = top2_sim[:, 1].cpu().numpy()
    gaps = s1 - s2  # Delta s
    ratios = s2 / np.maximum(s1, 1e-9)

    print(f"Analysis completed in {time.time()-t0:.2f}s!\n")

    percentiles = [5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0]
    print("=" * 80)
    print(f"{'Duplication Target':<20} | {'Gap Threshold (s1-s2)':<22} | {'Ratio Threshold (s2/s1)':<24} | {'Est. Index Size':<15}")
    print("=" * 80)

    base_index_mb = 342.0  # Current single-assignment SQ8 index size in MB

    results_table = []
    for p in percentiles:
        gap_thresh = float(np.percentile(gaps, p))
        ratio_thresh = float(np.percentile(ratios, 100.0 - p))
        extra_vectors = int(num_records * (p / 100.0))
        est_size_mb = base_index_mb + (extra_vectors * 68) / (1024**2)

        results_table.append({
            "percentile": p,
            "gap_threshold": gap_thresh,
            "ratio_threshold": ratio_thresh,
            "extra_vectors": extra_vectors,
            "estimated_index_mb": est_size_mb,
        })

        tag = " <-- RECOMMENDED" if p == 12.0 else ""
        print(f"Duplicate {p:4.1f}% of data | gap <= {gap_thresh:8.5f}          | ratio >= {ratio_thresh:8.5f}           | {est_size_mb:6.1f} MB{tag}")

    print("=" * 80)
    print("\nHow to use:")
    print("  To duplicate ~12% of boundary vectors (safest balance of recall and file size):")
    gap_12 = float(np.percentile(gaps, 12.0))
    print(f"  --> Use rule: if (s1 - s2) <= {gap_12:.5f}: assign to both Cluster 1 and Cluster 2.")

    # Save to JSON for downstream index builder
    out_json = os.path.join(DATA_DIR, "boundary_thresholds.json")
    with open(out_json, "w") as f:
        json.dump({
            "sample_size": sample_size,
            "K": K,
            "percentiles": results_table,
            "recommended_threshold_12pct": gap_12,
        }, f, indent=2)
    print(f"\nSaved threshold calibration data to {out_json}")


if __name__ == "__main__":
    from typing import Tuple
    analyze_boundary_distribution()
