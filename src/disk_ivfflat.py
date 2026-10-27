import os
import time
import numpy as np

DIMENSION = 64
TRAIN_EMBEDDINGS_FILE = "OpenSubtitles_en_20M_emb_64.dat"


class DiskIVFFlat:
    def __init__(self, d: int = DIMENSION, nlist: int = 4096, index_dir: str = "."):
        self.d = d
        self.nlist = nlist
        self.index_dir = index_dir

        self.centroids_path = os.path.join(index_dir, f"centroids_nlist_{nlist}.bin")
        self.offsets_path = os.path.join(index_dir, f"offsets_nlist_{nlist}.bin")
        self.postings_path = os.path.join(index_dir, f"ivf_postings_nlist_{nlist}.bin")

        self.centroids = None
        self.offsets = None
        self.list_sizes = None

    def train_centroids(
        self, db_memmap: np.memmap, num_samples: int = None, max_iters: int = 20
    ):
        """Trains spherical centroids on a sampled subset and saves to disk."""
        if num_samples is None:
            num_samples = min(len(db_memmap), max(256 * self.nlist, 500_000))

        print(
            f"[Train] Sampling {num_samples:,} vectors to train {self.nlist} centroids..."
        )
        rng = np.random.default_rng(42)
        sample_indices = np.sort(
            rng.choice(len(db_memmap), size=num_samples, replace=False)
        )
        train_data = np.array(db_memmap[sample_indices], dtype=np.float32)

        init_c = rng.choice(num_samples, size=self.nlist, replace=False)
        self.centroids = train_data[init_c].copy()

        for it in range(max_iters):
            t0 = time.time()
            new_centroids = np.zeros_like(self.centroids, dtype=np.float64)
            counts = np.zeros(self.nlist, dtype=np.int64)

            for i in range(0, num_samples, 65536):
                batch = train_data[i : i + 65536]
                labels = np.argmax(batch @ self.centroids.T, axis=1)
                np.add.at(new_centroids, labels, batch)
                np.add.at(counts, labels, 1)

            empty = counts == 0
            if np.any(empty):
                reseed = rng.choice(num_samples, size=np.sum(empty), replace=False)
                new_centroids[empty] = train_data[reseed]
                counts[empty] = 1

            norms = np.maximum(
                np.linalg.norm(new_centroids, axis=1, keepdims=True), 1e-12
            )
            self.centroids = (new_centroids / norms).astype(np.float32)
            print(f"  Iteration {it+1}/{max_iters} complete ({time.time() - t0:.2f}s)")

        # Persist centroids directly to disk
        self.centroids.tofile(self.centroids_path)
        print(f"[Train] Centroids saved to {self.centroids_path}")

    def build_and_write_index(self, db_memmap: np.memmap, batch_size: int = 131072):
        """
        Two-pass index builder that stores contiguous posting lists and offsets to disk.
        """
        n_total = len(db_memmap)
        print(
            f"[Build] Pass 1: Assigning {n_total:,} vectors to compute posting list sizes..."
        )

        labels_mm = np.memmap(
            "temp_labels.bin", dtype=np.int32, mode="w+", shape=(n_total,)
        )
        self.list_sizes = np.zeros(self.nlist, dtype=np.int64)

        centroids_t = self.centroids.T
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            batch = db_memmap[start:end]
            batch_labels = np.argmax(batch @ centroids_t, axis=1)
            labels_mm[start:end] = batch_labels
            np.add.at(self.list_sizes, batch_labels, 1)

        # Offsets denote starting vector positions
        self.offsets = np.zeros(self.nlist + 1, dtype=np.int64)
        self.offsets[1:] = np.cumsum(self.list_sizes)

        # Persist offsets to disk
        self.offsets.tofile(self.offsets_path)
        print(f"[Build] Offsets saved to {self.offsets_path}")

        print(
            f"[Build] Pass 2: Writing contiguous posting lists to {self.postings_path}..."
        )
        entry_dtype = np.dtype([("id", np.uint32), ("vec", np.float32, (self.d,))])
        postings_mm = np.memmap(
            self.postings_path, dtype=entry_dtype, mode="w+", shape=(n_total,)
        )

        current_ptrs = self.offsets[:-1].copy()

        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            batch_data = db_memmap[start:end]
            batch_lbls = labels_mm[start:end]
            batch_ids = np.arange(start, end, dtype=np.uint32)

            for c_id in np.unique(batch_lbls):
                mask = batch_lbls == c_id
                cnt = np.sum(mask)
                ptr = current_ptrs[c_id]
                postings_mm["id"][ptr : ptr + cnt] = batch_ids[mask]
                postings_mm["vec"][ptr : ptr + cnt] = batch_data[mask]
                current_ptrs[c_id] += cnt

        postings_mm.flush()
        del postings_mm
        del labels_mm
        if os.path.exists("temp_labels.bin"):
            os.remove("temp_labels.bin")
        print("[Build] Index construction complete and flushed to disk.")


def cold_search(query, nlist, nprobe, k=10, d=64, index_dir="."):
    """One query, everything read from disk inside this call.
    Returns (ids, bytes_read, dist_bytes) as required by retrieve_one."""
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    nprobe = max(1, min(int(nprobe), nlist))

    centroids_path = os.path.join(index_dir, f"centroids_nlist_{nlist}.bin")
    offsets_path = os.path.join(index_dir, f"offsets_nlist_{nlist}.bin")
    postings_path = os.path.join(index_dir, f"ivf_postings_nlist_{nlist}.bin")

    bytes_read = 0

    # 1. centroids: nlist * d * 4 bytes, counted
    centroids = np.fromfile(centroids_path, dtype=np.float32).reshape(nlist, d)
    bytes_read += centroids.nbytes
    cscores = centroids @ q  # nlist distance computations
    probed = np.argpartition(cscores, -nprobe)[-nprobe:]

    # 2. offsets: (nlist + 1) * 8 bytes, counted
    offsets = np.fromfile(offsets_path, dtype=np.int64)
    bytes_read += offsets.nbytes

    # 3. read the probed posting lists
    entry_dtype = np.dtype([("id", np.uint32), ("vec", np.float32, (d,))])
    entry_bytes = entry_dtype.itemsize  # 260
    ids_list, vecs_list = [], []
    total_scanned = 0

    with open(postings_path, "rb") as f:
        for cid in probed:
            start, end = int(offsets[cid]), int(offsets[cid + 1])
            count = end - start
            if count <= 0:
                continue
            f.seek(start * entry_bytes)
            raw = f.read(count * entry_bytes)
            bytes_read += len(raw)  # count what was actually read
            chunk = np.frombuffer(raw, dtype=entry_dtype)
            ids_list.append(chunk["id"])
            vecs_list.append(chunk["vec"])
            total_scanned += count

    # every candidate and every centroid is compared as a full float32 vector
    dist_bytes = (nlist + total_scanned) * d * 4

    if not ids_list:
        return [], int(bytes_read), int(dist_bytes)

    ids = np.concatenate(ids_list).astype(np.int64)
    scores = np.concatenate(vecs_list) @ q  # dot product (vectors are unit norm)

    # 4. top-k with ties broken by lower id
    kk = min(k, len(scores))
    kth = np.partition(scores, -kk)[-kk]  # k-th largest score
    sel = np.flatnonzero(scores >= kth)  # top-k plus anything tied with the cutoff
    order = np.lexsort((ids[sel], -scores[sel]))[:kk]
    top_ids = ids[sel][order]

    return [int(i) for i in top_ids], int(bytes_read), int(dist_bytes)
