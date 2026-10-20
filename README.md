# Vector Database Project (Advanced Database Systems)

This repository contains the dataset generation pipeline and the reference vector database implementation for the Advanced Database Systems project.

---

## 1. Environment Setup

This project uses [`uv`](https://github.com/astral-sh/uv) for Python environment and package management.

### Prerequisites
- Python >= 3.11
- [`uv`](https://docs.astral.sh/uv/) installed (or active via Nix if using `direnv allow` / `nix develop`)
- Optional: NVIDIA GPU with CUDA for accelerated embedding generation

### Install Dependencies
Run:
```bash
uv sync
```

This synchronizes the virtual environment (`.venv`) with the required dependencies:
- **`numpy`**: Vector representation, memory-mapped array access, and numerical computations.
- **`torch`** & **`sentence-transformers`**: Embedding inference using the `minishlab/potion-base-2M` model (64-dimensional float32 vectors).
- **`requests`**: Downloading the OPUS OpenSubtitles dataset dump.

---

## 2. Generating Datasets

The dataset generation script is [`src/adb_project_generate_dataset.py`](src/adb_project_generate_dataset.py).

### Generate Training Set (20M rows)
Builds `OpenSubtitles_en_20M_sorted.txt` and `OpenSubtitles_en_20M_emb_64.dat`:
```bash
uv run python src/adb_project_generate_dataset.py --generate-train
```
*(Downloads the ~1.5 GB OPUS source dump `en.txt.gz` automatically on the first run if not already present).*

### Generate Held-Out Test Set
Builds `test_<seed>_<size>.txt` and `test_<seed>_<size>_emb_64.dat` (requires the training set files to exist):
```bash
uv run python src/adb_project_generate_dataset.py --generate-test \
    --test-seed 1234 \
    --test-start 30000000 \
    --test-size 500
```

### Generate Both in One Run (Recommended for Initial Setup)
Guarantees the test set is drawn strictly from sentences outside the training set:
```bash
uv run python src/adb_project_generate_dataset.py --generate-train --generate-test \
    --test-seed 1234 \
    --test-start 30000000 \
    --test-size 500
```

#### Key Script Options
- `--device {cpu,cuda}`: Force CPU or CUDA (auto-detects CUDA by default).
- `--model-batch-size <N>`: Batch size for model inference (default: `1024`).
- `--test-seed <INT>`: Random seed for held-out test sentence sampling.
- `--test-size <INT>`: Number of test queries to generate (default: `500`).
- `--test-start <INT>`: Unique-sentence offset before sampling test rows (default: `30000000`, 10M after train set).

---

## 3. Running & Testing Vector DB

The database interface and brute-force reference baseline are in [`src/vec_db.py`](src/vec_db.py).

### Quick Interface & Cost Self-Test
Runs a synthetic self-test (10,000 vectors, temporary database) to test interface correctness and cost reporting:
```bash
uv run python src/vec_db.py
```

### Testing Against the Real Dataset
In Python or an interactive notebook:
```python
import numpy as np
from src.vec_db import VecDB, recall_at_k, total_cost

# 1. Initialize VecDB (set new_db=True to build index)
db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)

# 2. Load test queries
test_size = 500
test_queries = np.memmap("test_1234_500_emb_64.dat", dtype=np.float32, mode="r", shape=(test_size, 64))

# 3. Retrieve top-10 neighbors (queries, tunable_parameter, top_k=10)
results, bytes_read, dist_bytes = db.retrieve(test_queries[:10], skip=1, top_k=10)
print(f"Bytes Read: {bytes_read:,} | Dist Bytes: {dist_bytes:,} | Total Cost: {total_cost(bytes_read, dist_bytes):,.0f}")
```