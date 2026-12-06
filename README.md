# Vector DB: Two-level Spilled IVF-PQ16

This repository contains the dataset generation pipeline and our vector index for the Advanced Database Systems project: a two-level spilled IVF index with 16-byte PQ codes read in stages, an int8 re-rank and a final expansion through each row's stored neighbours, in [`src/vec_db.py`](src/vec_db.py).

---

## 1. Environment Setup

This project uses [`uv`](https://github.com/astral-sh/uv) for Python environment and package management.

### Prerequisites
- Python >= 3.11
- [`uv`](https://docs.astral.sh/uv/) installed (or active via Nix if using `direnv allow` / `nix develop`)

### Install Dependencies
Run:
```bash
uv sync
```

This synchronizes the virtual environment (`.venv`) with the required dependencies:
- **`numpy`**: Arrays, file access and all the math.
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
*(Downloads the 2.9 GB OPUS source dump `en.txt.gz` automatically on the first run if not already present).*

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

## 3. The Index

The index is in [`src/vec_db.py`](src/vec_db.py). The docstring at the top of the file lists
the steps of a query, the index files and the bytes counted for each comparison.

- The second parameter of `retrieve_one` / `retrieve` is `search_width`: a list is opened when
  its center is at most `0.003 * search_width` farther from the query than the first opened list
  (plain distances, not squared). Larger values open more lists: higher recall, higher cost.
  The knob also sets the number of branches searched (`3 * search_width`), and from 75 on every
  scanned entry gets the first 8 bytes of its code instead of 4.
- Our 7 knob values: `7, 13, 19, 28, 40, 56, 76`.

### Index files
`VecDB(database_file_path=...)` looks for the index in the folder
`<database_file_path>.index/` next to the database file. If the folder already holds an
index, nothing is built. Otherwise `_build_index` builds it: about 81 minutes
and 2.6 GB of RAM for the lists and codes of the 20M database (6.9 GB counting the cached
database file), then about 15 minutes and 14 GB (counting the cached database file) for the
stored neighbours, measured on Linux. Our prebuilt index (21 files, about 4.4 GB, of which 1.28 GB is
the int8 copy of the database and 2.56 GB the 32 stored neighbours of every row) is in this repository through Git LFS, as `OpenSubtitles_en_20M_emb_64.dat.index/`.

Install [Git LFS](https://git-lfs.com) and run `git lfs install` before cloning. If you have
already cloned without it, run `git lfs pull`, otherwise the index files are only small text
pointers.

Put `OpenSubtitles_en_20M_emb_64.dat` in the root of the repository. If the database is
somewhere else or has another name, copy the index folder next to it as
`<database file name>.index/`, or pass the folder as `index_file_path`.

An index built by the previous version (whole 16-byte codes in `list_codes`, float32
`centres`) can be converted without rebuilding the lists and codes:
```bash
uv run python tools/upgrade_index.py --db OpenSubtitles_en_20M_emb_64.dat --remove-old
```

### Quick self-test
Builds the index on a random 10,000-row database and prints recall and cost for a few knob values:
```bash
uv run python src/vec_db.py
```

### Measuring recall and cost on the real data
```bash
# exact top-10 for a query set (once per set)
uv run python tools/make_data.py --set 1234 --queries test_1234_500_emb_64.dat
# recall, cost per query, time and memory for each knob value
uv run python tools/evaluate.py --db OpenSubtitles_en_20M_emb_64.dat --qset 1234 --knobs 7,13,19,28,40,56,76
```
`tools/build_profile.py` rebuilds the index and prints the time and peak memory of each build step (Linux).

### Trying it from Python
```python
import numpy as np
from src.vec_db import VecDB, total_cost

db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat")
queries = np.fromfile("test_1234_500_emb_64.dat", dtype=np.float32).reshape(-1, 64)
results, bytes_read, dist_bytes = db.retrieve(queries[:10], 40, top_k=10)
print(f"cost per query: {total_cost(bytes_read, dist_bytes) / 10:,.0f}")
```

---

## 4. Experiments

[`benchmarks/`](benchmarks/) holds the experiments behind the design, in the order we ran
them: data analysis, baselines, IVF with different codes, spilling, code accuracy, cheaper
list choice, methods from papers, adaptive probing, the single-level design, memory, scalar
quantization, two levels, uint8 top centers and the final tables. They simulate the
cost of each design without building a `VecDB`, and save slow results in `benchmarks/cache/`.
The papers behind the techniques are in [`papers/`](papers/).
```bash
cd benchmarks && uv run python run_all.py      # add --queries 50 for a quick check
```
