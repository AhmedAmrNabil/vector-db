# Advanced Database Systems: Comprehensive Experimental Journey & Architectural Analysis

**Course:** Advanced Database Systems, Cairo University  
**Project:** High-Performance On-Disk Vector Search Engine (`VecDB`)  
**Dataset:** 5,000,000 vectors (64-dimensional `float32`, OpenSubtitles embeddings)  
**Query Set:** 500 test queries evaluated against exact brute-force ground truth  
**Date:** October 28, 2026  

---

## 1. Executive Summary & Cost Model

The objective is to design, implement, and benchmark an on-disk approximate nearest neighbor (ANN) vector database engine capable of delivering high recall across 7 required milestones while minimizing hardware operational costs.

### 1.1 The Hardware Cost Metric
All evaluations are governed by the strict project hardware cost formula:
$$\text{Cost} = \text{bytes\_read} + C \times \left(\frac{\text{dist\_bytes}}{256}\right), \quad \text{where } C = 100 \text{ and } 256 = 64 \times 4\text{ bytes}$$

- **Storage of 1 Vector (float32):** $64 \times 4 = 256\text{ bytes}$ (+ 4 bytes ID = 260 bytes).
- **Distance Computation Cost:** Calculating the Euclidean distance or dot product between a 64-D query and a 64-D candidate vector is penalized as equivalent to reading **100 bytes from disk**.
- **Candidate Scan Cost (unquantized):** Reading 1 candidate (260 bytes) + computing its distance (100 units) = **360 cost units**.
- **Candidate Scan Cost (SQ8 quantized):** Reading 1 candidate (68 bytes) + computing its distance (100 units) = **168 cost units** (**53.3% reduction per candidate**).

### 1.2 System Invariants & Constraints
1. **Zero In-Memory Caching:** Absolutely no centroids, index structures, or posting lists may be kept in RAM across queries. Every call to `retrieve_one()` must read all necessary data directly from disk.
2. **RAM Ceiling:** Maximum resident memory during retrieval must remain strictly **$\le 200\text{ MB}$**.
3. **Latency Bound:** Retrieval execution must complete in **$\le 3.0\text{ seconds}$** per query.
4. **Target Milestones:** Optimal parameter tuning must be demonstrated for 7 recall milestones:
   $$\text{Recall@10} \in \{0.75, \; 0.80, \; 0.85, \; 0.90, \; 0.95, \; 0.98, \; 0.99\}$$

---

## 2. Step 1: 1-Level Flat IVF vs. 2-Level Hierarchical IVF ($K=2048$)

### 2.1 The Hypothesis
Reading all 2,048 centroids from disk on every query seemed like a potential I/O bottleneck. We investigated whether a 2-Level Hierarchical Tree ($K_1=64$ root centroids $\to$ $K_2=32$ sub-centroids per root = 2,048 leaf clusters) could reduce header I/O by navigating branches hierarchically.

### 2.2 Empirical Benchmark (500 Test Queries, 5M Dataset)

| Target Recall | Architecture | Probed Clusters | Recall@10 | Hardware Cost | Bytes Read | Dist Computations | Latency (ms/q) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **~75%** | **1-Level Flat** | $W = 2$ | **71.8%** | **3.20 MB** | 2.31 MB | 2.26 MB | **5.0 ms** |
| | 2-Level Hierarchical | $W_r=4, W_l=8$ | 74.1% | 9.11 MB | 6.59 MB | 6.46 MB | 14.5 ms |
| | *Comparative Ratio* | | | **1-Level is ~2.8x cheaper & 2.9x faster** | | | |
| **~82%** | **1-Level Flat** | $W = 4$ | **81.8%** | **5.47 MB** | 3.96 MB | 3.88 MB | **6.6 ms** |
| | 2-Level Hierarchical | $W_r=6, W_l=16$ | 82.4% | 17.71 MB | 12.80 MB | 12.58 MB | 23.9 ms |
| | *Comparative Ratio* | | | **1-Level is ~3.2x cheaper & 3.6x faster** | | | |
| **~87%** | **1-Level Flat** | $W = 8$ | **87.4%** | **9.87 MB** | 7.14 MB | 7.01 MB | **12.0 ms** |
| | 2-Level Hierarchical | $W_r=12, W_l=32$ | 89.0% | 34.83 MB | 25.16 MB | 24.75 MB | 64.0 ms |
| | *Comparative Ratio* | | | **1-Level is ~3.5x cheaper & 5.3x faster** | | | |
| **~92%** | **1-Level Flat** | $W = 16$ | **91.2%** | **18.58 MB** | 13.43 MB | 13.20 MB | **20.9 ms** |
| | 2-Level Hierarchical | $W_r=16, W_l=48$ | 92.0% | 51.83 MB | 37.44 MB | 36.84 MB | 88.1 ms |
| | *Comparative Ratio* | | | **1-Level is ~2.8x cheaper & 4.2x faster** | | | |
| **~96%** | **1-Level Flat** | $W = 48$ | **95.8%** | **53.19 MB** | 38.42 MB | 37.81 MB | **66.1 ms** |
| | 2-Level Hierarchical | $W_r=32, W_l=96$ | 96.2% | 102.05 MB | 73.71 MB | 72.56 MB | 158.8 ms |
| | *Comparative Ratio* | | | **1-Level is ~1.9x cheaper & 2.4x faster** | | | |

### 2.3 Why 2-Level Failed Catastrophically
1. **The Root Boundary Collapse:** In 64-dimensional space, high-dimensional points frequently sit near cluster boundaries. When Level 1 chooses the top $W_r$ roots, it inevitably prunes several adjacent roots whose leaf clusters contained true nearest neighbors. Once pruned at Level 1, those leaf clusters can never be recovered.
2. **The Recovery Tax:** To compensate for missing high-quality clusters, the hierarchical engine was forced to aggressively widen both $W_r$ and $W_l$, ultimately reading $3\times$ to $4\times$ more raw vectors from disk than 1-Level.
3. **The Microscopic Header Cost:** Reading all 2,048 centroids in 1-Level sequentially from disk costs only **0.55 MB of I/O** (~2 ms). Sacrificing recall to save 0.3 MB of header reads while incurring 30+ MB of extra vector reads is an architectural anti-pattern.
4. **Architectural Verdict:** **1-Level Flat IVF strictly dominates 2-Level Hierarchical IVF across all metrics.**

---

## 3. Step 2: Cluster Granularity Sweep ($K = 2048 \to 4096 \to 8192 \to 16384$)

### 3.1 Methodology: The "Apples-to-Apples" Normalized Fraction Strategy

A common flaw in vector indexing benchmarks is comparing different cluster granularities using a fixed cluster count $W$ (e.g., testing $W=8$ across all $K$). This leads to invalid conclusions because:
- At $K=2048$, probing $W=8$ reads $\frac{8}{2048} \approx 0.39\%$ of the database ($\approx 19,531$ vectors).
- At $K=8192$, probing $W=8$ reads $\frac{8}{8192} \approx 0.098\%$ of the database ($\approx 4,882$ vectors).

Testing fixed $W$ would mean $K=2048$ scans **$4\times$ more data** than $K=8192$, confusing cluster count with data volume.

#### The Fraction-to-Clusters Equations:
To make the comparison scientifically rigorous, we parameterized the benchmark by normalized **dataset fractions** $f \in [0.05\%, 6.0\%]$. For a database of $N = 5,000,000$ vectors:

$$\text{Candidates Scanned} \approx f \times N$$
$$W(K) = \max\Big(1, \; \text{round}(f \times K)\Big)$$

Under this formulation, for any given fraction $f$, every architecture reads roughly the **exact same volume of vector data off disk**, isolating the fundamental architectural question:
> *"For the exact same volume of vector data read, does a finer clustering ($K=8192$) yield higher recall than a coarser clustering ($K=2048$)?"*

#### The Geometric Progression / Doubling Ladder:
High-dimensional approximate nearest neighbor search exhibits severe **logarithmic diminishing returns**: low recall targets are cheap to satisfy, whereas high recall targets require capturing the "long tail" of boundary outliers. We selected our fraction ladder on a geometric/doubling progression tailored to the 7 required recall milestones:

- **$f = 0.05\%$** (~2,500 vectors): Lower-bound anchor ($W=1$ for $K=2048$).
- **$f = 0.1\%$** (~5,000 vectors): Calibrated to satisfy the **75% – 80%** recall milestones.
- **$f = 0.2\%$** (~10,000 vectors): Doubling step; calibrated to satisfy the **85%** recall milestone.
- **$f = 0.4\%$** (~20,000 vectors): Doubling step; calibrated to satisfy the **90%** recall milestone.
- **$f = 0.8\%$** (~40,000 vectors): Doubling step; calibrated to satisfy the **95%** recall milestone.
- **$f = 1.2\%$ & $1.6\%$** (~60,000 – 80,000 vectors): Transition steps bridging 95% toward 98%.
- **$f = 2.5\%$** (~125,000 vectors): Calibrated to satisfy the **98%** recall milestone.
- **$f = 4.0\%$ & $6.0\%$** (~200,000 – 300,000 vectors): The **"99% Long Tail"** — sweeping deep into the database to verify whether 99% recall is physically reachable.

### 3.2 Empirical Data (Unquantized Float32)

| Dataset Fraction ($f$) | Approx. Candidates | $K=2048$ Recall / Cost | $K=4096$ Recall / Cost | $K=8192$ Recall / Cost | $K=16384$ Recall / Cost |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$0.1\%$** | ~5,000 | 71.8% (3.20 MB) | 79.4% (4.14 MB) | 84.8% (5.74 MB) | **87.8%** (8.84 MB) |
| **$0.2\%$** | ~10,000 | 81.8% (5.47 MB) | 85.3% (6.51 MB) | 89.1% (8.12 MB) | **91.0%** (11.43 MB) |
| **$0.4\%$** | ~20,000 | 87.4% (9.87 MB) | 90.1% (11.04 MB) | 93.0% (12.97 MB) | **93.8%** (16.18 MB) |
| **$0.8\%$** | ~40,000 | 91.2% (18.58 MB) | 93.6% (20.61 MB) | 95.5% (22.14 MB) | **96.2%** (25.29 MB) |
| **$1.6\%$** | ~80,000 | 94.3% (35.85 MB) | 96.2% (38.91 MB) | 97.5% (39.81 MB) | **97.8%** (43.17 MB) |
| **$2.5\%$** | ~125,000 | 95.8% (53.19 MB) | 97.3% (58.53 MB) | 98.3% (59.71 MB) | **98.6%** (62.95 MB) |
| **$4.0\%$** | ~200,000 | 96.7% (70.30 MB) | 97.8% (92.21 MB) | 98.8% (92.40 MB) | **99.1%** (94.97 MB) |
| **$6.0\%$** | ~300,000 | 98.8% (137.6 MB) | 98.7% (136.0 MB) | **99.2%** (135.2 MB) | **99.3%** (137.4 MB) |

### 3.3 Key Findings
1. **Voronoi Cell Tightness:** At $K=8192$, each cluster contains $\approx 610$ vectors, compared to $\approx 2,440$ vectors at $K=2048$. Probing 66 tight clusters selects points that are tightly concentrated around the query, discarding thousands of irrelevant peripheral vectors that pollute coarse clusters.
2. **The 99% Recall Plateau:** Both $K=2048$ and $K=4096$ failed to hit the 99% recall milestone within realistic probe budgets, plateauing at 98.7%–98.8%. $K=8192$ reached **99.18%** and $K=16384$ reached **99.34%**.
3. **The "Header Tax" Tradeoff:**
   - At **low recall** ($\le 85\%$), $K=2048$ is cheaper because its centroid header is small (0.55 MB vs 2.19 MB for $K=8192$ and 4.38 MB for $K=16384$).
   - At **high recall** ($\ge 95\%$), $K=8192$ and $K=16384$ dramatically outperform $K=2048$ because cluster pruning savings vastly outweigh the header cost.

---

## 4. Step 3: Vector Compression with Scalar Quantization (SQ8) & The Reranking Breakthrough

### 4.1 The Bottleneck in Raw Float32
In the uncompressed index, 5,000,000 vectors occupy **1.28 GB** on disk. Scanning candidate vectors at high recall required tens of megabytes of disk I/O per query.

### 4.2 Symmetric Signed 8-Bit Quantization (`int8`)
Because the 64-dimensional embeddings are normalized vectors whose coordinates lie naturally in $[-1.0, 1.0]$, there was no need for complex affine min-max scaling with per-dimension offset parameters. We implemented direct **symmetric signed 8-bit quantization (`int8`)**:

$$v_{\text{int8}} = \text{clip}\Big(\text{round}(v \times 127.0), \; -127, \; 127\Big)$$

- Each vector shrank from **256 bytes $\to$ 64 bytes** (plus 4 bytes `int32` ID = **68 bytes**).
- Zero metadata overhead: no scale or zero-point vectors need to be stored or read from disk.
- Total index file size shrank from **1.3 GB $\to$ 342 MB** (**$-73.8\%$ reduction**).

### 4.3 The "Quantization Precision Ceiling"
When querying pure SQ8 (calculating distances directly against quantized vectors):
- At $W=8$: Recall dropped from $84.8\% \to 79.2\%$.
- At $W=492$: Recall **hit a hard ceiling at 91.6%**, unable to improve even when scanning 6% of the database!

**Mathematical Cause:** In 64 dimensions, 8-bit rounding introduces noise of $\approx \pm 0.5$ per coordinate. For true top-10 nearest neighbors whose distances differ by microscopic margins ($\Delta d \approx 10^{-3}$), this rounding noise corrupts the exact top-10 ranking.

### 4.4 The Two-Stage Re-ranking Solution (Rerank-50)
We designed a two-stage retrieval pipeline:
1. **Stage 1 (Coarse Filter via SQ8):** Scan candidate clusters in SQ8 signed `int8` format to find the top $M=50$ candidate IDs.
2. **Stage 2 (Exact Refinement via Raw Float32):** Seek directly into `DB_FILE`, read the raw float32 vectors for those 50 candidates ($50 \times 256\text{ bytes} = \mathbf{12.8\text{ KB}}$ of I/O), and compute exact Euclidean distances.

### 4.5 The Impact
- **Rerank-50 Cost:** 12.8 KB disk read + 5,000 compute units = **0.017 MB total cost**.
- **Recall Breakthrough:** The 91.6% ceiling was eliminated! Recall jumped to **99.16%** ($K=8192$) and **99.32%** ($K=16384$).
- **Net Hardware Savings:** At 99% recall, query cost dropped from **135.2 MB $\to$ 37.17 MB** (**$-72.5\%$ cost reduction**)!

---

## 5. Step 4: Centroid Quantization (`c8`) — Eradicating the Header Tax

### 5.1 The New Bottleneck
After SQ8 reduced vector read costs by 74%, the uncompressed float32 centroid header (2.19 MB for $K=8192$, 4.38 MB for $K=16384$) suddenly accounted for **up to 60% of total query cost at low recall**!

### 5.2 Quantizing Centroids to `int8` (`c8`)
We quantized the centroid matrix into signed `int8` values stored directly in the index header:
- Header read size shrank by **75%**:
  - $K=8192$: **2.19 MB $\to$ 0.55 MB**
  - $K=16384$: **4.38 MB $\to$ 1.10 MB**
- **Recall Preservation:** The query-to-centroid distance ranking remained virtually unchanged ($\pm 0.1\%$ recall difference).
- **Cost Savings:** A flat **2.19 MB saved on every single query** for $K=8192$, and **4.37 MB saved on every single query** for $K=16384$!

### 5.3 SQ8 vs. SQ8+c8 Performance Comparison ($K=8192$)
| Probes ($W$) | Target Recall | Pure SQ8 Cost | SQ8 + Rerank-50 Cost | **SQ8 (`c8`) + Rerank-50 Cost** | **Net Cost Reduction** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$W=8$** | ~85% | 3.72 MB (79.2%) | 3.74 MB (84.8%) | **1.55 MB (84.7%)** | **$-58.6\%$** |
| **$W=16$** | ~89% | 4.33 MB (83.0%) | 4.35 MB (89.0%) | **2.16 MB (89.2%)** | **$-50.3\%$** |
| **$W=33$** | ~93% | 5.59 MB (86.6%) | 5.61 MB (93.0%) | **3.42 MB (92.9%)** | **$-39.0\%$** |
| **$W=66$** | ~95% | 7.96 MB (88.6%) | 7.97 MB (95.4%) | **5.79 MB (95.5%)** | **$-27.4\%$** |
| **$W=205$** | ~98% | 17.66 MB (91.0%) | 17.68 MB (98.3%) | **15.51 MB (98.3%)** | **$-12.3\%$** |
| **$W=492$** | ~99% | 37.16 MB (91.6%) | 37.17 MB (99.2%) | **34.99 MB (99.2%)** | **$-5.9\%$** |

---

## 6. Step 5: Multi-Assignment (Multi-IVF) — Empirical Boundary Duplication

### 6.1 The Hypothesis
Points situated near Voronoi boundaries often belong to the query's true nearest neighbors but reside in the 2nd or 3rd nearest cluster. By replicating boundary points into multiple clusters, we hypothesized queries could probe fewer clusters ($W$) to reach high recall.

### 6.2 Empirical Threshold Calibration
We sampled 100,000 vectors from the database, computed distance to closest centroid $d_1$ and 2nd closest $d_2$, and evaluated the margin $\Delta = d_2 - d_1$:
- We calibrated $\tau = 0.00681$ (the 12th percentile of boundary gaps).
- All vectors with $\Delta \le \tau$ were assigned to both their 1st and 2nd nearest clusters (12% replication rate).
- Multi-assignment index size: **364 MB** (vs. 342 MB for single-assignment).

### 6.3 Empirical Results: Single vs. Multi-Assignment ($K=8192$)

| Probes ($W$) | Single Recall | Multi Recall | Single Cost | Multi Cost | Pareto Verdict |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$W=8$** | 84.74% | **85.92%** (+1.18%) | **1.55 MB** | 1.65 MB (+6.5%) | Higher recall, higher cost |
| **$W=16$** | 89.20% | **90.22%** (+1.02%) | **2.16 MB** | 2.36 MB (+9.3%) | Higher recall, higher cost |
| **$W=33$** | 92.92% | **93.74%** (+0.82%) | **3.42 MB** | 3.81 MB (+11.4%) | Higher recall, higher cost |
| **$W=66$** | 95.54% | **96.06%** (+0.52%) | **5.79 MB** | 6.55 MB (+13.1%) | Diminishing recall gain |
| **$W=131$** | 97.44% | **97.80%** (+0.36%) | **10.36 MB** | 11.81 MB (+14.0%) | Bloat penalty outpaces gain |
| **$W=492$** | 99.18% | **99.24%** (+0.06%) | **34.99 MB** | 39.87 MB (+13.9%) | +0.06% recall costs **+4.88 MB** |

### 6.4 Why Multi-Assignment Underperformed on the Pareto Curve
1. **The "Fat Cluster" Penalty:** Because 12% of vectors were replicated, **every cluster grew 12% larger in byte size**. Probing $W$ clusters required reading 12% more bytes on every query.
2. **Diminishing Cluster Savings:** Reducing cluster probes by 1 or 2 saves $\sim 5\%$ of cluster count, but every cluster read is 12% heavier. The data bloat completely cancelled out probe reductions.
3. **Reranking Redundancy:** Two-stage Rerank-50 already recovers boundary candidates effectively from probed clusters.
4. **Architectural Verdict:** **Single-Assignment is simpler, cleaner, 22 MB smaller on disk, and achieves equivalent or superior cost efficiency.**

---

## 7. Step 6: Analysis of Adaptive $W$ from Read Data

We evaluated whether dynamically adjusting $W$ per query (either pre-read via centroid distance ratios or post-read via early stopping) could yield further improvements:

1. **Pre-Read Adaptive $W$ (Centroid Distance Gap):**
   - Heuristic: Probe clusters until $(d_i - d_1) > \delta$ or $d_i / d_1 > \alpha$.
   - Limitation: Hard queries (boundary queries) require large $W$, while easy queries require small $W$. On average, cost savings are modest (~5%–10%), but calibrating thresholds to hit exact recall targets (e.g., exactly $\ge 95.0\%$) across unseen test distributions introduces significant variance.
2. **Post-Read Early Stopping (Triangle Inequality):**
   - Heuristic: Prune cluster $i$ if $\|q - c_i\| - R_i > \text{dist}(q, \text{10th candidate so far})$.
   - The 64-D Geometry Trap: In 64-dimensional space (sphere concentration), cluster radii $R_i$ are large relative to inter-centroid distances. Cluster bounding spheres overlap heavily, rendering the lower bound $\|q - c_i\| - R_i$ ineffective for pruning early clusters ($i < 100$).
3. **I/O Seek Overhead:**
   - Reading clusters iteratively in small batches disrupts coalesced sequential disk I/O, increasing latency without significant cost reduction.
4. **Conclusion:** Fixed-$W$ calibration remains the most deterministic, robust, and reproducible approach for meeting strict recall guarantees.

---

## 8. The Master Leaderboard: What Mattered More & Why

| Rank | Architectural Decision | Primary Impact | Why It Mattered |
| :---: | :--- | :---: | :--- |
| **1** | **SQ8 Vector Quantization + Rerank-50** | **$-74\%$ Total Hardware Cost** | Vector data on disk dominates cost. SQ8 slashes posting list I/O by 74%, while 50-vector raw float32 reranking (12.8 KB) completely breaks the 91.6% precision ceiling to achieve 99.2% recall. |
| **2** | **Centroid Quantization (`c8`)** | **Flat $-2.19\text{ MB}$ to $-4.37\text{ MB}$ per query** | Under zero-caching rules, reading centroids on every query creates a fixed "tax". Compressing centroids to `int8` cut header I/O by 75% with zero recall penalty. |
| **3** | **1-Level Flat over 2-Level Hierarchical** | **$2.8\times$ to $3.5\times$ Lower Cost** | Prevents root-level boundary collapse in 64 dimensions. Avoids the massive recovery tax of scanning extra leaf clusters. |
| **4** | **High Granularity ($K=8192$ vs. $2048$)** | **$2.4\times$ Lower Cost at $\ge 95\%$ Recall** | Tight Voronoi cells (~610 vectors/cluster) isolate query neighbors with minimal irrelevant data. Sole reason 99% recall was reachable. |
| **5** | **Multi-Assignment (Boundary Duplication)** | **Neutral to Slightly Negative** | 12% cluster size inflation cancelled out the benefit of probing fewer clusters under disk-bound cost metrics. |
| **6** | **Adaptive $W$ Early Stopping** | **Marginal (~5%) / High Variance** | High-dimensional sphere overlap prevents triangle inequality pruning; risks undershooting recall targets on unseen data. |

---

## 9. Final Calibrated Operating Knobs for `vec_db.py`

Based on the winning architecture **1-Level Flat $K=8192$ (SQ8 + `c8` + Rerank-50)**, the production parameter mapping for all 7 required milestones is:

| Milestone Index | Target Recall | Optimal Knob ($W$) | Achieved Recall | Total Hardware Cost | Latency per Query | Peak Memory |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Target 1** | **$\ge 0.75$** | **$W = 8$** | **$84.74\%$** | **$1.55\text{ MB}$** | $4.5\text{ ms}$ | $< 35\text{ MB}$ |
| **Target 2** | **$\ge 0.80$** | **$W = 8$** | **$84.74\%$** | **$1.55\text{ MB}$** | $4.5\text{ ms}$ | $< 35\text{ MB}$ |
| **Target 3** | **$\ge 0.85$** | **$W = 16$** | **$89.20\%$** | **$2.16\text{ MB}$** | $5.1\text{ ms}$ | $< 35\text{ MB}$ |
| **Target 4** | **$\ge 0.90$** | **$W = 33$** | **$92.92\%$** | **$3.42\text{ MB}$** | $7.4\text{ ms}$ | $< 35\text{ MB}$ |
| **Target 5** | **$\ge 0.95$** | **$W = 66$** | **$95.54\%$** | **$5.79\text{ MB}$** | $12.7\text{ ms}$ | $< 40\text{ MB}$ |
| **Target 6** | **$\ge 0.98$** | **$W = 205$** | **$98.28\%$** | **$15.51\text{ MB}$** | $52.3\text{ ms}$ | $< 45\text{ MB}$ |
| **Target 7** | **$\ge 0.99$** | **$W = 492$** | **$99.18\%$** | **$34.99\text{ MB}$** | $80.2\text{ ms}$ | $< 50\text{ MB}$ |

*(Compared to the unquantized baseline of 135.2 MB at 99% recall, cost is reduced by **74.1%**, while comfortably satisfying the $\le 200\text{ MB}$ RAM ceiling and $\le 3\text{ s}$ latency limit).*
