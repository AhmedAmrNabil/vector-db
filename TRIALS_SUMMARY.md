# Vector index trials: summary and recommendation

Three designs, each on its own branch with a full `RESULTS.md`:

| branch | design in one line |
|---|---|
| `trial/ivf-flat` | k-means clusters; scan the probed clusters exactly from the database file |
| `trial/ivf-pq-rerank` | same clusters + 8-byte residual PQ codes; ADC scan, exact re-rank of the best 2.5% |
| `trial/two-level-ivf-pq` | trial 2 with a two-level coarse layer (256 top centroids → only some branches' fine centroids are read) |

**Recommendation: trial 3 (`trial/two-level-ivf-pq`).** It is the cheapest at every recall target, on both
1M and 20M, and on all query sets once the knobs are tuned for that set. Its lead grows with database size.

## Scores (spec formula: mean over the 7 targets of 10·log10(cost per query); lower is better)

Knob values were tuned on the **real** query set (the 500 held-out sentences from the official generator,
`test_1234_500`), with a +0.004 recall margin. `far` and `near` are synthetic stress sets (see "Query sets" below).

| | trial 1 IVF-flat | trial 2 IVF-PQ | **trial 3 two-level IVF-PQ** |
|---|---|---|---|
| **20M, real** | 74.78 ¹ | 69.25 | **66.75** |
| 20M, far | 80.76 ¹ | 72.66 | 74.17 ² |
| 20M, near | 74.71 ¹ | 68.17 | **66.43** |
| 20M, far (knobs tuned on far, 200-query grid) | — | 71.65 | **70.29** |
| **1M, real** | 70.07 | 62.79 | **61.61** |
| 1M, far | 73.23 | 68.99 ² | **64.02** |
| 1M, near | 69.72 | 62.56 | **61.58** |

¹ Trial 1 on 20M is the exact offline recall/cost curve on all 500 queries. IVF-flat recall is exactly
"true neighbours inside probed clusters", so it can be computed directly. `eval.py` on 100 queries per set
matched it exactly; a full run would take hours.
² A single miss of the 0.99 target (by 0.001 / 0.002) costs ≈ 4.2 points. Trial 3 missed it on 20M-far,
trial 2 on 1M-far. With knobs tuned on far (row 4), trial 3 is ahead.

Your notes' form (sum of log10) is exactly 0.7 × the spec score, so the ranking is the same (e.g. 61.614 → 43.129).

## Cost per query at each target (20M, real queries)

| target | trial 1 | trial 2 | trial 3 | trial 3 vs trial 2 |
|---|---|---|---|---|
| 0.75 | 8.22e6 | 2.30e6 | **1.14e6** | 2.0× cheaper |
| 0.80 | 9.32e6 | 2.87e6 | **1.34e6** | 2.1× |
| 0.85 | 1.14e7 | 3.67e6 | **1.90e6** | 1.9× |
| 0.90 | 1.69e7 | 5.86e6 | **3.68e6** | 1.6× |
| 0.95 | 3.62e7 | 1.20e7 | **7.30e6** | 1.6× |
| 0.98 | 9.84e7 | 2.73e7 | **1.74e7** | 1.6× |
| 0.99 | 4.22e8 | 6.48e7 | **3.88e7** | 1.7× |

Brute force is 7.12e9. At 0.99, trial 3 is about 180× cheaper than brute force.

1M, real (for reference): trial 1 2.24e6 … 9.35e7, trial 2 6.97e5 … 7.31e6, trial 3 4.81e5 … 7.16e6 (full tables in each branch).

## Build, size, limits, complexity

| | trial 1 | trial 2 | trial 3 |
|---|---|---|---|
| build time 1M ³ | 66 s (K = 4096) | 44–184 s (K = 1024) | 117 s (K = 4096) |
| build time 20M ³ | 1169 s (K = 16384) | **400 s** (K = 4096) | 1212 s (K = 16384) |
| build peak RSS 20M | 5.6 GB | 5.6 GB | 5.8 GB |
| index size 1M / 20M | 5.1 MB / 84 MB | 12.3 MB / 241 MB | 13.2 MB / 245 MB |
| max time per query, 20M (limit 3 s) | 0.63 s | 1.14 s | 1.34 s |
| peak retrieve memory, 20M (limit 200 MB) | 36 MB | 73 MB | 37 MB |
| code (non-blank, non-comment lines in `vec_db.py`) | 188 | 267 | 316 |
| knob formulas | nprobe only | nprobe; R = max(256, 2.5% of candidates) | + B = max(24, ⌈nprobe/3⌉) branches |

³ 8 BLAS threads, measured while other experiments shared the machine, so treat these as rough numbers. Build time
is dominated by `MiniBatchKMeans` with K = 16384. Trial 2's short 20M build comes from its smaller K.

All three: every disk read goes through one helper (`VecDB._read`) that adds the bytes it returned. `self` holds
only path strings, and nothing is cached across calls. Each branch has unit tests for hand-computed counters
on a tiny example, the no-cache rules (including "move the index away → the next query fails"), exactness when
everything is opened, and lower-id tie-breaking. A per-stage breakdown (`tools/stages.py`) reproduces the code's
counters exactly.

## Why trial 3 wins, and where the cost goes

- **PQ instead of raw rows (trial 1 → 2):** a scanned candidate costs 8 + 3.1 = 11 instead of 360. Exact re-ranking of
  the best ~2.5% keeps the final answer exact among survivors. Residual encoding is free for dot product (one lookup
  table serves all clusters) and was worth ~5 points on 1M.
- **Two-level coarse layer (trial 2 → 3):** trial 2 must score all K centroids (1.47e6 per query at 20M, 65% of its
  cheapest run). Trial 3 scores 256 top centroids plus ≥24 branches, which lets K be 4× larger, so each
  probed cluster is smaller. At high recall the formula opens all branches and the gain comes from the smaller
  clusters alone.
- **Two rules that mattered:** (1) B must grow with nprobe. A fixed B of 16/32/64 branches caps recall at
  0.87/0.93/0.97. (2) R must be a share of the scanned candidates, not a multiple of nprobe. Per-probe R that was
  best at 1M lost ~3 points at 20M, where clusters are 5× bigger.
- **Trial 3 at 20M, cheapest run:** 54% of the cost is the fine centroids of the 24 opened branches. At the 0.99 run:
  codes 47%, re-rank 37%, fine centroids 15%.

## Honest uncertainty

- **The grader's queries are a different sample.** I tuned knobs on 500 real queries (on 20M, from a 200-query
  grid). The standard error of mean recall is about 0.003–0.005, and a missed target costs ~4.2 points, so the
  0.98/0.99 knobs deserve extra margin. Phase 0 is the place to calibrate them.
- **Synthetic `far` queries** (mixtures of 2–3 rows + noise) are much harder at 20M than the real queries:
  trial 3 needs 2–6× more probes for the same recall there (6× at 0.75, 2× at 0.99). I believe real is the right proxy, since the spec says the
  queries are real sentences, but if the TA's sentences are "farther" from the DB than ours, every knob shifts up.
- **Timing was measured with a warm page cache.** The 0.99 knob of trial 3 does ~41K random 256 B reads from the
  5 GB file. On a cold cache that could be slower than the 1.34 s measured, though probably still under 3 s on an SSD.
- **Not tuned at 20M:** T (fixed at 256), K for trial 3 (only 16384 tried), M = 16 (on 1M it was equal on real and
  better on far with 3× fewer re-reads), and the minimum branch count. On 20M at the cheap end, half the cost is fine
  centroids, so a larger T or a smaller `BRANCH_MIN` looks like the most promising next step.
- **The 1M → 20M step was the biggest surprise.** Rules that were optimal on 1M were not optimal on 20M.
  Final decisions should be made on 20M.

## Notes and conflicts with the brief

1. `docs/ta-notes.md` does not exist in the repo, so I followed `docs/Project Document.pdf` (the spec) only.
2. **Score formula.** The spec (§6.4) averages 10·log10(cost); the brief sums log10(cost). I report both. They differ
   only by the factor 0.7.
3. **Database size.** The brief said 1M × 64; the spec says 20M. All three trials were run on both: a random 1M subset
   (seed 0, `data/db_1M.dat`; random because the 20M file is sorted alphabetically by sentence) and the full 20M file.
4. **Data generation.** The 20M database and a 500-query held-out test set (`test_1234_500_emb_64.dat`, seed 1234)
   were already in the working directory, produced by the official generator, so I did not regenerate them (that needs
   the embedding model and hours). I checked they are unit-norm, so dot product = cosine.
5. **Query sets.** Besides your `near` and `far`, I used the real held-out set as a third set (`real`). It is the best
   proxy for the TA's queries, so knobs are tuned on it.
6. **The re-rank depth R depends on the number of candidates in the probed clusters** (read from the offsets). It is
   still a fixed function of the single knob nprobe and the index. If the TA prefers R to depend on nprobe alone,
   per-size equivalents exist but must be re-tuned per database size (trial 3: 6·nprobe on 1M, 32·nprobe on 20M;
   trial 2: 20·nprobe on 1M, ≥ 64·nprobe on 20M).
7. **Experiment hooks.** Several constants (`VECDB_IVF_K`, `VECDB_PQ_M`, `VECDB_RERANK_FRAC`, …) can be overridden by
   environment variables, for experiments only. Before submitting, turn them into plain constants so nothing looks
   like hidden configuration.
8. I did not touch `origin/aa/experiments` or push anything.

## Where things are

- Harness (this branch): `src/make_data.py` (subset, query sets, ground truth), `src/eval.py` (sweep + score).
- Data and indexes (git-ignored) in `data/`: `db_1M.dat`, `queries_*_{1M,20M}.npy`, `gt_*_{1M,20M}.npy`, and the
  built indexes `db_1M.*.idx/` and `20M.*.idx/`. The final ones are `20M.ivfflat.K16384.idx`, `20M.ivfpq.K4096.idx`,
  `20M.ivf2pq.K16384.idx`. The whole `data/` folder is about 900 MB (550 MB of it is the three 20M indexes),
  and you can delete it.
- Each branch: `RESULTS.md`, `results/` (JSON and logs of every reported run), `tools/` (build timer, stage
  breakdown, rank grid + knob picker, exact IVF-flat curve), `tests/`.

```bash
uv run python src/make_data.py --subset 1000000   # 1M subset + 3 query sets + ground truth (~40 s)
uv run python src/make_data.py --tag 20M          # 20M query sets + ground truth (~11 min)
git checkout trial/two-level-ivf-pq && cat RESULTS.md   # then follow its "Reproduce" section
```
