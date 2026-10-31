# Two-level Spilled IVF-PQ16 (`hybrid/two-level-spilled`)

**Result (20M rows, real test queries).** Same lists, spilling, entry codes and re-rank as Spilled IVF-PQ16
(step 1). Only the routing changes: 256 float32 top centres decide which "branches" of centres to score.
Knob values were chosen with a +0.004 recall margin:

| knobs chosen on | score on set A | score on set B |
|---|---|---|
| set A (`test_1234_500`) | **62.020** | 62.550 |
| set B (`test_5_500`) | 62.521 | **62.037** |
| *Spilled IVF-PQ16, same procedure* | *62.830 / 62.849* | *63.170 / 62.830* |

It beats Spilled IVF-PQ16 on **both** query sets in **both** tuning directions (by 0.30–0.81), so it is
kept. All four cells reach every target. The whole gain is at the low and middle targets. At the 0.98 and
0.99 knobs it opens all 256 branches and pays ~0.1M more than step 1 for the same lists.

---

## 1. What changes compared with Spilled IVF-PQ16

Spilled IVF-PQ16 scores **all** 16,384 centres from their 16-byte codes on every query: about 430K of cost
(65% of its cheapest run) before any list is opened. Here:

- **Top level.** T = 256 top centres, found by k-means over the 16,384 centres. Each centre belongs to its
  nearest top centre (its "branch"); 64 centres per branch on average (min 3, max 145, none empty). The
  centres' codes, norms and float32 copies are stored grouped by branch, so one branch is one contiguous
  block of each file.
- **Routing.** Score the 256 top centres exactly (float32). Open the `B` closest branches. Score only their
  centres from the 16-byte codes. Then the **same** opening rule as Spilled IVF-PQ16: float32 re-checks,
  4 per opened list, open while within `(1+eps)·d1`, at most 320 lists.
- **Unchanged:** the lists, which rows are spilled, every entry code (`codes.u8`, `ids.i32` and both codebooks
  are byte-identical to step 1), the scan, the 2R pool, de-duplication, and the exact re-rank.

## 2. The knob and the formulas

`retrieve_one(query, eps_pct, top_k=10)`, where `eps_pct` is a non-negative integer:

| quantity | formula |
|---|---|
| eps | `eps_pct / 100` |
| branches opened | `B = min(256, max(16, 3 · eps_pct))` |
| lists opened | Among the centres of those B branches, in approximate (code) order: to choose the i-th list, the first `4 i` must have been re-checked in float32. The next list is the closest re-checked centre not yet opened. Stop at the first one with `d > (1 + eps) · d1`, or after 320 lists. |
| re-rank size | `R = max(200, ceil(0.003 · n))`, n = entries in the opened lists (same as step 1) |
| candidate pool | best `2R` entries; repeated row ids dropped before the re-rank |

`B` must grow with the knob. With a fixed B the routing can never reach some true lists, which caps recall (§5).

## 3. Files on disk and one query step by step

Index directory `<db>.spill16-2l.idx/`; sizes for 20M rows (`du -sh`: **599 MB**, the same as step 1):

| file | dtype | shape | size | read per query |
|---|---|---|---|---|
| `meta.i64` | int64 | (5,) = [T, K, M, 16, E] | 40 B | all |
| `top.f32` | float32 | (256, 64) top centres | 65,536 B | all |
| `top_norm.f32` | float32 | (256,) `|t|²` | 1,024 B | all |
| `branch_off.i64` | int64 | (257,) | 2,056 B | 2 values per opened branch |
| `cent_cb.f32` | float32 | (32, 16, 2) centre codebook | 4,096 B | all |
| `cent_codes.u8` | uint8 | (16384, 16) centre codes, grouped by branch | 262,144 B | opened branches' blocks |
| `cent_norm.f32` | float32 | (16384,) `|c|²`, grouped by branch | 65,536 B | opened branches' blocks |
| `centroids.f32` | float32 | (16384, 64), grouped by branch | 4,194,304 B | re-checked centres only (256 B each) |
| `list_range.i64` | int64 | (16384, 2) [start, end) of each centre's entries | 262,144 B | 1 pair per opened list |
| `data_cb.f32` | float32 | (32, 16, 2) residual codebook | 4,096 B | all |
| `codes.u8` | uint8 | (31,152,660, 16) entry codes | 498,442,560 B | the opened lists' slices |
| `ids.i32` | int32 | (31,152,660,) | 124,610,640 B | only the 2R pool entries |
| database | float32 | (20M, 64) | 5.12 GB | only the R re-ranked rows |

One query (`src/vec_db.py:retrieve_one`):

1. Read `meta`, `top`, `top_norm`. Exact distance to the 256 top centres (256 dist bytes each).
2. `B = min(256, max(16, 3·eps_pct))` closest branches: read their `branch_off` pairs (16 B each), then each
   branch's block of `cent_codes` (16 B per centre) and `cent_norm` (4 B per centre). Read `cent_cb`, build
   the 32 × 16 table (4,096 dist bytes), and score those centres from their codes (16 dist bytes each).
3. Open lists with float32 re-checks (256 B read + 256 dist bytes each), exactly as in step 1.
4. Read the opened lists' `list_range` pairs (16 B each); n = their entries; R and the pool 2R.
5. Read `data_cb` and build its table (4,096 dist bytes). Read and score the opened lists' codes (16 B and
   16 dist bytes per entry), keeping the best 2R.
6. Read the pool's ids (4 B each), drop repeated ids, keep the first R distinct rows.
7. Read those rows (256 B each), exact float64 dot product (256 dist bytes each), top 10 with ties to the lower id.

**How the 20M index was made.** `_build_index` runs the whole build (35 min, as in step 1) and then
`write_two_level()`. For the experiments, `tools/derive_two_level.py` made the same index from the step 1 index
in 1 s: it hard-links `codes.u8` / `ids.i32` and calls the same `write_two_level()`. A fresh `_build_index` on
the 1M subset was compared file by file with the derived 1M index, and **all 12 files are byte-identical**.
Build cost for 20M is therefore step 1's (2,103 s, 7.4 GB peak RSS) plus about 1 s for the top level.

## 4. Results (20M, sets A and B, measured by `eval.py`)

The grid tool (`tools/two_grid.py`) and `eval.py` agree exactly at all 14 knobs on both sets.

Per knob (recall on both sets; everything else for set A, mean per query):

| knob | eps | B | recall A | recall B | cost A | bytes_read A | dist_bytes A | ms mean / max (A) | peak KB (A) | lists mean / median / max (A) | centres scored (A) | centres re-checked (A) | entries scanned (A) | rows re-ranked (A) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11 | 0.11 | 33 | 0.7620 | 0.7474 | 404,571 | 294,423 | 281,977 | 3.6 / 21 | 708 | 3.2 / 1 / 81 | 2,299 | 17 | 7,234 | 201 |
| 12 | 0.12 | 36 | 0.7730 | 0.7568 | 414,877 | 302,070 | 288,784 | 3.9 / 13 | 708 | 3.3 / 1 / 50 | 2,498 | 17 | 7,461 | 200 |
| 15 | 0.15 | 45 | 0.8046 | 0.7958 | 486,325 | 354,173 | 338,310 | 4.7 / 18 | 708 | 4.5 / 2 / 81 | 3,098 | 22 | 9,856 | 202 |
| 16 | 0.16 | 48 | 0.8142 | 0.8096 | 515,516 | 375,403 | 358,688 | 5.0 / 21 | 708 | 5.0 / 2 / 92 | 3,295 | 24 | 10,882 | 203 |
| 21 | 0.21 | 63 | 0.8548 | 0.8528 | 693,679 | 504,721 | 483,733 | 7.2 / 39 | 867 | 8.4 / 3 / 188 | 4,276 | 37 | 17,391 | 210 |
| 22 | 0.22 | 66 | 0.8628 | 0.8586 | 741,555 | 539,388 | 517,547 | 8.2 / 52 | 977 | 9.3 / 3 / 216 | 4,468 | 41 | 19,210 | 213 |
| 28 | 0.28 | 84 | 0.8992 | 0.9050 | 1,128,214 | 818,915 | 791,805 | 11.1 / 81 | 1,675 | 17.1 / 4 / 320 | 5,621 | 72 | 34,211 | 243 |
| 30 | 0.30 | 90 | 0.9088 | 0.9168 | 1,288,146 | 934,427 | 905,521 | 19.4 / 208 | 1,698 | 20.3 / 4 / 320 | 6,006 | 85 | 40,512 | 257 |
| 41 | 0.41 | 123 | 0.9508 | 0.9566 | 2,512,378 | 1,817,676 | 1,778,437 | 48.3 / 414 | 1,717 | 46.0 / 7 / 320 | 8,114 | 188 | 89,395 | 377 |
| 43 | 0.43 | 129 | 0.9550 | 0.9618 | 2,748,612 | 1,988,090 | 1,946,936 | 51.2 / 379 | 1,717 | 50.9 / 8 / 320 | 8,499 | 207 | 98,828 | 402 |
| 56 | 0.56 | 168 | 0.9730 | 0.9854 | 4,514,053 | 3,261,184 | 3,207,343 | 36.7 / 314 | 2,020 | 87.8 / 18 / 320 | 10,982 | 355 | 169,681 | 595 |
| 70 | 0.70 | 210 | 0.9850 | 0.9928 | 6,310,572 | 4,556,847 | 4,489,538 | 44.9 / 109 | 2,057 | 124.9 / 46 / 320 | 13,637 | 502 | 241,634 | 792 |
| 82 | 0.82 | 246 | 0.9914 | 0.9944 | 7,625,206 | 5,505,307 | 5,426,941 | 54.2 / 123 | 2,178 | 151.3 / 90 / 320 | 15,861 | 608 | 293,990 | 938 |
| 92 | 0.92 | 256 | 0.9942 | 0.9950 | 8,508,016 | 6,141,080 | 6,059,357 | 58.8 / 112 | 2,178 | 170.0 / 160 / 320 | 16,384 | 682 | 330,186 | 1038 |

Warm-cache times were measured with two evals running side by side; the slowest query in either set took 566 ms.

Score and margin per target (points = 10·log10(cost); in brackets, the knob used and its recall minus the target):

| knobs chosen on | scored on | score | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 | 0.98 | 0.99 |
|---|---|---|---|---|---|---|---|---|---|
| A: 11, 15, 21, 30, 43, 70, 92 | A | **62.020** | 56.07 (11, +0.0120) | 56.87 (15, +0.0046) | 58.41 (21, +0.0048) | 61.10 (30, +0.0088) | 64.39 (43, +0.0050) | 68.00 (70, +0.0050) | 69.30 (92, +0.0042) |
| A: 11, 15, 21, 30, 43, 70, 92 | B | **62.550** | 57.11 (15, +0.0458) | 58.84 (21, +0.0528) | 58.84 (21, +0.0028) | 61.65 (30, +0.0168) | 64.89 (43, +0.0118) | 68.26 (70, +0.0128) | 68.26 (70, +0.0028) |
| B: 12, 16, 22, 28, 41, 56, 82 | A | **62.521** | 56.18 (12, +0.0230) | 57.12 (16, +0.0142) | 58.70 (22, +0.0128) | 64.00 (41, +0.0508) | 64.00 (41, +0.0008) | 68.82 (82, +0.0114) | 68.82 (82, +0.0014) |
| B: 12, 16, 22, 28, 41, 56, 82 | B | **62.037** | 56.32 (12, +0.0068) | 57.38 (16, +0.0096) | 59.12 (22, +0.0086) | 61.03 (28, +0.0050) | 64.46 (41, +0.0066) | 66.98 (56, +0.0054) | 68.97 (82, +0.0044) |

How much the score moves when the queries change: **+0.53** (A → B) and **+0.48** (B → A). The 0.90 knob tuned on B
(28) gives 0.8992 on A, just under 0.90, so A falls back to knob 41 for that target (+2.97 points on it).

Cost per stage (set A, mean per query):

| knob | routing (top level, branch centres, re-checks) | scanning (codes + table) | re-rank (ids + rows) | small (meta + list ranges) | total | step 1 total, same knob |
|---|---|---|---|---|---|---|
| 11 | 164,657 (41%) | 166,659 (41%) | 73,165 (18%) | 91 (0%) | 404,571 | 676,605 |
| 21 | 224,429 (32%) | 392,650 (57%) | 76,426 (11%) | 174 (0%) | 693,679 | 925,730 |
| 30 | 287,270 (22%) | 907,083 (70%) | 93,428 (7%) | 365 (0%) | 1,288,146 | (29: 1,400,259) |
| 43 | 396,840 (14%) | 2,204,609 (80%) | 146,308 (5%) | 854 (0%) | 2,748,612 | (42: 2,756,269) |
| 92 | 774,944 (9%) | 7,352,344 (86%) | 377,969 (4%) | 2,760 (0%) | 8,508,016 | 8,411,752 |

(Exact values for all 14 knobs: `results/tables_20M.md`.)

## 5. Branch rules tried (20M, sets A and B; exact grid, R as above, margin 0.004)

| rule | recall at knob 200, A / B | tuned A → A / B | tuned B → B / A |
|---|---|---|---|
| T = 256, B fixed at 16 | **0.9408 / 0.9446 (cap)** | 76.05 / 76.50 (0.95, 0.98, 0.99 missed) | 76.02 / 81.04 |
| T = 256, B fixed at 64 | **0.9912 / 0.9922 (cap)** | 66.40 (0.99 missed) / 62.75 | 66.41 (0.99 missed) / 71.05 |
| T = 256, B = max(16, ceil(knob/2)) | 0.9958 / 0.9938 | 63.14 / 63.69 | 66.98 (0.99 missed) / 67.68 |
| T = 256, B = max(16, ceil(1.5·knob)) | 0.9964 / 0.9956 | 62.00 / 62.35 | 62.04 / 62.93 |
| **T = 256, B = max(16, 3·knob)** | 0.9964 / 0.9956 | **62.02 / 62.55** | **62.04 / 62.52** |
| T = 256, B = max(16, 6·knob) | 0.9964 / 0.9956 | 62.35 / 62.87 | 62.40 / 62.40 |
| T = 512, B = max(16, 3·knob) | 0.9964 / 0.9956 | 62.29 / 63.12 | 62.33 / 62.65 |
| T = 512, B = max(32, 6·knob) | 0.9964 / 0.9956 | 62.46 / 62.92 | 62.41 / 63.24 |
| *Spilled IVF-PQ16 (flat routing)* | *0.9964 / 0.9956* | *62.83 / 63.17* | *62.83 / 62.85* |

- **A fixed B caps recall**, exactly as in Two-level IVF-PQ8: 16 branches top out at 0.94, 64 at 0.991.
- **B growing slowly (knob/2) reaches the cap but is expensive near 0.99.** True lists sitting in unopened branches
  must be made up for by opening many more lists elsewhere: 0.99 needs knob 153 instead of 92.
- **B = 3·knob is the best balance.** It opens all branches by knob 86, so the 0.98/0.99 runs equal step 1 plus
  the top level, while the cheap runs score only 2,000–4,500 of the 16,384 centre codes.
- **T = 512 is worse.** The top level costs twice as much (512 × 356 ≈ 182K vs 91K), and that is not won back.
- Full output: `results/branch_rules_20M.md`.

## 6. Build, size, limits

| | value |
|---|---|
| build time / peak RSS (20M) | same as Spilled IVF-PQ16 (2,103 s, 7.4 GB) + ~1 s for the top level |
| index size (`du -sh`) | 599 MB (12 files; largest `codes.u8` 498 MB) |
| Git LFS | every file is under GitHub's 2 GB per-file limit; the 599 MB total depends on the account's LFS quota. The spec asks for Google Drive, not Git. |
| peak retrieve memory | ≤ 2.2 MB above baseline |
| max time per query, warm | 566 ms |
| cold cache, knob 92 (100 queries, set A) | mean 301 ms, median 386 ms, max **599 ms**; same queries warm: mean 61, max 104 ms |

Cold timing: no root, so `drop_caches` was impossible. `tools/cold_time.py` evicts every index file and the database
with `posix_fadvise(DONTNEED)` before each query (nothing else was running).

## 7. Reflections

- **Where the saving comes from.** At knob 11 the routing costs 165K instead of 442K: 256 top centres (92K)
  + 33 branches' ~2,300 centre codes and norms (~67K) + re-checks, instead of all 16,384 codes and norms. That
  is −2.2 points at 0.75 and −1.9 at 0.80. The scan and re-rank are unchanged.
- **Where it cannot help.** Above ~0.97 recall the opened lists are spread over most branches. Once B reaches
  256 the routing is step 1's plus the top level, so the 0.99 run costs about 1% more than in step 1.
- **Query-set dependence is the same size as before** (0.5 points between sets). The 0.90 target is the
  fragile one here: a knob 0.0008 short on the other set costs about 3 points on that target.
- **The opening rule still decides the shape.** Most queries open few lists (median 1–8 up to knob 43), and a
  few open 320. B only controls which centres those decisions see.

## 8. What you should look at / decide

1. **Margins at 0.90 / 0.95.** Moving B-tuned knobs to A left +0.0008 at 0.95 and a miss at 0.90 (caught by the
   next knob). A margin of +0.006 at the middle targets would cost ~0.1 points and remove that risk.
2. **B rule.** `3·knob` was the best of 6 tried. Rules between 1.5 and 6 are all within ~0.4. Finer tuning would
   be fitting the 500 queries.
3. **Spilled rows near branch borders.** Centres are assigned to exactly one branch. Putting border centres in 2
   branches (a few KB more) might let B shrink further. Not tried.

## 9. Reproduce

```bash
# needs the Spilled IVF-PQ16 index (branch hybrid/spilled-baseline) or a full build
uv run python tools/build.py . OpenSubtitles_en_20M_emb_64.dat data/20M.spill16-2l.idx           # full build, ~35 min
uv run python tools/derive_two_level.py . data/20M.spill16.idx data/20M.spill16-2l.idx           # or derive, 1 s

# branch-rule grids (example: rule 3), comparison against the flat routing
BMIN=16 BPK=3 VECDB_DATA=data uv run python tools/two_grid.py . data/20M.spill16-2l.idx 20M A grids/r3_A.npz
BMIN=16 BPK=3 VECDB_DATA=data uv run python tools/two_grid.py . data/20M.spill16-2l.idx 20M B grids/r3_B.npz
uv run python tools/compare_rules.py "T=256, B=max(16,3k)" grids/r3_A.npz grids/r3_B.npz

# measured evaluation, tables, cold cache, tests
for s in A B; do OMP_NUM_THREADS=1 uv run python src/eval.py --db OpenSubtitles_en_20M_emb_64.dat --tag 20M \
  --data-dir data --index data/20M.spill16-2l.idx --qset $s --knobs 11,12,15,16,21,22,28,30,41,43,56,70,82,92 \
  --json results/eval_20M_$s.json; done
uv run python tools/fmt_hybrid.py results/eval_20M_A.json results/eval_20M_B.json 11,15,21,30,43,70,92 12,16,22,28,41,56,82
uv run python tools/cold_time.py . OpenSubtitles_en_20M_emb_64.dat data/20M.spill16-2l.idx 20M A 92 100
uv run python -m unittest discover -s tests -v
```
