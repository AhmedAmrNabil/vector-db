# Results: Two-level Spilled IVF-PQ16 (uint8 top centres, 8 re-checks, pool R)

20,000,000 rows, 500 queries per set, measured with `src/eval.py` (recall against exact
float64 ground truth, cost = bytes_read + 100 · dist_bytes / 256 per query). Every number
below comes from the files in [`results/`](results/).

**Submitted knob values: `11, 15, 20, 28, 40, 59, 82`**

| query set | score |
|---|---|
| test_5 | **61.206** |
| test_1234 | **61.324** |
| test_77 | **60.887** |
| test_2024 | **61.248** |

The knobs were chosen on test_5 and test_1234 together: for each target, the cheapest knob
whose mean recall over the two sets is at least target + 0.004 (`tools/pick_eval.py
results/sweep`). test_77 and test_2024 were not used for the choice.

## 1. The 7 runs on each query set

Time is warm-cache time per query; peak memory is the retrieval peak traced by `eval.py`
(50 queries per knob).

**test_5**

| knob | recall | cost / query | bytes_read | dist_bytes | ms / query (mean / max) | peak memory |
|---|---|---|---|---|---|---|
| 11 | 0.7540 | 334,306 | 243,815 | 231,658 | 5.0 / 32.0 | 771 KB |
| 15 | 0.8034 | 427,233 | 311,598 | 296,025 | 5.4 / 34.8 | 771 KB |
| 20 | 0.8600 | 616,567 | 448,941 | 429,121 | 7.2 / 55.0 | 771 KB |
| 28 | 0.9090 | 1,119,438 | 812,489 | 785,788 | 11.3 / 90.6 | 771 KB |
| 40 | 0.9584 | 2,501,699 | 1,809,494 | 1,772,045 | 20.4 / 99.6 | 1,628 KB |
| 59 | 0.9906 | 5,320,882 | 3,841,699 | 3,786,709 | 37.9 / 107.6 | 1,742 KB |
| 82 | 0.9944 | 7,941,194 | 5,731,671 | 5,656,379 | 54.1 / 115.2 | 1,742 KB |

**test_1234**

| knob | recall | cost / query | bytes_read | dist_bytes | ms / query (mean / max) | peak memory |
|---|---|---|---|---|---|---|
| 11 | 0.7720 | 323,854 | 236,295 | 224,150 | 4.3 / 17.0 | 706 KB |
| 15 | 0.8138 | 400,455 | 292,337 | 276,782 | 5.1 / 15.5 | 706 KB |
| 20 | 0.8602 | 540,799 | 394,443 | 374,671 | 6.6 / 26.9 | 787 KB |
| 28 | 0.9104 | 952,124 | 692,130 | 665,586 | 10.1 / 73.2 | 787 KB |
| 40 | 0.9514 | 2,174,666 | 1,574,245 | 1,537,077 | 18.4 / 96.9 | 1,321 KB |
| 59 | 0.9778 | 4,794,233 | 3,462,865 | 3,408,301 | 34.6 / 102.5 | 1,645 KB |
| 82 | 0.9938 | 7,626,105 | 5,505,021 | 5,429,976 | 52.8 / 108.1 | 1,738 KB |

**test_77**

| knob | recall | cost / query | bytes_read | dist_bytes | ms / query (mean / max) | peak memory |
|---|---|---|---|---|---|---|
| 11 | 0.7826 | 317,136 | 231,464 | 219,321 | 4.1 / 10.9 | 771 KB |
| 15 | 0.8218 | 397,123 | 289,937 | 274,394 | 5.0 / 16.5 | 771 KB |
| 20 | 0.8642 | 540,602 | 394,292 | 374,555 | 6.6 / 26.6 | 771 KB |
| 28 | 0.9132 | 945,955 | 687,692 | 661,153 | 10.1 / 93.6 | 771 KB |
| 40 | 0.9562 | 2,105,341 | 1,524,382 | 1,487,255 | 17.9 / 97.5 | 1,347 KB |
| 59 | 0.9820 | 4,330,601 | 3,129,357 | 3,075,185 | 32.3 / 104.1 | 1,635 KB |
| 82 | 0.9930 | 7,111,407 | 5,134,777 | 5,060,175 | 49.9 / 108.2 | 1,680 KB |

**test_2024**

| knob | recall | cost / query | bytes_read | dist_bytes | ms / query (mean / max) | peak memory |
|---|---|---|---|---|---|---|
| 11 | 0.7526 | 329,002 | 239,997 | 227,854 | 4.1 / 13.9 | 606 KB |
| 15 | 0.8012 | 421,354 | 307,369 | 291,801 | 5.1 / 20.2 | 606 KB |
| 20 | 0.8582 | 595,200 | 433,570 | 413,773 | 7.0 / 34.8 | 787 KB |
| 28 | 0.9222 | 1,063,829 | 772,494 | 745,817 | 10.5 / 82.0 | 787 KB |
| 40 | 0.9566 | 2,272,181 | 1,644,407 | 1,607,101 | 18.5 / 92.7 | 1,628 KB |
| 59 | 0.9886 | 4,878,626 | 3,523,570 | 3,468,942 | 34.6 / 98.0 | 1,638 KB |
| 82 | 0.9954 | 7,679,662 | 5,543,537 | 5,468,479 | 52.5 / 109.3 | 1,738 KB |

Fragile targets: on test_5, knob 59 clears 0.99 by only +0.0006; on test_1234, knob 59
reaches 0.9778, just under 0.98, so that target is served by knob 82.

## 2. Where the work goes (test_5, means per query)

| knob | branches | centres scored | re-checked | lists opened | entries scanned | ids read | rows re-ranked | routing | scanning | re-rank |
|---|---|---|---|---|---|---|---|---|---|---|
| 11 | 33 | 2,300 | 33.0 | 3.1 | 6,961 | 201 | 197.1 | 31% | 48% | 21% |
| 15 | 45 | 3,099 | 44.5 | 4.6 | 10,012 | 202 | 196.4 | 30% | 53% | 17% |
| 20 | 60 | 4,080 | 71.9 | 8.0 | 16,832 | 209 | 201.3 | 27% | 62% | 12% |
| 28 | 84 | 5,629 | 151.2 | 17.9 | 35,851 | 244 | 229.7 | 21% | 72% | 7% |
| 40 | 120 | 7,928 | 378.4 | 46.3 | 89,799 | 375 | 339.7 | 15% | 80% | 5% |
| 59 | 177 | 11,548 | 841.5 | 104.4 | 200,572 | 680 | 596.8 | 12% | 84% | 4% |
| 82 | 246 | 15,858 | 1,253.5 | 156.1 | 302,729 | 962 | 834.0 | 11% | 85% | 4% |

The last three columns are shares of the cost. `meta` and `list_offsets` make up the
remaining 0.03%.

## 3. Comparison with the offline simulation

The offline simulation (`index_benchmarks/13_int8_top.py` and `14_int8_final_tables.py`,
removed from the tree; see commit `8dac02f`) reported
61.24 / 61.36 / 60.93 / 61.28 for the same knobs. Its cost also charges 4 bytes of
computation for every norm a comparison uses (the 256 top norms, every scored centre's norm
and every re-checked centre's norm). `retrieve_one` does not count norms. Adding that charge
to the measured runs gives exactly the simulation's values:

| query set | measured | measured + norm charge | simulation |
|---|---|---|---|
| test_5 | 61.206 | 61.241 | 61.24 |
| test_1234 | 61.324 | 61.362 | 61.36 |
| test_77 | 60.887 | 60.926 | 60.93 |
| test_2024 | 61.248 | 61.284 | 61.28 |

## 4. Index build (fresh `_build_index` on 20M rows, 16 threads)

| step | wall time | peak RSS |
|---|---|---|
| train centres (k-means, K = 16,384, 2M-row sample, 20 iterations) | 802.5 s | 7,077 MB |
| assign rows + RAIR second list (one pass) | 783.8 s | 6,447 MB |
| group entries by list | 3.4 s | 6,461 MB |
| list PQ codebook (32 × 16 entries, 200,000 residuals, 15 iterations) | 15.4 s | 5,756 MB |
| encode 31,152,660 entries (anisotropic PQ) | 450.2 s | 7,259 MB |
| centre PQ codebook (32 × 16 entries, 16,384 centres, 25 iterations) | 1.0 s | 6,330 MB |
| top-level k-means (T = 256 over 16,384 centres, 50 iterations) | 1.1 s | 6,343 MB |
| branch assignment, rounding, writing all files | 0.7 s | 6,340 MB |
| **total** | **2,058.3 s** | **7,259 MB** |

The index folder holds 13 files, 627,734,472 bytes (`du -sb`). A fresh build is byte-identical
to the evaluated index (`results/index.sha256`).

## 5. Cold cache

Knob 82, 100 queries of test_1234, with every index file and the database evicted from the
page cache before each query: **mean 253 ms, median 193 ms, max 554 ms** (warm repeat:
mean 55 ms, max 111 ms). Every query is far below the 3 s limit.

## 6. Honesty checks

- `python -m unittest discover -s tests`: 20 tests pass. They check the counters against
  values worked out by hand, that `__init__` stores only simple values and the module holds
  no arrays, that a query fails when the index folder is moved away, that repeated queries
  give the same counters, that results equal brute force when everything is opened, that the
  lower id wins ties, and that results never contain duplicate ids.
- `eval.py` adds up the bytes returned by every file read during each query and stops if the
  sum differs from the counters `retrieve_one` returns; it also stops on duplicate ids. Both
  held on every query of every run above.
- Inside `retrieve_one` (and the methods it calls: `_route`, `_scan`, `_query_table`), `self`
  is only read: `self._read` (a static method), `self._file(...)` (joins a name to the
  `self.index_path` string), those methods and `self.db_path`. Nothing is written to `self`.
- `retrieve()` is the provided one, unchanged.
