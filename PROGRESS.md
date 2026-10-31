# Progress: hybrid index task (Spilled IVF-PQ16 + two-level routing)

Started: 2026-10-31 17:17 (EET). Stop starting new work after 8 hours (01:17).

## Done
- Read the spec, the Spilled IVF-PQ16 trial log and its benchmark code (read-only, not modified).
- Set B regenerated with the official generator: `--generate-test --test-seed 5 --test-start 30000000
  --test-size 500` → `test_5_500_emb_64.dat` (2 min, 10.9 GB peak RAM). The generator is deterministic,
  so this should be the same query set the trial log used (checked below against its similarity stats).
- Harness on main: `make_data.py --set NAME` and `eval.py --qset NAME` for several query sets;
  `eval.py` now also reports, per knob, the per-query stats a `VecDB.query_stats()` provides (lists
  opened, entries scanned, rows re-ranked, cost per stage) and checks that the per-file tally equals the
  code's own counters for every query; it also fails if a result contains a duplicate id, and prints how
  far each target's recall is above its threshold.

## Running
- 20M ground truth for set B.

## Next
1. `hybrid/spilled-baseline`: port Spilled IVF-PQ16 to `VecDB` (one integer knob, de-duplication), tests,
   20M build, reproduction check with the log's parameters on set B, re-tune with +0.004 margin.
2. `hybrid/two-level-spilled`: two-level routing over the same lists and codes.
3. `HYBRID_SUMMARY.md` on main.

## Decisions
- Query sets: A = `test_1234_500` (files `*_A.npy`), B = `test_5_500` (files `*_B.npy`).
- The trial log is not at `docs/spilled_ivf_trials.md`; it is the untracked markdown trial log in `docs/`.
  Docs refer to it only as "the Spilled IVF-PQ16 trial log".
- The log's numbers come from an in-RAM simulation (`index_benchmarks/search.py` on the experiments
  branch), not from a `VecDB`; there was no per-query implementation to port, so it is written from the
  simulation's logic. Where the simulation's cost accounting is not causal (it decides how many lists to
  open from exact distances of up to 1,280 centroids but charges only 4p re-checks), the port does the
  causal version and charges what it reads. See the step 1 `RESULTS.md`.
- Anisotropic weight eta = 4 (the code default used by the final run; the log's "eta 8" label belongs to
  a 4096-list row).
