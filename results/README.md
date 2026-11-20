# Results of the submitted index (20M rows)

All files here were produced by the code in this repository on the full 20,000,000-row
database. Query sets: `test_5` (qset `B`), `test_1234` (qset `A`), `test_77` and `test_2024`,
500 queries each, made by the official generator (`--test-start 30000000 --test-size 500`).

| file | what |
|---|---|
| `final/eval_20M_<set>.{json,log}` | `src/eval.py` with the 7 submitted knobs `11,15,20,28,40,59,82` on each query set |
| `sweep/eval_20M_{A,B}_p*.log` | `src/eval.py` over knobs 0..108 on sets A and B (4 processes per set, knob % 4); the source of the knob choice |
| `sweep/final_knobs.json` | the 7 knobs picked from the sweep (`tools/pick_eval.py results/sweep` reproduces them) |
| `build_profile_20M.{json,log}` | fresh `_build_index` on 20M with wall time and peak RSS per step (`tools/build_profile.py`) |
| `cold_time_20M.log` | knob 82, 100 queries of set A, page cache evicted before every query (`tools/cold_time.py`) |
| `index.sha256` | sha256 of the 13 index files |

Notes:
- The logs name the index folder `data/20M.spill16-2l-i8.idx`, its name when these runs were
  made. The folder the code uses by default, `<database_file_path>.index`, holds the same
  13 files, byte for byte (check with `cd <db>.index && sha256sum -c <repo>/results/index.sha256`).
- The sweep was stopped after knob 108 on every process: recall stays at about 0.9956 from
  knob ~100 on, so higher knobs could never be picked. Only the logs exist for it (eval.py
  writes its JSON at the end of a run).
- In `build_profile_20M.log` the "Maximum resident set size" line printed by `/usr/bin/time`
  (311 MB) is wrong: the profiler resets the kernel's peak-RSS mark at every step. The true
  peak is the largest per-step peak, 7,259 MB (encode step).
