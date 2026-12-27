# 03 - Experiment Log

Record EVERY run, including failed ones. Append new entries at the END of the Run log, in chronological order. Keep details in the results directory.

Entry format (add `seed` / `split` only when relevant):

- DATE | STEP | COMMIT | `command` | runtime | RESULT
  - Note: deviations from plan, log link, next step.


## Environment

- Windows / PowerShell; Python 3.11 (patch version not confirmed); working directory `D:\Paper\CN-24522071-VyNT`.
- Logging: `python ... 2>&1 | Out-File -Encoding utf8 <log>` with `$env:PYTHONUTF8 = "1"` (Windows PowerShell 5.1 `Tee-Object` writes UTF-16).
- `.gitignore` uses `/results/` (root only) so that `docs/results/` can be committed.


## Deviations from the Decima paper (record when writing the report)

- Simulator: spark-sched-sim (PyTorch Geometric, PPO, discounted return, no curriculum) instead of the original TensorFlow version (REINFORCE, average reward, curriculum + memoryless termination).
- Data: 7 TPC-H sizes (including 80g) according to the source code, while the paper describes 6 sizes.
- Scale: 10 executors / 50 jobs (MVP) instead of 25 VMs x 2 executors and 1000 jobs.
- Baselines reimplemented from the paper description (Weighted-Fair uses total work from the profile; SJF-CP); Graphene*/Tetris not implemented yet.


## Run log

- 2026-11-23 | K1 | c4d5448 | `python scripts/00_setup_data.py` | n/a | FAILED: `UnicodeEncodeError` (cp1252 cannot encode Vietnamese console messages)
  - Note: from a terminal screenshot; error log not kept. Fixed with `PYTHONUTF8=1` and UTF-8 in PowerShell.

- 2026-11-23 | K1 | c4d5448 | `python scripts/00_setup_data.py` | n/a | OK: `already-present`, missing files 0, 154 templates
  - Note: UTF-16 log with Vietnamese messages, not merged into main; superseded by the 2026-11-24 rerun.

- 2026-11-23 | K1 | c4d5448 | `python -m pytest -q tests` | 69.35 s | 35 passed
  - Note: superseded by the 2026-11-24 rerun.

- 2026-11-24 | Code change | 317f9c0 | translate console messages in `scripts/`, `src/rlsched/`, `tests/` to English; add UTF-8 `reconfigure(errors="replace")` in `scripts/_common.py` | - | `UnicodeEncodeError` no longer occurs with redirected output
  - Note: display strings only, no behavior change. All logs are in English from now on; docs and code comments stay Vietnamese.

- 2026-11-24 | K1 rerun | 317f9c0 | `python scripts/00_setup_data.py` | not measured | OK: `already-present`, missing files 0, 154 templates (7 sizes x 22 queries)
  - Log: [data_setup.log](results/2026-11-24/data_setup.log)

- 2026-11-24 | K1 rerun | 317f9c0 | `python -m pytest -q tests` | n/a | FAILED (environment): `No module named pytest`; `python` resolved to `C:\msys64\ucrt64\bin\python.exe`, not the project environment
  - Note: no test was executed. Rerun with `.\.venv\Scripts\python.exe`. The error log was overwritten by the next run.

- 2026-11-24 | K1 rerun | 317f9c0 | `.\.venv\Scripts\python.exe -m pytest -q tests` | 61.14 s | 35 passed
  - Log: [pytest.log](results/2026-11-24/pytest.log). Meets the K1 test criterion; next step is K2 (EDA).

- 2026-12-01 | K2 | 9450a5b | `.\.venv\Scripts\python.exe scripts/01_eda_tpch.py --out docs/results/2026-12-01/k2` | n/a (interpreter did not start) | FAILED: the sandbox could not launch the project interpreter.

- 2026-12-01 | K2 | 9450a5b | `.\.venv\Scripts\python.exe scripts/01_eda_tpch.py --out docs/results/2026-12-01/k2` | not measured | OK: 154 templates. [Analysis and evidence](results/2026-12-01/k2/README.md).

- 2026-12-01 | K2 rerun | 19b017d | `.\.venv\Scripts\python.exe scripts/01_eda_tpch.py --out docs/results/2026-12-01/k2` | 6.79 s | FAILED: write access to the size summary CSV was denied. [Failure log](results/2026-12-01/k2/eda_locked.log).

- 2026-12-01 | K2 rerun | 19b017d | `.\.venv\Scripts\python.exe scripts/01_eda_tpch.py --out results/k2-verification` | 8.27 s | OK: 154 templates. All three tables matched the committed CSV content after line-ending normalization. The figure matched byte for byte. [Run log](results/2026-12-01/k2/eda.log).

- 2026-12-01 | K4 baselines | e5bd294 | `.\.venv\Scripts\python.exe -u scripts/02_run_baselines.py --env configs/env/tpch_small.yaml --split val` | 899.31 s | OK: Six methods completed 120 episodes and 6,000 job observations. Size-specific percentiles pool completed jobs across validation seeds.
  - Validation seeds 1000000-1000019. [Run log](results/2026-12-01/k4/baselines/run.log) and [environment metadata](results/2026-12-01/k4/baselines/meta.json).

- 2026-12-01 | K4 tuning | e5bd294 | `.\.venv\Scripts\python.exe -u scripts/03_tune_weighted_fair.py --env configs/env/tpch_small.yaml` | 2373.90 s | OK: Evaluated 17 alpha values on the validation split. Selected alpha = -1.25 by minimum mean episode JCT (173.25 s).
  - Validation seeds 1000000-1000019. [Run log](results/2026-12-01/k4/tuning/run.log) and [environment metadata](results/2026-12-01/k4/tuning/meta.json).

### K5 | 19 December 2026

[Setup, commands and results](results/2026-12-19/k5/training_summary.md) · [Environment](results/2026-12-19/k5/environment.txt). Times are UTC+07. The dirty suffix identifies the local Windows compatibility change. All smoke runs used training seed index 0.

- 2026-12-19 | K5 setup | e5bd294 | `.venv/Scripts/python.exe artifacts/k5/imports.py` | 7.168 s | All pins imported, native CPU extensions available.
  - [06:06:30 log](results/2026-12-19/k5/imports.log)

- 2026-12-19 | K5 data | e5bd294 | `.venv/Scripts/python.exe scripts/00_setup_data.py` | 4.885 s | Downloaded TPC-H via Git into data/tpch. No missing files.
  - [06:06:37 log](results/2026-12-19/k5/setup_data.log)

- 2026-12-19 | K5 data verification | e5bd294 | `.venv/Scripts/python.exe artifacts/k5/evidence/check_data.py` | 1.076 s | Validated 154 templates across 308 files.
  - [06:06:46 log](results/2026-12-19/k5/check_data.log)

- 2026-12-19 | K5 tests | e5bd294 | `.venv/Scripts/python.exe -m pytest -q tests` | 21.470 s | 35 passed in 20.74 s.
  - [06:06:47 log](results/2026-12-19/k5/pytest.log)

- 2026-12-19 | K5 smoke | e5bd294 | `.venv/Scripts/python.exe scripts/04_train_decima.py --config configs/train/decima_smoke.yaml --seed 0` | 15.282 s | FAILED before iteration 1. Both workers raised AssertionError. Preserved results/train/decima_smoke/seed0.
  - [06:07:13 log](results/2026-12-19/k5/smoke_failed.log)

- 2026-12-19 | K5 diagnosis | e5bd294 | `.venv/Scripts/python.exe artifacts/k5/evidence/probe.py` | 3.758 s | FAILED as reproduced on train seed 0. torch-sparse requires 64-bit indices.
  - [06:07:48 log](results/2026-12-19/k5/worker_trace.log)

- 2026-12-19 | K5 diagnosis | e5bd294-dirty | `.venv/Scripts/python.exe artifacts/k5/evidence/probe.py` | 3.511 s | First action succeeded after the local [PyG index fix](results/2026-12-19/k5/windows_indices.patch).
  - [06:08:18 log](results/2026-12-19/k5/worker_fixed.log)

- 2026-12-19 | K5 retest | e5bd294-dirty | `.venv/Scripts/python.exe -m pytest -q tests` | 18.292 s | 35 passed in 17.63 s after the fix.
  - [06:08:21 log](results/2026-12-19/k5/pytest_fixed.log)

- 2026-12-19 | K5 official smoke | e5bd294-dirty | `.venv/Scripts/python.exe scripts/04_train_decima.py --config configs/train/decima_smoke.yaml --seed 0 --out results/train/decima_smoke_k5/seed0` | 20.713 s | PASS on CPU, 2/2 training iterations and two checkpoints. TensorBoard off.
  - [06:08:44 log](results/2026-12-19/k5/smoke_training.log)

- 2026-12-19 | K5 checkpoint check | e5bd294-dirty | `.venv/Scripts/python.exe artifacts/k5/evidence/verify.py results/train/decima_smoke_k5/seed0` | 3.590 s | Both models loaded, all 42 tensors finite and different between iterations.
  - [06:09:08 log](results/2026-12-19/k5/checkpoint_verification.log)

- 2026-12-19 | K5 TensorBoard smoke | e5bd294-dirty | `.venv/Scripts/python.exe scripts/04_train_decima.py --config artifacts/k5/decima_smoke_tb.yaml --seed 0 --out results/train/decima_smoke_tb/seed0` | 20.862 s | PASS on CPU, 2/2 iterations. Only the logging flag and output destination changed.
  - [06:09:19 log](results/2026-12-19/k5/tensorboard_training.log)

- 2026-12-19 | K5 event and model check | e5bd294-dirty | `.venv/Scripts/python.exe artifacts/k5/evidence/verify.py results/train/decima_smoke_tb/seed0 --tb` | 3.630 s | PASS. Two loadable models and 8 scalar tags with 2 finite observations each. K5 complete. K6 has not started.
  - [06:09:44 log](results/2026-12-19/k5/tensorboard_verification.log)

### K6 | 19–20 December 2026

All times use UTC+07. [Experiment and analysis](results/2026-12-20/k6/training_summary.md) · [Manifest](results/2026-12-20/k6/experiment_manifest.json) · [Model hashes and saved iterations](results/2026-12-20/k6/checkpoint_inventory.csv).

- 2026-12-19 | K6 train seed 0 | f41f50e | `.venv/Scripts/python.exe scripts/04_train_decima.py --config configs/train/decima_small.yaml --seed 0` | 510.094 s last observed | INTERRUPTED after 51/500 iterations. Two loadable checkpoints. No recorded exit status or fatal traceback.
  - [06:38:02 run record](results/2026-12-19/k6/interrupted/interruption.json). Both processes were absent at the next check. Preserved this attempt and restarted from the original initialization in a new directory. The checkpoint format lacks optimizer and RNG state.

- 2026-12-20 | K6 train seed 0 | f41f50e | `.venv/Scripts/python.exe scripts/04_train_decima.py --config configs/train/decima_small.yaml --seed 0 --out results/train/decima_small_20261220/seed0` | 6097.125 s | PASS. Trainer seed 0, 500/500 iterations, 20/20 checkpoints loaded and 8 TensorBoard tags with 500 finite values each.
  - [03:05:51 log](results/2026-12-20/k6/seed0/training.log) · [Verification](results/2026-12-20/k6/seed0/verification.log). Exit 0. Native CPU extensions. Gymnasium observation dtype warning retained.

- 2026-12-20 | K6 train seed 1 | f41f50e | `.venv/Scripts/python.exe scripts/04_train_decima.py --config configs/train/decima_small.yaml --seed 1 --out results/train/decima_small_20261220/seed1` | 6068.297 s | PASS. Trainer seed 100000, 500/500 iterations, 20/20 checkpoints loaded and 8 TensorBoard tags with 500 finite values each.
  - [04:47:36 log](results/2026-12-20/k6/seed1/training.log) · [Verification](results/2026-12-20/k6/seed1/verification.log). Exit 0. Native CPU extensions. Gymnasium observation dtype warning retained.

- 2026-12-20 | K6 train seed 2 | f41f50e | `.venv/Scripts/python.exe scripts/04_train_decima.py --config configs/train/decima_small.yaml --seed 2 --out results/train/decima_small_20261220/seed2` | 6027.922 s | PASS. Trainer seed 200000, 500/500 iterations, 20/20 checkpoints loaded and 8 TensorBoard tags with 500 finite values each.
  - [06:28:51 log](results/2026-12-20/k6/seed2/training.log) · [Verification](results/2026-12-20/k6/seed2/verification.log). Exit 0. Native CPU extensions. Gymnasium observation dtype warning retained.

### K6 | 21 December 2026

All times use UTC+07. [Five-seed analysis](results/2026-12-21/k6/training_summary.md) · [Manifest](results/2026-12-21/k6/experiment_manifest.json) · [100 checkpoint records](results/2026-12-21/k6/checkpoint_inventory.csv). Seeds 0–2 are unchanged. No validation or test runs.

- 2026-12-21 | K6 train seed 3 | 106de92 | `.venv/Scripts/python.exe scripts/04_train_decima.py --config configs/train/decima_small.yaml --seed 3 --out results/train/decima_small_20261220/seed3` | 6489.094 s | PASS. Trainer seed 300000, 500/500 iterations, 20/20 checkpoints loaded and 8 TensorBoard tags with 500 finite values each.
  - [02:13:13 log](results/2026-12-21/k6/seed3/training.log) · [Verification](results/2026-12-21/k6/seed3/verification.log). Exit 0. Native CPU extensions. Gymnasium observation dtype warning retained.

- 2026-12-21 | K6 train seed 4 | 106de92 | `.venv/Scripts/python.exe scripts/04_train_decima.py --config configs/train/decima_small.yaml --seed 4 --out results/train/decima_small_20261220/seed4` | 6667.984 s | PASS. Trainer seed 400000, 500/500 iterations, 20/20 checkpoints loaded and 8 TensorBoard tags with 500 finite values each.
  - [04:01:30 log](results/2026-12-21/k6/seed4/training.log) · [Verification](results/2026-12-21/k6/seed4/verification.log). Exit 0. Native CPU extensions. Gymnasium observation dtype warning retained.

### K6b | 21 December 2026 · verification of the five existing runs

- 23:06:18 UTC+07 | 1498332 | The desktop app updated during the first recheck, after both file inventories matched and before the first model-load result. The partial log is retained locally at `artifacts/k6b_20261221/check_230618.log`. This affected verification only. Training had finished at 05:52:38.
- 23:07:02–23:07:49 UTC+07 | 1498332 | `.venv/Scripts/python.exe -B -u docs/results/2026-12-21/k6/k6b_recheck.py` | Exit 0. [PASS for all five seeds](results/2026-12-21/k6/k6b_recheck.log). The original verifiers loaded all 100 checkpoints, checked 40 worker logs and confirmed 20,000 finite training scalar values in 2,500 iterations. Seed 3 had passed verification before seed 4 launched at 04:01:30. No training outputs were overwritten.
- By 23:08:02 UTC+07 | 1498332 | `.venv/Scripts/python.exe -B docs/results/2026-12-21/k6/curves.py --output artifacts/k6b_20261221/replot` | All five figures and four CSVs matched the archived files by SHA-256. [K6b results and reproduction steps](results/2026-12-21/k6/training_summary.md). The interrupted 19 December run remains separate and untouched.

### K8a | 22–23 December 2026

- 2026-12-22T08:17:55+07:00 | K8a seed 0 | 25deca5 | `.venv/Scripts/python.exe -B -u scripts/05_select_checkpoint.py --run results/train/decima_small_20261220/seed0 --env configs/env/tpch_small.yaml` | 1078.906 s | Exit 0. [20 checkpoints × 20 validation episodes](results/2026-12-23/k8a/seed0/val_checkpoints.csv), [selected interval 475](results/2026-12-23/k8a/seed0/best.json).
- 2026-12-23T03:17:24+07:00 | K8a seed 1 | e2cf38a | `.venv/Scripts/python.exe -B -u scripts/05_select_checkpoint.py --run results/train/decima_small_20261220/seed1 --env configs/env/tpch_small.yaml` | 1910.687 s | Exit 0. [20 checkpoints × 20 validation episodes](results/2026-12-23/k8a/seed1/val_checkpoints.csv), [selected interval 475](results/2026-12-23/k8a/seed1/best.json).
- 2026-12-23T03:49:16+07:00 | K8a seed 2 | e2cf38a | `.venv/Scripts/python.exe -B -u scripts/05_select_checkpoint.py --run results/train/decima_small_20261220/seed2 --env configs/env/tpch_small.yaml` | 1918.609 s | Exit 0. [20 checkpoints × 20 validation episodes](results/2026-12-23/k8a/seed2/val_checkpoints.csv), [selected interval 475](results/2026-12-23/k8a/seed2/best.json).
- 2026-12-23T04:21:15+07:00 | K8a seed 3 | e2cf38a | `.venv/Scripts/python.exe -B -u scripts/05_select_checkpoint.py --run results/train/decima_small_20261220/seed3 --env configs/env/tpch_small.yaml` | 1823.547 s | Exit 0. [20 checkpoints × 20 validation episodes](results/2026-12-23/k8a/seed3/val_checkpoints.csv), [selected interval 375](results/2026-12-23/k8a/seed3/best.json).
- 2026-12-23T04:51:40+07:00 | K8a seed 4 | e2cf38a | `.venv/Scripts/python.exe -B -u scripts/05_select_checkpoint.py --run results/train/decima_small_20261220/seed4 --env configs/env/tpch_small.yaml` | 1835.110 s | Exit 0. [20 checkpoints × 20 validation episodes](results/2026-12-23/k8a/seed4/val_checkpoints.csv), [selected interval 500](results/2026-12-23/k8a/seed4/best.json).

Seed 0 ran before K4 merged. The merge added documentation only. On 23 December the [preflight](results/2026-12-23/k8a/preflight.log) reloaded all 100 models. At 03:19 UTC+07 the interrupted 19 December attempt moved from `results/train/decima_small/seed0` to `results/train/_interrupted_20261219/seed0`. All [16 file hashes](results/2026-12-23/k8a/interrupted_files.csv) matched after relocation. Only `decima_small_20261220/seed0` through `seed4` contributed to [selection](results/2026-12-23/k8a/selection.csv). [Frozen protocol](k8_freeze.md).

### K8 | 23 December 2026 · K8-20261223-01

- 2026-12-23T05:22:56+07:00 to 2026-12-23T05:52:14+07:00 | ee22d35 | `.venv/Scripts/python.exe -B -u scripts/06_evaluate.py --env configs/env/tpch_small.yaml --split test --methods random fifo fair sjf_cp srpt_cp weighted_fair:alpha=-1.25 --decima-runs results/train/decima_small_20261220/seed0 results/train/decima_small_20261220/seed1 results/train/decima_small_20261220/seed2 results/train/decima_small_20261220/seed3 results/train/decima_small_20261220/seed4` | 1758.313 s | Exit 0. One held-out run after the [protocol commit](k8_freeze.md). [550 episodes](results/2026-12-23/k8/episodes.csv), 27,500 completed job records, 50 matched arrival sequences. The [manifest](results/2026-12-23/k8/manifest.json) records SHA-256 hashes and metadata for the original files.
- 05:52:31 UTC+07 | ee22d35 | `.venv/Scripts/python.exe -B -u scripts/07_analyze.py --in results/final/tpch_small_test --reference Decima` | Exit 0. [Analysis](results/2026-12-23/k8/README.md) and [replication report](results/2026-12-23/k8/replication_results.pdf). Decima ranked second by average JCT. It beat Fair and FIFO and trailed SRPT-CP by 1.75 s (Holm-adjusted p = 0.0262).
- 05:52:34 UTC+07 | ee22d35 | [Post-run verification](results/2026-12-23/k8/check_results.py) | Exit 0. [All checks passed](results/2026-12-23/k8/result_checks.log). No retuning or test rerun.

### K9 exploratory analysis | 27 December 2026

- Source: K8-20261223-01, originally on e69d4ae and merged into main at 1df9942 (PR #5). No change in the evaluation tree. On Windows 11, Python 3.11.9, NumPy 1.26.0, pandas 2.1.1 and SciPy 1.11.2. The K8 archive checker passed on 550 episodes and 27,500 records. All 100 local K6 checkpoints matched the inventory and loaded with finite CPU tensors.
- 10:46–10:58 UTC+07, offline only. Ran `.venv/Scripts/python.exe -B docs/results/2026-12-27/k9/analyze.py` on the original jobs.csv (SHA-256 0235111623946838a8cb8810ea1fd4e41630d8ce3391dd2b4dfd7de17a2c5aca) and K2 template catalogue. Kept all models and the 50 matched workloads. Final full-output run exited 0 after an earlier console pipeline stopped reading at the first line. Recomputed groups.csv matched the previous checksum. No simulator, test evaluation, training or tuning was invoked.
- [Group statistics](results/2026-12-27/k9/groups.csv) and [within-workload differences](results/2026-12-27/k9/pairs.csv). Holm correction across 24 exploratory paired contrasts. Decima trailed SRPT-CP at 5 GB and 10 GB. Each partition reconciles to the K8 mean effect. See [K9](k9_failure_analysis.md) and [proposed ablations](k10_proposal.md). New experiments await review and an independent evaluation protocol.
