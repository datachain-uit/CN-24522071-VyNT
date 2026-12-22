# K6 · Decima training across five seeds

**21 December 2026** · Seeds 3 and 4 completed the series of five CPU runs. Each run produced 500 PPO iterations and 20 loadable checkpoints. The five runs contain 20,000 finite TensorBoard values. All five showed lower average concurrent job counts and buffered job durations in the last 50 iterations than in the first 50.

[Previous three-seed report](../../2026-12-20/k6/training_summary.md) · [Experiment journal](../../../03_nhat_ky_thuc_nghiem.md) · [Manifest](experiment_manifest.json) · [Training metrics](training_metrics.csv)

## K6b acceptance check · 21 December 2026

**PASS against the five-run criteria in the 21 December review, sections 6.2 and 6.4.** Both requested runs were already complete at evidence commit `1498332`. The audit reused the original files. It neither relaunched a trainer nor changed any initialization, hyperparameter, split or workload. All five seeds remain in scope for K8. The training duration scalar below measures buffered completions and cannot be used to infer evaluation average JCT or compare against a baseline.

| Seed | Trainer seed | Iterations | Checkpoints | Reloaded | Train exit | Runtime (s) | Recheck |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0 | 500 | 20 | 20 | 0 | 6,097.125 | PASS |
| 1 | 100000 | 500 | 20 | 20 | 0 | 6,068.297 | PASS |
| 2 | 200000 | 500 | 20 | 20 | 0 | 6,027.922 | PASS |
| 3 | 300000 | 500 | 20 | 20 | 0 | 6,489.094 | PASS |
| 4 | 400000 | 500 | 20 | 20 | 0 | 6,667.984 | PASS |
| **Total** | | **2,500** | **100** | **100** | | **31,350.422** | **PASS** |

The [recheck log](k6b_recheck.log) records the run metadata and TensorBoard hashes, verifier output and observed sample gaps. The [audit script](k6b_recheck.py) compared the original 132 inventory entries with the expanded set of 218 and verified file sizes and SHA-256 digests against the local runs. It used the [20 December verifier](../../2026-12-20/k6/verify.py) for seeds 0–2 and the [21 December verifier](verify.py) for seeds 3–4. Only the expected source commit and local evidence directory differ between verifiers. Each ran in a temporary directory with byte-checked copies because the verifier writes CSVs. All 100 checkpoint records and 2,500 iteration records matched the archive. Each seed had every interval endpoint from 25 through 500, in steps of 25. All 40 worker logs followed their expected seed schedules.

The Git comparison against `f41f50e` was empty for the four training paths below. All 60 entries in the [package list](pip_freeze.txt) matched the active environment and `pip check` passed. The 154 local templates matched the [environment digest](environment.txt). On Windows 11 Pro, the audit found 18.01 GiB of available RAM and 427.5 GiB of free disk space, with no active trainer. The Balanced plan had AC sleep and hibernation idle timeouts of zero. The Windows System log covered the full extension and showed no sleep or resume events from 02:13:13 to 05:52:45 UTC+07. The longest sampling gaps were 30.343 s and 30.297 s. The original launcher did not record the power settings at launch, so the later check cannot establish their historical values.

To repeat the audit, retain the raw run folders and the local `artifacts/k6_20261220/seed0` through `seed2` and `artifacts/k6_20261221/seed3` through `seed4` records, including the launcher and verifier in each parent directory. From the repository root, use a fresh plot destination. The audit regenerated all four CSVs and five PNGs from the event files and matched the archived SHA-256 digests byte for byte.

```powershell
git diff f41f50e -- src scripts third_party configs
.venv/Scripts/python.exe -B -u docs/results/2026-12-21/k6/k6b_recheck.py
.venv/Scripts/python.exe -B docs/results/2026-12-21/k6/curves.py --output artifacts/k6b_replay
```

## Training results

![Trailing 25-iteration means of concurrent jobs and buffered duration for seeds 0 through 4](figures/learning_curve_all_seeds.png)

Each arrow compares iterations 1–50 with iterations 451–500. We first averaged the raw training scalars within each window for each seed. The last row reports the unweighted mean and sample standard deviation across five seed means (denominator 4). Iterations within one seed are correlated.

| Seed | Concurrent jobs | Buffered job duration (s) | Entropy |
|---|---:|---:|---:|
| [0](../../2026-12-20/k6/figures/learning_curve_seed0.png) | 2.026 → 1.326 | 232.74 → 147.10 | 0.365 → 0.265 |
| [1](../../2026-12-20/k6/figures/learning_curve_seed1.png) | 2.070 → 1.434 | 229.80 → 153.36 | 0.359 → 0.243 |
| [2](../../2026-12-20/k6/figures/learning_curve_seed2.png) | 1.847 → 1.312 | 211.51 → 139.29 | 0.343 → 0.236 |
| [3](figures/learning_curve_seed3.png) | 1.809 → 1.250 | 204.35 → 137.41 | 0.351 → 0.276 |
| [4](figures/learning_curve_seed4.png) | 1.935 → 1.339 | 224.58 → 144.90 | 0.369 → 0.260 |
| **Mean ± SD** | **1.937 ± 0.112 → 1.332 ± 0.066** | **220.60 ± 12.19 → 144.41 ± 6.38** | **0.357 ± 0.010 → 0.256 ± 0.016** |

Across the five seeds, average concurrency fell by 31.2% and buffered duration by 34.5%. Most of the change came early. Duration averaged 163.07 s in iterations 51–100 and 149.61 s in iterations 201–300. From the penultimate to the final 50-iteration window it fell by just 0.71 s overall. Seed 3 went from 142.14 to 137.41 s while seed 4 rose from 143.57 to 144.90 s. Late changes varied across seeds.

The simulator buffers up to 200 completed jobs per worker for the duration metric. The trainer did not log returns, rewards or gradient norms. These training curves describe behavior on sampled training workloads. They do not establish held-out performance or identify a checkpoint for deployment. The decision to extend the series came after the first three runs were available. All five completed runs contribute to the aggregate.

[Window means by seed](windows.csv) · [Window statistics](window_summary.csv) · [Pointwise statistics](mean_std.csv) · [Mean and sample SD plot](figures/learning_curve_mean_std.png) · [PPO diagnostics](figures/ppo_diagnostics.png)

## Execution and checks

The first three runs used `f41f50e`. The two new launches used clean commit `106de9224ff7bcb39346ef0d10e5a6dd07b6121a`, which changed only documentation and research evidence. The [training configuration](../../../../configs/train/decima_small.yaml), [TPC-H environment](../../../../configs/env/tpch_small.yaml), 154 templates and [software environment](environment.txt) stayed fixed. Each new run started from its own initialization using the seed index and a fresh output directory. Each iteration used two input sequences with four rollouts each, 10 executors and a cap of 50 jobs per episode.

| Seed | Sequence seeds, inclusive | Elapsed | Verified models | Saved iteration in last interval | KL stops |
|---|---|---:|---:|---:|---:|
| [0](../../2026-12-20/k6/seed0/verification.log) | 0–999 | 1 h 41 min 37 s | 20 | 484 | 6 |
| [1](../../2026-12-20/k6/seed1/verification.log) | 100000–100999 | 1 h 41 min 08 s | 20 | 492 | 15 |
| [2](../../2026-12-20/k6/seed2/verification.log) | 200000–200999 | 1 h 40 min 28 s | 20 | 499 | 9 |
| [3](seed3/verification.log) | 300000–300999 | 1 h 48 min 09 s | 20 | 477 | 13 |
| [4](seed4/verification.log) | 400000–400999 | 1 h 51 min 08 s | 20 | 494 | 4 |

Seeds 3 and 4 ran sequentially from 02:13:13 to 05:52:38 UTC+07 on 21 December. Both exited with code 0. Their training times sum to 13,157.078 s (3 h 39 min 17 s), excluding the eight seconds between runs. [All five successful runs](runtime_summary.csv) took 31,350.422 s (8 h 42 min 30 s) in total and approximately 55.49 CPU core-hours. This excludes the [interrupted first attempt at seed 0](../../2026-12-19/k6/interrupted/interruption.json). The two-second resource samples can miss brief peaks and summed RSS can include shared pages more than once.

The verifier checked all eight workers per run against the expected sequence schedule, compared the main logs with TensorBoard and loaded each checkpoint on CPU. Each model had 42 finite tensors. Seeds 3 and 4 produced the same Gymnasium passive checker warning about `int32` observations seen in the earlier runs. The [seed 3 log](seed3/training.log) and [seed 4 log](seed4/training.log) record 13 and 4 KL stops respectively. A minibatch above 0.015 ends the remaining PPO updates for that iteration. Both runs reached iteration 500.

## Reproduction and handoff

The [archive script](archive.py) checked the original 132 file hashes and compared all earlier scalar records with the original CSV. The [transfer inventory](transfer_inventory.csv) now covers 218 files including all 100 models and their state files. Keep `results/train/decima_small_20261220/seed0` through `seed4` locally, including the five raw TensorBoard files whose hashes appear in the manifest. The date in the path identifies the start of the series. Raw checkpoints, event files and TPC-H inputs remain outside Git.

The [checkpoint inventory](checkpoint_inventory.csv) gives each interval endpoint and the actual saved iteration. Every 25 iterations the trainer keeps the weights from before the update with the lowest recorded average job count in that interval. The table uses one-based iteration numbers. State JSON uses zero-based indices. No validation, checkpoint selection or test evaluation took place in K6. Preserve all five sets for the later K8 evaluation.

To reproduce the figures from the committed CSV, run the first command from the repository root. The second extracts the local event files into a separate output directory. The plots use full trailing 25-iteration windows. The shaded band uses the sample SD of the five raw observations at each iteration.

```powershell
.venv/Scripts/python.exe docs/results/2026-12-21/k6/curves.py --from-csv
.venv/Scripts/python.exe docs/results/2026-12-21/k6/curves.py --output artifacts/k6_replot_five
```

The archived [runner](run.py) and [verifier](verify.py) document this launch. Use a fresh output directory for any future training because trainer initialization clears existing checkpoints and logs.
