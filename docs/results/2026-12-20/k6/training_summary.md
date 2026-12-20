# K6 • Decima training on TPC-H

**Completed on 20 December 2026.** Three independent initializations ran for 500 iterations each. All 60 checkpoints loaded and all 12,000 recorded scalar values were finite. Average concurrent jobs and the simulator’s buffered job duration decreased across all three training runs. The trainer did not log returns, so the optimization objective cannot be reconstructed from these curves. No checkpoint was selected on validation and no held-out workload was used.

[Combined curves](figures/learning_curve_all_seeds.png) · [Mean and sample SD](figures/learning_curve_mean_std.png) · [PPO diagnostics](figures/ppo_diagnostics.png) · [Raw metrics](training_metrics.csv) · [Experiment manifest](experiment_manifest.json)

## Execution

The local branch `k6/decima-training` used clean commit `f41f50e1c993f351fc8e11ab70e5a738a40db803` for every launch. This includes the Windows graph index fix from K5 and the fetched main branch. The [environment](environment.txt) and [package list](pip_freeze.txt) record the K5 checks. Python 3.11.9 used CPU PyTorch 2.0.1, PyG 2.3.1, native torch-scatter 2.1.1 and torch-sparse 0.6.17. Rechecking all 154 TPC-H templates, four K5 models and the smoke TensorBoard file succeeded. K5 recorded 35 passing tests.

The official [training YAML](../../../../configs/train/decima_small.yaml) references [tpch_small](../../../../configs/env/tpch_small.yaml). There were 10 executors and up to 50 jobs per episode. The arrival rate was 0.00000956 jobs/ms, with estimated offered load 0.8497 from [K2](../../2026-12-01/k2/README.md). Rollouts used exponential time limits with a mean of 20,000,000 ms. DecimaScheduler used embedding dimension 16. Each CPU PPO iteration used two input sequences and four rollouts each. The configuration specified three epochs, ten batches, clipping 0.2, target KL 0.01, entropy coefficient 0.04, discount rate 0.005, Adam at 0.0003 and gradient norm cap 0.5. All settings matched the plan. Only the output path was redirected to protect earlier work.

| Seed | Train sequence seeds, inclusive | Elapsed | CPU seconds | Peak summed RSS, MiB | Verified models | Iteration saved in interval 500 |
|---|---|---:|---:|---:|---:|---:|
| [0](seed0/verification.log) | 0–999 | 1 h 41 min 37 s | 39,190.8 | 2,754.7 | 20 | 484 |
| [1](seed1/verification.log) | 100000–100999 | 1 h 41 min 08 s | 38,873.6 | 2,756.6 | 20 | 492 |
| [2](seed2/verification.log) | 200000–200999 | 1 h 40 min 28 s | 39,018.1 | 2,731.0 | 20 | 499 |

The three successful processes ran sequentially from 03:05:51 to 08:09:19 UTC+7. Their measured durations sum to 18,193.344 s (5 h 03 min 13 s). The wall-clock span includes about 15 s between processes. The final verification finished at 08:09:30. Approximate process-tree CPU use was 32.52 core-hours. Sampling every two seconds can miss brief peaks and final CPU time. RSS sums may double-count shared pages. [Runtime details](runtime_summary.csv) include memory and disk headroom.

On 19 December, the [first seed 0 attempt](../../2026-12-19/k6/interrupted/interruption.json) stopped after 51 reported iterations. The last sample recorded 510.094 s. The host later showed no running trainer or monitor. No exit code or fatal traceback identified the cause. Both checkpoints remain under `results/train/decima_small/seed0`. The checkpoint format lacks optimizer and RNG state for exact resumption. A fresh run started from the configured seed in a new directory. The partial attempt contributes to neither the training summaries nor the curves. Total observed execution including that attempt was at least 18,703.438 s.

## Learning behavior

Each cell compares the arithmetic mean of raw TensorBoard scalars in iterations 1–50 with iterations 451–500. The final row uses the three seed means with sample standard deviation (denominator 2). The 50 iterations within a seed are correlated. They are not 50 independent replications.

| Seed | Average concurrent jobs | Buffered duration (s) | Entropy |
|---|---:|---:|---:|
| [0](figures/learning_curve_seed0.png) | 2.026 → 1.326 | 232.74 → 147.10 | 0.365 → 0.265 |
| [1](figures/learning_curve_seed1.png) | 2.070 → 1.434 | 229.80 → 153.36 | 0.359 → 0.243 |
| [2](figures/learning_curve_seed2.png) | 1.847 → 1.312 | 211.51 → 139.29 | 0.343 → 0.236 |
| Mean ± SD | 1.981 ± 0.118 → 1.357 ± 0.067 | 224.69 ± 11.50 → 146.58 ± 7.05 | 0.355 ± 0.011 → 0.248 ± 0.015 |

The mean number of concurrent jobs declined by 31.5% and buffered duration by 34.8% between these windows. The most pronounced change occurred early. Mean duration was 166.07 s in iterations 51–100, 148.28 s in 201–300 and 147.91 s in 301–400. The last two 50-iteration windows averaged 146.64 and 146.58 s. This suggests an aggregate plateau, with different late trajectories.

- Seed 0 stayed near 1.33 concurrent jobs after iteration 300. Mean duration rose slightly from 144.43 to 147.10 s in the last two windows.
- Seed 1 rose from 144.67 to 153.36 s in those windows. Its late duration SD across iterations was 24.57 s, the largest of the three. The same window also had more arrivals and completed jobs than the preceding one.
- Seed 2 had a temporary increase in duration in iterations 301–400, then declined from 150.82 to 139.29 s in the last two windows. It finished with the lowest late-window duration. Its distinct input sequences preclude ranking models on these training averages.

The simulator averages durations from a buffer of up to 200 completed jobs per worker. Different sequences, stochastic episode horizons and overlapping buffers limit comparisons. Concurrent jobs is a training diagnostic used by the trainer for checkpointing. Neither curve measures held-out JCT. The averages cannot establish convergence, causal gains or superiority over heuristics.

### Stability

All 24 worker logs across three runs matched the expected seed schedules. The trainer printed 6, 15 and 9 KL early-stop messages for seeds 0, 1 and 2. These ended the remaining PPO updates within an iteration when a minibatch exceeded 0.015. The logged per-iteration KL magnitude averages over minibatches, so it can remain below this threshold. All 1,500 iterations completed. Average policy loss magnitude moved from 0.001431 to 0.001082 and approximate KL from 0.001657 to 0.002409 between the early and late windows. Entropy dropped early, but all 25-iteration entropy means exceeded 0.20. The available diagnostics show fluctuations without sustained collapse. Entropy alone cannot rule out poor scheduling decisions.

Gymnasium issued a passive checker warning about int32 observations. No fatal worker exceptions, nonfinite logged values or nonfinite checkpoint tensors were detected. The trainer did not export gradient norms, reward or discounted return. No such values were inferred. A local plotting cache permission error during evidence preparation was resolved by setting MPLCONFIGDIR inside the ignored artifacts directory.

## Reproducibility and K8 handoff

The [journal](../../../03_nhat_ky_thuc_nghiem.md) and [manifest](experiment_manifest.json) record commands, PIDs, timestamps, configuration hashes and software versions. Training used fresh directories because trainer initialization clears existing checkpoint and stdout folders. The archived runner is a record of the original launch. Do not relaunch into existing outputs.

1. Preserve `results/train/decima_small_20261220/seed0`, `seed1` and `seed2` locally. The [transfer inventory](transfer_inventory.csv) lists 132 files with SHA-256 hashes, including the three YAML inputs, run configs, metadata, main logs, 60 models and 60 state files. Transfer the corresponding source commit and this evidence directory as well if changing machines. Recreate the matching environment and verify the 154 profiles locally. Raw data, events and checkpoints stay outside Git.
2. Keep the three raw event files in each run’s respective `tb/` directory for direct replay. Their sizes and hashes appear in the manifest. The [checkpoint inventory](checkpoint_inventory.csv) separates the interval endpoint from the actual saved rollout iteration. Each model is 95,823 bytes, or 5,749,380 bytes total. The trainer keeps the lowest recorded average job count in each interval and snapshots weights before that iteration’s update. State JSON uses zero-based indexing. These interval snapshots are candidates for later validation.
3. To regenerate the figures from the raw event files, run the first command below from the repository root. The second uses the archived CSV alone. The [plotting script](curves.py) preserves raw values, applies a trailing 25-iteration arithmetic mean with full windows only and plots the per-iteration mean ± sample SD of the three raw seed values. [Window summaries](windows.csv) and [pointwise statistics](mean_std.csv) are separate. Six PNGs are stored at 300 DPI.

```powershell
.venv\Scripts\python.exe docs/results/2026-12-20/k6/curves.py --output artifacts/k6_replot
.venv\Scripts\python.exe docs/results/2026-12-20/k6/curves.py --from-csv
```

For K7, document the MDP and differences from the original Decima training procedure. At the K8 gate, select one checkpoint per seed on the declared validation split, freeze all choices and only then perform the separate one-time test evaluation.
