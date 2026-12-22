# K8 | Evaluation protocol frozen before the held-out run

Recorded 2026-12-23T05:22:22+07:00 on branch k8a. Source commit `e2cf38ab85fdfa6626a1b8f585b1e44d0b4c420d`. The evaluation entry point, simulator, scheduler implementations, training configuration and split file match `f41f50e`. The run metadata must record the commit containing this protocol.

## Locked model choices

We retain all five training seeds. For each run, step 05 minimized mean episode average job completion time (JCT, seconds) on the same 20 validation sequences, 1,000,000–1,000,019. All 20 models per run were eligible. The earliest interval wins an exact tie. Each interval label is the checkpoint directory name. The recorded rollout is one-based and can precede the end of the interval.

| Training seed | Interval | Saved rollout | Validation JCT (s) | Model | SHA-256 |
|---:|---:|---:|---:|---|---|
| 0 | 475 | 455 | 143.760 | `results/train/decima_small_20261220/seed0/checkpoints/475/model.pt` | `16a7a0e87fb44a3cde6dddf75152276fa94156a317b5ecafe619d49189797cbe` |
| 1 | 475 | 451 | 142.630 | `results/train/decima_small_20261220/seed1/checkpoints/475/model.pt` | `9ac8a2dc20339669408ebd3cf32f53f1a91484bbad9d26a6a907f34c599d3bfe` |
| 2 | 475 | 462 | 142.225 | `results/train/decima_small_20261220/seed2/checkpoints/475/model.pt` | `312bbc6112a08d93eb9508fc2537cfc91036e2b42915ae72b8b7e299cfbf02f4` |
| 3 | 375 | 370 | 143.845 | `results/train/decima_small_20261220/seed3/checkpoints/375/model.pt` | `e12c0df850f050823b0e9a894ceedebd7731edf5f70c67e643ec6ca97cc7ea08` |
| 4 | 500 | 494 | 143.163 | `results/train/decima_small_20261220/seed4/checkpoints/500/model.pt` | `7745a81185b6f9daafa69d60cd43f5b8397a9fa19fd1f346e97c125df272ce02` |

[Validation records](results/2026-12-23/k8a/manifest.json) · [Selected checkpoints](results/2026-12-23/k8a/selection.csv) · [K4 alpha selection](results/2026-12-01/k4/tuning/best.json)

## Single evaluation

Run all methods once on the same 50 held-out TPC-H arrival sequences, 2,000,000–2,000,049 inclusive. Each workload has 50 jobs and 10 executors. Use Random, FIFO, Fair, SJF-CP, SRPT-CP, Weighted-Fair with fixed alpha −1.25 and Decima with the five models above. Expect 300 baseline and 250 Decima episodes. No subset, seed removal, model replacement, parameter changes or repeated evaluation after observing test results. Investigate incomplete outputs without re-running the test.

```powershell
.venv/Scripts/python.exe -B -u scripts/06_evaluate.py --env configs/env/tpch_small.yaml --split test --methods random fifo fair sjf_cp srpt_cp weighted_fair:alpha=-1.25 --decima-runs results/train/decima_small_20261220/seed0 results/train/decima_small_20261220/seed1 results/train/decima_small_20261220/seed2 results/train/decima_small_20261220/seed3 results/train/decima_small_20261220/seed4
.venv/Scripts/python.exe -B -u scripts/07_analyze.py --in results/final/tpch_small_test --reference Decima
```

## Outcomes and statistical decisions

- Primary outcome is episode average JCT in seconds, lower is better. Secondary descriptive outcomes are within-episode p95 JCT (s), makespan (s), executor utilization (fraction) and mean scheduler decision time (ms). Report job-level empirical CDFs descriptively.
- For each workload, first average each Decima episode metric equally over all five models. The paired analysis has 50 independent workload units. Also report the sample SD of the five model means across workloads.
- H1 predicts lower mean JCT for Decima than both Fair and FIFO. Require positive mean differences (baseline minus Decima) and adjusted p below 0.05 for both. H2 compares Decima with SRPT-CP in either direction. Use two-sided paired Wilcoxon signed-rank tests with zero differences dropped and Holm correction across all six baseline comparisons. Treat the paired t-test as supplementary. Make no superiority claim without an adjusted significant result in the stated direction.
- Report sample SD, mean paired differences (seconds), win rates, and the mean of 100 × (baseline − Decima) / baseline over paired workloads. Positive values favor Decima. Use percentile 95% bootstrap intervals across workloads for means and paired relative effects, 10,000 resamples with RNG seed 0 as in step 07. Also report analogous paired intervals for mean differences in seconds.
