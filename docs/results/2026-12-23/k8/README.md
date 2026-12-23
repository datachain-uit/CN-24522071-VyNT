# K8 | Decima under continuous TPC-H arrivals

**Run K8-20261223-01 completed once on 23 December 2026.** SRPT-CP had the lowest mean job completion time (JCT), 148.70 s. Decima ranked second at 150.45 s. All 550 episodes finished, with 50 completed jobs per episode. The [two-page report](replication_results.pdf) covers performance, paired effects, seed variation and the comparison with Mao et al.

## Results

The [protocol](../../../k8_freeze.md) was committed at `ee22d3514dac40a2ab69875e23b3749e0c830e0a` after [2,000 validation episodes](../k8a/manifest.json). Each model used its own [validation winner](../k8a/selection.csv). The tuned Weighted-Fair setting was [alpha = -1.25](../../2026-12-01/k4/tuning/best.json). All seven methods used the same 50 workload seeds. Each Decima observation in the table averages the five model results for one workload before aggregation across workloads.

| Scheduler | Mean JCT ± sample SD (s) | 95% CI of mean (s) | Decima wins | Adjusted p |
|---|---:|---:|---:|---:|
| SRPT-CP | 148.70 ± 46.71 | 136.36 to 161.95 | 18/50 | 0.0262 |
| Decima | 150.45 ± 48.92 | 137.57 to 164.49 | — | — |
| SJF-CP | 169.78 ± 57.06 | 154.56 to 186.01 | 50/50 | <0.001 |
| Weighted-Fair | 184.30 ± 79.30 | 163.93 to 206.85 | 49/50 | <0.001 |
| Fair | 205.31 ± 90.90 | 181.68 to 231.44 | 50/50 | <0.001 |
| FIFO | 236.16 ± 132.54 | 201.85 to 274.84 | 50/50 | <0.001 |
| Random | 333.26 ± 192.29 | 284.05 to 388.89 | 50/50 | <0.001 |

**H1.** Decima reduced average JCT by 54.86 s against Fair and 85.71 s against FIFO. Both comparisons support H1. The mean of the paired relative improvements was 23.44% and 29.64%, respectively.

**H2.** The two-sided comparison favored SRPT-CP. Decima took 1.75 s longer on average (paired bootstrap 95% CI 0.41 to 3.24 s). The average relative disadvantage was 0.97% (95% CI 0.17% to 1.75%). Workload difficulty varied substantially. Pairing each workload with itself isolated the smaller difference between schedulers. The adjusted p-value comes from two-sided Wilcoxon signed-rank tests with Holm adjustment across all six comparisons. Confidence intervals are individual percentile intervals with 10,000 bootstrap resamples.

The [five model means](per_training_seed.csv) ranged from 150.03 to 151.35 s, with [sample SD 0.54 s](train_seed_spread.csv). That SD measures variation across trained models. The 48.92 s SD in the table measures variation across workload means. The [job CDF](jct_cdf.png) pools 2,500 observations per baseline and 12,500 for Decima. The statistical tests use 50 pairs.

![Empirical CDF of job completion time by scheduler](jct_cdf.png)

## Scope of replication

In [Mao et al., SIGCOMM 2019](https://doi.org/10.1145/3341302.3342080), §7.2, Figure 9b on p. 277 and the continuous-arrival discussion on p. 278, Decima ranked ahead of optimized weighted fair. This ordering held here. Their continuous-arrival comparison did not include SRPT-CP. The original experiment used 1,000 arriving jobs and 25 Spark workers with two executors each. This approximate replication used spark-sched-sim, 10 executors, 50 jobs per workload, roughly 85% offered load, and PPO in place of REINFORCE. The training budget was 500 iterations with 16-dimensional embeddings. These differences limit cross-study comparisons to trends and rankings.

## Evidence and verification

- [Run manifest](manifest.json), [environment and exact arguments](meta.json), [progress](test.log), [evaluation output](evaluate.log), [analysis output](analysis.log) and [integrity checks](result_checks.log). Rounded console values are for monitoring. The CSV files preserve numeric precision.
- [Episode records](episodes.csv), [workload means](paired_workloads.csv), [job durations for the CDF](cdf_observations.csv), [JCT summary](summary_avg_jct_s.csv), [paired tests and relative effects](paired_Decima.csv) and [paired differences in seconds](paired_effects_seconds.csv). The sign convention in the CSVs is baseline minus Decima.
- Secondary summaries cover [p95 JCT](summary_p95_jct_s.csv), [makespan](summary_makespan_s.csv), [executor utilization](summary_executor_utilization.csv) and [decision time](summary_mean_decision_ms.csv). These comparisons are descriptive.

Step 06 has already run. Retain the raw files in `results/final/tpch_small_test` locally. The [verification script](check_results.py) uses those files and the frozen local models. It checks job identities and arrivals across policies, recomputes mean and p95 JCT from jobs, verifies checkpoint hashes and checks the statistical outputs. To inspect the existing results with no new simulation, use the following commands from the repository root.

```powershell
.venv/Scripts/python.exe -B -u scripts/07_analyze.py --in results/final/tpch_small_test --reference Decima
.venv/Scripts/python.exe -B docs/results/2026-12-23/k8/check_results.py
```
