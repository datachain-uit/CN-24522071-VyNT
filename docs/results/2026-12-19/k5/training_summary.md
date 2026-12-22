# K5 Decima smoke training | 19 December 2026

**Passed after a Windows index-type fix.** The original smoke configuration completed both PPO iterations and saved two loadable models. A separate run produced readable TensorBoard data. These checks cover execution, serialization and instrumentation only. They provide no evidence of scheduling quality or convergence.

## Run record

Local branch `k5/decima-smoke` started at remote K5 tip `c4d5448` and fast-forwarded to `origin/main` at `e5bd294d9abe7660721d20660b8bce26bd037159`. The K4 branch remained separate. The original failure used the clean base. Both successful runs record `-dirty` because the [compatibility patch](windows_indices.patch) and third-party notice were local. No training configuration, dependency pin, scheduling decision rule, reward or split changed.

| Attempt | Elapsed | Exit | Iterations | Sampled CPU seconds | Peak summed working sets | Evidence |
|---|---:|---:|---:|---:|---:|---|
| Original, before patch | 15.282 s | 1 | 0/2 | 10.55 | 807.8 MiB | [Failure](smoke_failed.log), [worker output](failed/worker_excerpt.log) |
| Official, TensorBoard off | 20.713 s | 0 | 2/2 | 35.75 | 858.7 MiB | [Log](smoke_training.log), [config](official/config.yaml), [metadata](official/meta.json) |
| TensorBoard on | 20.862 s | 0 | 2/2 | 36.28 | 856.7 MiB | [Log](tensorboard_training.log), [config](tensorboard/config.yaml), [metadata](tensorboard/meta.json) |

Wall time includes interpreter and worker startup through process exit. [Monitor](monitor.py) sampled the process tree about every 0.5 s. CPU seconds can miss the last interval of each process. Summed working sets can include shared pages more than once. These two-worker measurements cannot predict eight-worker memory use or wall time.

Both successful runs used `tpch_debug`, 10 executors, 20 jobs, PPO, DecimaScheduler, CPU, training seed index 0, trainer seed 0, one sequence per iteration, two rollouts per sequence and checkpoint frequency 1. Both workers logged train sequence seeds 0 and 1. No validation or held-out workload ran. The split unit tests check seed ranges only.

## Findings and evidence

- [Environment](environment.txt), [Python setup](python_setup.log), [installation](install.log), [freeze](pip_freeze.txt), [pip check](pip_check.log) and [imports](imports.log) confirm Python 3.11.9 and all 14 direct pins. Native CPU extensions loaded. No fallback. Windows reports Windows 11 Pro via CIM while Python reports the NT 10.0 platform string in metadata. The launcher updated Python Install Manager to 26.5 during extraction.
- [Setup](setup_data.log) fetched TPC-H from the upstream Decima Git repository. [Data check](check_data.log) opened all 308 arrays, checked shapes and stage counts for 154 templates and recorded an aggregate hash. The setup script did not retain the upstream commit.
- The [original suite](pytest.log) passed 35 tests but did not exercise this native sparse path. Both workers failed on the first action. The trainer forwards only the exception object and prints its completion message during cleanup even on failure. The [single-action reproduction](worker_trace.log) recovered the stack down to the torch-sparse column dtype assertion. NumPy 1.26 supplied int32 indices on Windows. The patch converts graph indices and pointers to 64-bit at the PyG boundary. The [same probe](worker_fixed.log) and [35 tests](pytest_fixed.log) then passed.
- Gymnasium emitted a passive checker warning from each worker about a discrete NumPy int32 observation during step. The warning remains visible. The fix is confined to PyG inputs. No exceptions or NaN/Inf markers appeared in successful trainer or worker output. No unlogged intermediate gradients were inspected.
- [Official verification](checkpoint_verification.log) and [TensorBoard verification](tensorboard_verification.log) checked the expanded YAML, metadata, two progress lines, state files and weights through `rlsched.schedulers.decima.make_decima`. Each model contained 42 finite CPU tensors. All 42 differed between iterations. The trainer snapshots rollout weights before each PPO update, so checkpoint 2 reflects the first update. The two runs matched byte for byte at corresponding checkpoints.
- The official run produced no events. The second run generated one 922-byte event file under `results/train/decima_smoke_tb/seed0/tb/`. EventAccumulator returned 8 scalar tags with finite values at steps 0 and 1, including policy loss, entropy and approximate KL divergence. The verification log contains all 16 observations. Binary events remain local.

| Checkpoint path relative to repository | Bytes | SHA-256 prefix |
|---|---:|---|
| results/train/decima_smoke_k5/seed0/checkpoints/1/model.pt | 95,823 | 011b80f53d28 |
| results/train/decima_smoke_k5/seed0/checkpoints/2/model.pt | 95,823 | 3978b44feecf |
| results/train/decima_smoke_tb/seed0/checkpoints/1/model.pt | 95,823 | 011b80f53d28 |
| results/train/decima_smoke_tb/seed0/checkpoints/2/model.pt | 95,823 | 3978b44feecf |

## Reproduction

Use PowerShell from a fresh checkout of the base SHA. The historical commands below use the original paths. The trainer clears its stdout and checkpoint directories on startup. For a repeat, choose unused output paths and pass them to the verifier too. Apply the patch once if starting at the unmodified base. The default output `results/train/decima_smoke/seed0` holds the failed attempt on this machine.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$ev='docs/results/2026-12-19/k5'
New-Item -ItemType Directory -Force artifacts/k5/evidence | Out-Null
py install --target=artifacts/k5/py311 3.11
artifacts\k5\py311\python.exe -m venv .venv
$py='.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt -r requirements-rl.txt --only-binary=torch,torch-scatter,torch-sparse --disable-pip-version-check --progress-bar off
& $py -m pip check
& $py -m pip freeze
& $py "$ev/imports.py"
& $py scripts/00_setup_data.py
& $py "$ev/check_data.py"
& $py -m pytest -q tests
# Only on the original base, with the evidence folder available
git apply "$ev/windows_indices.patch"
& $py -m pytest -q tests
& $py scripts/04_train_decima.py --config configs/train/decima_smoke.yaml --seed 0 --out results/train/decima_smoke_k5/seed0
& $py "$ev/verify.py" results/train/decima_smoke_k5/seed0
& $py -c "from pathlib import Path; f=Path('configs/train/decima_smoke.yaml').read_bytes(); assert f.count(b'use_tensorboard: false')==1; Path('artifacts/k5/decima_smoke_tb.yaml').open('xb').write(f.replace(b'use_tensorboard: false', b'use_tensorboard: true'))"
& $py scripts/04_train_decima.py --config artifacts/k5/decima_smoke_tb.yaml --seed 0 --out results/train/decima_smoke_tb/seed0
& $py "$ev/verify.py" results/train/decima_smoke_tb/seed0 --tb
```

The archive includes the exact child commands and timestamps in the logs. Temporary helper scripts were copied here from artifacts/k5 and artifacts/k5/evidence. The diagnostic probe reads the failed run's resolved config. The verification script checks this specific base SHA with local edits. Use it only on trusted local checkpoints. Use pip_freeze.txt to constrain transitive versions when reproducing the environment. The event filename, machine paths and temporary paths were omitted or sanitized.

## K6 planning only

Run the three decima_small seeds sequentially on CPU, starting with seed 0. Keep the declared 500 iterations and 2 × 4 rollout configuration. Measure steady-state time per iteration and memory during the first 25 iterations before estimating the remaining time. Confirm the first checkpoint and TensorBoard series. The six physical cores may be oversubscribed by eight workers. K6 throughput has not been measured.
