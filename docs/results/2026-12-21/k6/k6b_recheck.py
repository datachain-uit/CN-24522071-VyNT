"""Run the original K6 verifiers in a temporary copy of the five trusted runs.

From the repository root, use .venv/Scripts/python.exe -B with this file.
The verifiers write CSVs. All such writes stay inside the temporary directory.
"""
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import yaml


ROOT = Path.cwd()
DOC = Path("docs/results/2026-12-21/k6")
OLD = Path("docs/results/2026-12-20/k6")
RUNS = Path("results/train/decima_small_20261220")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def inventory(directory, count):
    records = rows(directory / "transfer_inventory.csv")
    assert len(records) == len({r["path"] for r in records}) == count
    for r in records:
        p = Path(r["path"])
        assert p.stat().st_size == int(r["bytes"]) and sha(p) == r["sha256"], p
    print(directory, "SHA-256 and size matches", count)
    return records


def check(i, run, scratch, metrics, checkpoints, versions):
    evidence = OLD if i < 3 else DOC
    local = Path("artifacts") / ("k6_20261220" if i < 3 else "k6_20261221")
    record = local / f"seed{i}"
    raw = RUNS / f"seed{i}"
    script = evidence / "verify.py"
    for name in ("run.py", "verify.py"):
        assert (local / name).read_text() == (evidence / name).read_text()
    info = load(record / "run.json")
    assert all(run[k] == v for k, v in info.items())
    assert run["status"] == "verified" and run["exit_code"] == 0 and not run["working_tree"]
    assert run["seed"] == i and run["trainer_seed"] == i * 100000
    assert run["sequence_seed_range_inclusive"] == [i * 100000, i * 100000 + 999]
    assert run["directory"] == raw.as_posix()
    meta = load(raw / "meta.json")
    assert meta == load(evidence / raw.name / "meta.json")
    assert meta["versions"] == versions and meta["git_commit"] == run["source"]
    assert meta["argv"] == ["scripts/04_train_decima.py", "--config",
                            "configs/train/decima_small.yaml", "--seed", str(i),
                            "--out", raw.as_posix()]
    assert run["command"] == ".venv/Scripts/python.exe " + " ".join(meta["argv"])
    assert sha(raw / "config.yaml") == run["resolved_config_sha256"]
    cfg = yaml.safe_load((raw / "config.yaml").read_text())
    assert cfg == yaml.safe_load((evidence / raw.name / "config.yaml").read_text())
    del cfg["trainer"]["artifacts_dir"], cfg["trainer"]["seed"]
    event, = (raw / "tb").glob("events.out.tfevents.*")
    assert sha(event) == run["event_sha256"] and event.stat().st_size == run["event_bytes"]
    logs = list((raw / "stdout").glob("*.out")) + [record / "console.log"]
    assert len(logs) == 10
    for log in logs:
        data = log.read_bytes()
        assert not re.search(rb"\b(?:error|failed|fatal|nan|inf|infinity|traceback|exception|aborting)\b", data, re.I), log
    warnings = [s for s in logs[-1].read_text().splitlines() if "Warning:" in s]
    assert len(warnings) == run["console_warnings"] and all("numpy.int32" in s for s in warnings)
    main = (raw / "stdout/main.out").read_text()
    assert main.count("Early stopping due to reaching max kl") == run["kl_early_stops"]
    samples = [json.loads(s) for s in (record / "samples.jsonl").read_text().splitlines()]
    assert samples[-1]["iteration"] == 500 and samples[-1]["checkpoints"] == 20
    assert not any(s["warning"] for s in samples)
    gap = max(b["elapsed_s"] - a["elapsed_s"] for a, b in zip(samples, samples[1:]))

    # Check the copy before calling the unmodified script, including every worker log.
    inputs = [p for p in raw.rglob("*") if p.is_file()]
    inputs += [record / name for name in ("run.json", "console.log")]
    for p in inputs:
        (scratch / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, scratch / p)
        assert sha(p) == sha(scratch / p), p
    print(f"\nSeed {i} | {script.as_posix()} {i} | train exit {run['exit_code']} | {run['elapsed_s']} s")
    print(f"meta.json SHA-256 {sha(raw / 'meta.json')}")
    print(f"Event SHA-256 {sha(event)}")
    print(f"Max sample gap {gap:.3f} s | int32 warnings {len(warnings)} | KL stops {run['kl_early_stops']}")
    subprocess.run([sys.executable, "-B", str(ROOT / script), str(i)], cwd=scratch,
                   env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, check=True)
    saved = rows(scratch / record / "checkpoints.csv")
    assert saved == [r for r in checkpoints if int(r["seed"]) == i]
    assert [int(r["interval_end"]) for r in saved] == list(range(25, 501, 25))
    assert all(int(r["finite_cpu_tensors"]) == 42 for r in saved)
    points = rows(scratch / record / "metrics.csv")
    for point in points:
        point.pop("main_log_avg_jobs")
    assert points == [r for r in metrics if int(r["seed"]) == i]
    print("Verifier exit 0 | 20 checkpoint rows and 500 metric rows match the archive.")
    return cfg


def main():
    if not __debug__ or Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise RuntimeError("Use the K6 .venv with assertions enabled")
    print("Started", datetime.now().astimezone().isoformat(timespec="seconds"))
    manifest = load(DOC / "experiment_manifest.json")
    runs = manifest["runs"]
    assert len(runs) == 5 and runs[:3] == load(OLD / "experiment_manifest.json")["runs"]
    assert all(a["end"] <= a["verified_at"] <= b["start"] for a, b in zip(runs, runs[1:]))
    original = inventory(OLD, 132)
    expanded = inventory(DOC, 218)
    assert expanded[:132] == original
    metrics = rows(DOC / "training_metrics.csv")
    checkpoints = rows(DOC / "checkpoint_inventory.csv")
    assert len(metrics) == 2500 and len(checkpoints) == len({r["sha256"] for r in checkpoints}) == 100
    assert metrics[:1500] == rows(OLD / "training_metrics.csv")
    assert checkpoints[:60] == rows(OLD / "checkpoint_inventory.csv")
    with tempfile.TemporaryDirectory(dir=ROOT / "artifacts", prefix="k6b_") as tmp:
        scratch = Path(tmp)
        for name, expected in manifest["config_files"].items():
            path = Path(name)
            assert sha(path) == expected
            (scratch / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, scratch / path)
            assert sha(scratch / path) == expected
        configs = [check(i, r, scratch, metrics, checkpoints, manifest["versions"])
                   for i, r in enumerate(runs)]
        assert all(c == configs[0] for c in configs)
    print("\nPASS | 5 runs | 2500 iterations | 100 loadable models | 20000 finite training scalars")
    print("Completed", datetime.now().astimezone().isoformat(timespec="seconds"))


if __name__ == "__main__":
    main()
