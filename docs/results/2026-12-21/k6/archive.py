"""Verify and archive the extension after both additional runs finish.

Run from the repository root. The original three-seed archive is read-only.
"""
import re
import shutil
import json
from pathlib import Path
import pandas as pd
from curves import extract, plots
from verify import load, read, sha, SHA

BASE = Path("artifacts/k6_20261221")
RUNS = Path("results/train/decima_small_20261220")
OLD = Path("docs/results/2026-12-20/k6")
OUT = Path("docs/results/2026-12-21/k6")


def clean_copy(source, dest):
    value = read(source)
    for directory, alias in ((Path.cwd(), "<repo>"), (Path.home(), "<home>")):
        for path in (str(directory), directory.as_posix()):
            value = re.sub(re.escape(path), alias, value, flags=re.I)
    value = re.sub(r"\x1b\[[0-9;]*m", "", value)
    dest.write_text("\n".join(line.rstrip() for line in value.strip().splitlines()) + "\n", encoding="utf8")


def archive():
    prior = load(OLD / "experiment_manifest.json")
    assert all(sha(Path(p)) == h for p, h in prior["config_files"].items())
    assert all(load(BASE / f"seed{i}/run.json")["status"] == "verified" for i in (3,4))
    runs = list(prior["runs"])
    inv = [pd.read_csv(OLD / "checkpoint_inventory.csv")]
    costs = pd.read_csv(OLD / "runtime_summary.csv").to_dict(orient="records")
    files = pd.read_csv(OLD / "transfer_inventory.csv").to_dict(orient="records")
    for f in files:
        assert sha(Path(f["path"])) == f["sha256"], f["path"]
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = extract(RUNS)
    pd.testing.assert_frame_equal(metrics[metrics.seed<3], pd.read_csv(
        OLD / "training_metrics.csv",float_precision="round_trip"), check_exact=True)
    for i in (3,4):
        folder = f"seed{i}"
        local, root, dest = BASE/folder, RUNS/folder, OUT/folder
        dest.mkdir(exist_ok=True)
        info = load(local / "run.json")
        assert info["exit_code"] == 0 and info["source"] == SHA and not info["working_tree"]
        meta = load(root / "meta.json")
        assert meta["versions"] == prior["versions"] and meta["pyg_fallback"] is False
        rows = pd.read_csv(local / "checkpoints.csv")
        assert rows.interval_end.tolist() == list(range(25,501,25))
        inv.append(rows)
        raw = pd.read_csv(local / "metrics.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(metrics[metrics.seed==i].reset_index(drop=True), raw[metrics.columns], check_exact=True)
        samples = pd.DataFrame(json.loads(line) for line in read(local/"samples.jsonl").splitlines())
        samples.to_csv(dest/"resources.csv",index=False)
        for src, target in [(root/"config.yaml","config.yaml"), (root/"meta.json","meta.json"),
                            (root/"stdout/main.out","training.log"), (local/"console.log","console.log"),
                            (local/"verification.log","verification.log")]:
            clean_copy(src, dest/target)
        event, = (root/"tb").glob("events.out.tfevents.*")
        info.update(sequence_seed_range_inclusive=[i*100000, i*100000+999],
                    resolved_config_sha256=sha(root/"config.yaml"), event_sha256=sha(event),
                    event_bytes=event.stat().st_size, fallback=False, checkpoint_count=len(rows),
                    checkpoint_bytes=int(rows.bytes.sum()), checkpoint_paths=rows.path.tolist(),
                    console_warnings=read(local/"console.log").count("UserWarning:"),
                    kl_early_stops=read(root/"stdout/main.out").count("Early stopping due to reaching max kl"))
        runs.append(info)
        costs.append(dict(seed=i, **{k:info[k] for k in ("start","end","elapsed_s","cpu_s","peak_rss_mib",
                          "checkpoint_count","checkpoint_bytes","event_bytes","kl_early_stops")},
                          cpu_pct_of_12_logical=100*info["cpu_s"]/(12*info["elapsed_s"]),
                          min_ram_free_mib=samples.free_ram_mib.min(), min_disk_free_gib=samples.free_disk_gib.min()))
        paths = [root/"config.yaml",root/"meta.json",root/"stdout/main.out"]
        for row in rows.itertuples():
            p = Path(row.path)
            assert sha(p) == row.sha256 and sha(p.with_name("state.json")) == row.state_sha256
            paths.extend([p,p.with_name("state.json")])
        files.extend(dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in paths)
    full = pd.concat(inv,ignore_index=True)
    assert len(full)==100 and len(files)==218 and len(metrics)==2500
    assert full.sha256.nunique()==100 and full.finite_cpu_tensors.eq(42).all()
    for info in runs:
        event, = (Path(info["directory"])/"tb").glob("events.out.tfevents.*")
        assert sha(event)==info["event_sha256"]
    metrics.to_csv(OUT/"training_metrics.csv",index=False)
    full.to_csv(OUT/"checkpoint_inventory.csv",index=False)
    pd.DataFrame(files).to_csv(OUT/"transfer_inventory.csv",index=False)
    pd.DataFrame(costs).to_csv(OUT/"runtime_summary.csv",index=False)
    for name in ("run.py","verify.py","archive.py","curves.py","status.py","environment.txt","pip_freeze.txt"):
        shutil.copyfile(BASE/name,OUT/name)
    manifest = dict(repository=prior["repository"],branch=prior["branch"],runs=runs,
        original_manifest=(OLD/"experiment_manifest.json").as_posix(),
        extension_source=SHA, extension_launcher=load(BASE/"launch.json"),
        environment=read(BASE/"environment.txt").splitlines(),packages=prior["packages"],
        versions=prior["versions"],config_files=prior["config_files"],
        hash_algorithm=prior["hash_algorithm"],interruptions=prior["interruptions"],
        extension_start=runs[3]["start"],end=runs[-1]["end"],
        extension_seconds=round(sum(r["elapsed_s"] for r in runs[3:]),3),
        total_training_seconds=round(sum(r["elapsed_s"] for r in runs),3),status="verified")
    (OUT/"experiment_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    plots(metrics,OUT)


if __name__=="__main__":
    archive()
