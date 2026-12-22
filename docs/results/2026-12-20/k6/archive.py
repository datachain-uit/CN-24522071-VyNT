"""Archive text evidence after verification. Run at the repository root."""
import datetime, json, shutil, re, sys
from pathlib import Path
import pandas as pd
from verify import sha, load, read, SHA, CONFIG
from curves import extract, plots

base=Path("artifacts/k6_20261220")
runs=Path("results/train/decima_small_20261220")
dst=Path("docs/results/2026-12-20/k6")
dst.mkdir(exist_ok=True,parents=True)
def clean(s):
    for folder,mask in [(Path.cwd(),"<repo>"),(Path.home(),"<home>")]:
        for v in (str(folder),folder.as_posix()):
            s=re.sub(re.escape(v),mask,s,flags=re.I)
    return re.sub(r"\x1b\[[0-9;]*m","",s)
def text(path,value):
    path.write_text("\n".join(line.rstrip() for line in value.strip().splitlines())+"\n",encoding="utf8")
def copy(src,dest):
    text(dest,clean(read(src)))
def dump(path,value):
    text(path,json.dumps(value,indent=2))
def archive():
    info=[]
    costs=[]
    inventories=[]
    for i in range(3):
        name=f"seed{i}"
        d=base/name
        r=runs/name
        status=load(d/"run.json")
        assert status["status"]=="verified"
        out=dst/name
        out.mkdir(exist_ok=True)
        samples=pd.DataFrame(json.loads(x) for x in read(d/"samples.jsonl").splitlines())
        samples.to_csv(out/"resources.csv",index=False)
        inventory=pd.read_csv(d/"checkpoints.csv")
        assert len(inventory)==20
        inventories.append(inventory)
        copy(r/"stdout/main.out",out/"training.log")
        copy(r/"meta.json",out/"meta.json")
        copy(r/"config.yaml",out/"config.yaml")
        for f in ["verification.log","console.log"]:
            copy(d/f,out/f)
        event,=(r/"tb").glob("events.out.tfevents.*")
        status.update(sequence_seed_range_inclusive=[100000*i,100000*i+999],
                      resolved_config_sha256=sha(r/"config.yaml"),
                      event_sha256=sha(event),event_bytes=event.stat().st_size,
                      fallback=load(r/"meta.json")["pyg_fallback"],
                      checkpoint_count=len(inventory),checkpoint_bytes=int(inventory.bytes.sum()),
                      checkpoint_paths=inventory.path.tolist(),console_warnings=read(d/"console.log").count("UserWarning:"),
                      kl_early_stops=read(r/"stdout/main.out").count("Early stopping due to reaching max kl"))
        info.append(status)
        costs.append(dict(seed=i,**{k:status[k] for k in ["start","end","elapsed_s","cpu_s","peak_rss_mib","checkpoint_count","checkpoint_bytes","event_bytes","kl_early_stops"]},
                          cpu_pct_of_12_logical=100*status["cpu_s"]/(12*status["elapsed_s"]),
                          min_ram_free_mib=samples.free_ram_mib.min(),min_disk_free_gib=samples.free_disk_gib.min()))
    df=extract(runs)
    for i in range(3):
        original=pd.read_csv(base/f"seed{i}/metrics.csv",float_precision="round_trip")
        pd.testing.assert_frame_equal(original[df.columns],df[df.seed==i].reset_index(drop=True),check_exact=True)
    df.to_csv(dst/"training_metrics.csv",index=False)
    pd.concat(inventories).to_csv(dst/"checkpoint_inventory.csv",index=False)
    pd.DataFrame(costs).to_csv(dst/"runtime_summary.csv",index=False)
    for file in ["run.py","verify.py","curves.py","status.py","archive.py","pip_freeze.txt","environment.txt"]:
        shutil.copyfile(base/file,dst/file)
    manifest=dict(repository="https://github.com/datachain-uit/CN-24522071-VyNT",
        branch="k6/decima-training",commit=SHA,launcher=load(base/"launch.json"),
        environment=read(base/"environment.txt").splitlines(),versions=load(runs/"seed0/meta.json")["versions"],
        packages=read(base/"pip_freeze.txt").splitlines(),
        config_files={str(p):sha(p) for p in [Path(CONFIG),Path("configs/env/tpch_small.yaml"),Path("configs/splits.yaml")]},
        hash_algorithm="SHA-256 of on-disk bytes before path redaction",
        start=info[0]["start"],end=info[-1]["end"],runs=info,
        total_training_seconds=sum(r["elapsed_s"] for r in info),
        errors=[],interruptions=[dict(seed=0,date="2026-12-19",directory="results/train/decima_small/seed0",last_iteration=51,last_recorded_elapsed_s=510.094,exit_code=None,reason="Trainer and monitor disappeared without a traceback or an exit record. Cause unknown.",resolution="Restarted seed 0 independently in a new directory on December 20. No optimizer or RNG resume support.")],notes=["Gymnasium reported int32 observations during step. No checker settings changed.",
        "Training only. No checkpoint selection, validation or test episodes."],
        status="verified")
    dump(dst/"experiment_manifest.json",manifest)
    plots(df,dst)

if __name__=="__main__":
    archive()
