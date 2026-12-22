"""K6 verification and extraction. Run from repository root on trusted local files."""
import sys, hashlib, json, re, math, csv
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SHA="f41f50e1c993f351fc8e11ab70e5a738a40db803"
CONFIG="configs/train/decima_small.yaml"
TAGS={"avg num concurrent jobs","avg job duration","completed jobs count","job arrival count",
      "episode length","policy loss","entropy","approx kl div"}

def read(path):
    return path.read_text(encoding="utf8",errors="replace")
def load(path):
    return json.loads(read(path))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def csvsave(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def events(run,complete=True):
    files=list((run/"tb").glob("events.out.tfevents.*"))
    assert len(files)==1 and files[0].stat().st_size>0
    acc=EventAccumulator(str(files[0]),size_guidance={"scalars":0}).Reload()
    data={tag:acc.Scalars(tag) for tag in sorted(acc.Tags()["scalars"])}
    if complete:
        assert TAGS.issubset(data)
    for tag,items in data.items():
        assert [s.step for s in items]==list(range(500 if complete else len(items))),tag
        assert all(math.isfinite(s.value) for s in items),tag
    return data
def models(run,cfg,seed,intervals):
    import torch
    from rlsched.schedulers.decima import make_decima
    rows=[]
    for upper in intervals:
        folder=run/"checkpoints"/str(upper)
        pt=folder/"model.pt"
        state=load(folder/"state.json")
        idx=state["iteration"]
        assert upper-25<=idx<upper and math.isfinite(state["avg_num_jobs"])
        assert pt.stat().st_size>0
        model=make_decima(cfg["env"]["num_executors"],str(pt),cfg["agent"])
        tensors=model.state_dict()
        assert tensors and all(t.device.type=="cpu" and torch.isfinite(t).all() for t in tensors.values())
        rows.append(dict(seed=seed,interval_end=upper,saved_iteration_1based=idx+1,
                         state_iteration_0based=idx,avg_num_jobs=state["avg_num_jobs"],
                         completed_job_count=state["completed_job_count"],path=pt.as_posix(),
                         bytes=pt.stat().st_size,sha256=sha(pt),state_sha256=sha(folder/"state.json"),
                         finite_cpu_tensors=len(tensors)))
    return rows

def verify(seed,live=False):
    run=Path("results/train/decima_small_20261220")/f"seed{seed}"
    folder=Path("artifacts/k6_20261220")/run.name
    status=load(folder/"run.json")
    if not live:
        assert status["exit_code"]==0
    meta=load(run/"meta.json")
    assert meta["git_commit"]==SHA and meta["pyg_fallback"] is False
    assert meta["train_seed_index"]==seed and meta["trainer_seed"]==seed*100000
    assert meta["config_file"]==CONFIG
    sys.path.insert(0,"src")
    from rlsched.envs import normalize_env_cfg,load_yaml
    cfg=load_yaml(CONFIG)
    cfg["env"]=normalize_env_cfg(load_yaml(cfg.pop("env_config")) | cfg["env"])
    saved=load_yaml(run/"config.yaml")
    assert Path(saved["trainer"]["artifacts_dir"]).resolve()==run.resolve()
    cfg["trainer"].update(seed=seed*100000,artifacts_dir=saved["trainer"]["artifacts_dir"])
    assert cfg==saved
    log=read(run/"stdout/main.out")
    progress=re.findall(r"Iteration (\d+) complete\. Avg\. # jobs: (\S+)",log)
    assert [int(x) for x,y in progress]==list(range(1,len(progress)+1))
    pattern=r"\b(?:nan|inf|infinity|exception|traceback|aborting)\b"
    assert not re.search(pattern,log+read(folder/"console.log"),re.I)
    data=events(run,not live)
    print("Seed",seed,"iterations",len(progress),"TensorBoard:",{t:len(s) for t,s in data.items()})
    if not live:
        assert len(progress)==500 and "Training complete." in log
        for rank in range(8):
            worker=read(run/f"stdout/{rank}.out")
            assert not re.search(pattern,worker,re.I),rank
            assert [int(s) for s in re.findall(r"resetting\. seed=(\d+)",worker)]==[seed*100000+rank//4+2*j for j in range(500)],rank
    intervals=list(range(25,len(progress)+1,25))
    if not live:
        assert sorted(int(p.parent.name) for p in (run/"checkpoints").glob("*/model.pt"))==intervals
    rows=models(run,cfg,seed,intervals)
    print("Loaded",len(rows),"checkpoints. Total bytes",sum(r["bytes"] for r in rows))
    if live:
        print("Latest:",{t:s[-1].value for t,s in data.items() if s})
        return
    metrics=[]
    for j,(_,count) in enumerate(progress):
        raw={tag:points[j].value for tag,points in data.items()}
        assert abs(raw["avg num concurrent jobs"]-float(count))<0.00051
        metrics.append(dict(seed=seed,iteration=j+1,step=j,wall_time=data["entropy"][j].wall_time,
                            main_log_avg_jobs=float(count),**raw))
    csvsave(folder/"checkpoints.csv",rows)
    csvsave(folder/"metrics.csv",metrics)
    print("PASS: training source, configuration, workers, logs, steps, finite values and model loading.")

if __name__=="__main__":
    verify(int(sys.argv[1]),"--live" in sys.argv)
