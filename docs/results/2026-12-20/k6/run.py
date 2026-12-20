"""Run from repository root. Reserve fresh paths atomically and fail closed."""
import os, sys, subprocess, datetime, json, time, hashlib, re, shutil
from pathlib import Path
import psutil, yaml

ROOT = Path.cwd()
BASE = Path("artifacts/k6_20261220")
SHA = "f41f50e1c993f351fc8e11ab70e5a738a40db803"
CFG = "configs/train/decima_small.yaml"
ENV = "configs/env/tpch_small.yaml"
def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")
def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2),encoding="utf8")
    os.replace(tmp,path)

def train(i):
    assert git("rev-parse","HEAD")==SHA
    assert not git("status","--porcelain","--","configs","third_party","src","scripts","requirements*.txt")
    assert digest(CFG)=="f60194a2f3dbd78db9ca47a9a3114492aef7038a3e5cd9d05c6ce78b3b82cff3"
    assert digest(ENV)=="1170d7cda78cc398ef1db8678b63a1d530fad4718090ed7d56c546720e37d0fd"
    assert not os.getenv("RLSCHED_PYG_FALLBACK")
    run=Path("results/train/decima_small_20261220")/f"seed{i}"
    folder=BASE/f"seed{i}"
    folder.mkdir()
    run.mkdir(parents=True,exist_ok=False)
    args=["scripts/04_train_decima.py","--config",CFG,"--seed",str(i),"--out",run.as_posix()]
    info=dict(seed=i,trainer_seed=i*100000,command=".venv/Scripts/python.exe "+" ".join(args),
              directory=run.as_posix(),source=SHA,start=now(),manager_pid=os.getpid(),
              working_tree=git("status","--porcelain"),status="training")
    print(info,flush=True)
    main=run/"stdout/main.out"
    cp=run/"checkpoints"
    cpu={}
    peak=0
    last=-1
    lasttime=0
    with (folder/"console.log").open("xb") as out, (folder/"samples.jsonl").open("x") as hist:
        t=time.monotonic()
        proc=subprocess.Popen([sys.executable,*args],stdout=out,stderr=subprocess.STDOUT)
        info["pid"]=proc.pid
        write(folder/"run.json",info)
        root=psutil.Process(proc.pid)
        while True:
            elapsed=time.monotonic()-t
            rss=0
            try:
                tree=[root]+root.children(recursive=True)
                for child in tree:
                    try:
                        rss+=child.memory_info().rss
                        s=child.cpu_times()
                        cpu[child.pid]=s.user+s.system
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
            peak=max(peak,rss)
            try:
                text=main.read_text(encoding="utf8",errors="replace") if main.exists() else ""
                n=len(re.findall(r"Iteration \d+ complete\.",text))
                if n!=last or elapsed-lasttime>=30 or proc.poll() is not None:
                    item=dict(time=now(),elapsed_s=round(elapsed,3),iteration=n,checkpoints=len(list(cp.glob("*/model.pt"))),
                              cpu_s=round(sum(cpu.values()),3),rss_mib=round(rss/2**20,1),
                              system_cpu_pct=psutil.cpu_percent(),free_ram_mib=round(psutil.virtual_memory().available/2**20),
                              free_disk_gib=round(shutil.disk_usage(ROOT).free/2**30,2),
                              warning=bool(re.search(r"\b(?:nan|inf|infinity|exception|traceback)\b",text,re.I)))
                    print(json.dumps(item),file=hist,flush=True)
                    last=n
                    lasttime=elapsed
            except OSError as exc:
                print(now(),repr(exc),flush=True)
            if proc.poll() is not None:
                break
            try: proc.wait(timeout=2)
            except subprocess.TimeoutExpired: pass
        info.update(exit_code=proc.returncode,end=now(),elapsed_s=round(time.monotonic()-t,3),
                    peak_rss_mib=round(peak/2**20,1),cpu_s=round(sum(cpu.values()),3),pids=sorted(cpu),
                    status="verifying" if proc.returncode==0 else "failed")
        write(folder/"run.json",info)
    if proc.returncode:
        sys.exit(proc.returncode)
    with (folder/"verification.log").open("xb") as log:
        rc=subprocess.call([sys.executable,str(BASE/"verify.py"),str(i)],stdout=log,stderr=subprocess.STDOUT)
    info.update(status="verified" if rc==0 else "verification failed",verified_at=now())
    write(folder/"run.json",info)
    print(info,flush=True)
    if rc: sys.exit(rc)

if __name__=="__main__":
    assert Path(sys.prefix).resolve()==(ROOT/".venv").resolve()
    with (BASE/"launch.json").open("x") as f:
        json.dump(dict(pid=os.getpid(),time=now(),command=".venv/Scripts/python.exe -u artifacts/k6_20261220/run.py"),f)
    for idx in range(3):
        train(idx)
    print("All seeds verified.",flush=True)

    subprocess.run([sys.executable,str(BASE/"archive.py")],check=True)
