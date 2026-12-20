"""Report the next milestone from the external run log, without starting a trainer."""
import json, time, sys
from pathlib import Path
from datetime import datetime
root=Path("artifacts/k6_20261220")
def read(p):
    return p.read_text(encoding="utf8",errors="replace")
def check(i,n):
    d=root/f"seed{i}"
    run=Path("results/train/decima_small_20261220")/d.name
    if not (d/"run.json").exists():
        print("No run record",i)
        return True
    r=json.loads(read(d/"run.json"))
    status=r["status"]
    lines=[json.loads(s) for s in read(d/"samples.jsonl").splitlines() if s.endswith("}")]
    if not lines:
        return False
    x=lines[-1]
    count=x["iteration"]
    age=time.time()-datetime.fromisoformat(x["time"]).timestamp()
    if (count<n or n==500 and status in ["training","verifying"]) and age<120 and not x["warning"] and status in ["training","verifying"]:
        return False
    print(d.name,status,"sample age",round(age),x)
    timestamps={}
    for item in lines:
        timestamps.setdefault(item["iteration"],item["elapsed_s"])
    start=max(1,count-25)
    if count>start:
        pace=(timestamps[count]-timestamps[start])/(count-start)
        print("recent s/it",round(pace,2),"ETA min (this seed, all)",round(pace*(500-count)/60,1),round(pace*(1500-i*500-count)/60,1))
    print("Peak sum MiB",max(item["rss_mib"] for item in lines))
    print("main.out",read(run/"stdout/main.out").strip().splitlines()[-2:])
    if status!="training":
        print(r)
        if (d/"verification.log").exists():print(read(d/"verification.log")[-650:])
    return True
if __name__=="__main__":
    i,n=map(int,sys.argv[1:3])
    while not check(i,n):
        time.sleep(5)
