"""Keep the incomplete attempt separate from the three full training runs."""
from pathlib import Path
from verify import events,read,load,sha
from archive import copy,dump,text
src=Path("results/train/decima_small/seed0")
temp=Path("artifacts/k6/seed0")
d=Path("artifacts/k6_20261220/interrupted")
d.mkdir(exist_ok=True)
for name in ("meta.json","config.yaml","stdout/main.out"):
    copy(src/name,d/Path(name).name)
copy(temp/"console.log",d/"console.log")
data=events(src,False)
assert all(len(items)==51 for items in data.values())
last=__import__("json").loads(read(temp/"samples.jsonl").splitlines()[-1])
info=load(temp/"run.json")
info.update(status="interrupted",exit_code=None,last_observed=last,steps_by_tag={tag:len(vals) for tag,vals in data.items()},
    checkpoints=[dict(path=p.as_posix(),size=p.stat().st_size,sha256=sha(p),state=load(p.with_name("state.json"))) for p in sorted(src.glob("checkpoints/*/model.pt"))],
    diagnosis="No traceback or exit record. No active Python processes at the next host check. Cause unknown. Both models loaded and all 51 scalar steps were finite. The two model snapshots lack optimizer and RNG state.",
    recovery="Restarted seed 0 from its configured initialization with a new --out. Excluded this partial attempt from all curves and summaries.")
dump(d/"interruption.json",info)
print(last)
