import datetime, os, sys, time, subprocess, re
from pathlib import Path

def clean(s):
    for p, sub in [(Path.cwd(), "<repo>"),(Path.home(), "<home>")]:
        for path in [str(p), p.as_posix()]:
            s = re.sub(re.escape(path),sub,s,flags=re.I)
    return s

name, *args=sys.argv[1:]
dest=Path('artifacts/k5/evidence')
run = Path(args[args.index('--out')+1] if '--out' in args else 'results/train/decima_smoke/seed0') if args[0]=='scripts/04_train_decima.py' else None
if run:
    import psutil
    assert not run.exists(), 'Choose a fresh --out'
log=dest/(name+'.log')
tmp=Path('artifacts/k5')/(name+'.raw')
with log.open('x', encoding='utf8') as f, tmp.open('xb') as out:
    def record(s):
        print(clean(s),file=f,flush=True)
        print(clean(s),flush=True)
    record(datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
    record('.venv/Scripts/python.exe '+' '.join(args))
    start=time.perf_counter()
    proc=subprocess.Popen([sys.executable,*args], stdout=out,stderr=subprocess.STDOUT)
    if run:
        root=psutil.Process(proc.pid)
        main=run/'stdout/main.out'
        last=''
        seen=set()
        peak=0
        cpu={}
        while proc.poll() is None:
            try:
                tree=[root]+root.children(recursive=True)
                rss=0
                for p in tree:
                    try:
                        rss+=p.memory_info().rss
                        t=p.cpu_times()
                        cpu[p.pid]=t.user+t.system
                    except psutil.Error: pass
                peak=max(peak,rss)
                progress=main.read_text(encoding='utf8',errors='replace') if main.exists() else ''
                if progress!=last:
                    record(f'{time.perf_counter()-start:.2f}s main.out: '+progress[len(last):].strip())
                    last=progress
                for ck in run.glob('checkpoints/*/model.pt'):
                    if ck not in seen:
                        record(f'{time.perf_counter()-start:.2f}s observed {ck.as_posix()}')
                        seen.add(ck)
            except (psutil.Error,OSError): pass
            try: proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired: pass
    rc=proc.wait()
    elapsed=time.perf_counter()-start
    record('Process output:\n'+tmp.read_text(encoding='utf8',errors='replace').strip())
    if run:
        record(f'Process tree sampled every ~0.5 s. Peak summed working sets {peak/2**20:.1f} MiB. Sampled CPU time {sum(cpu.values()):.2f} CPU s.')
        if main.exists(): record('Final stdout/main.out:\n'+main.read_text(encoding='utf8'))
    record(f'Exit {rc} | elapsed {elapsed:.3f} s')
    sys.exit(rc)
