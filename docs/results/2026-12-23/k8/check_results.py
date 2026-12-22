from pathlib import Path
import numpy as np, pandas as pd, sys, json, hashlib
from scipy.stats import wilcoxon
sys.path.insert(0,"src")
from rlsched.evaluation.stats import bootstrap_ci,holm
def load(p):return json.loads(p.read_text(encoding="utf8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
base=Path("results/final/tpch_small_test")
ana=base/"analysis"
manifest=load(Path("docs/results/2026-12-23/k8a/manifest.json"))
meta=load(base/"meta.json")
seeds=set(range(2000000,2000050))
assert meta["split"]=="test" and set(meta["seeds"])==seeds and meta["decima_runs"]==manifest["test_args"][-5:]
assert meta["methods"]==manifest["test_args"][6:12]
ep=pd.read_csv(base/"episodes.csv")
job=pd.read_csv(base/"jobs.csv")
methods=["Random","FIFO","Fair","SJF-CP","SRPT-CP","WeightedFair(a=-1.25)"]+[f"Decima/s{i}" for i in range(5)]
assert len(ep)==550 and len(job)==27500 and set(ep.method)==set(job.method)==set(methods)
assert not ep.duplicated(["method","seed"]).any() and not job.duplicated(["method","seed","job_id"]).any()
assert set(ep.seed)==seeds and set(job.seed)==seeds
assert (ep.num_jobs==50).all() and (ep.incomplete_jobs==0).all() and (ep.completed_jobs==50).all()
assert ep.terminated.all() and not ep.truncated.any()
fields=["avg_jct_s","p95_jct_s","makespan_s","executor_utilization","mean_decision_ms"]
assert np.isfinite(ep[fields]).all().all() and np.isfinite(job.jct_s).all() and job.jct_s.gt(0).all()
assert np.allclose(job.jct_s,job.t_completed_s-job.t_arrival_s)
keys=["method","seed"]
group=job.groupby(keys)
index=ep.set_index(keys).sort_index()
assert group.size().eq(50).all()
np.testing.assert_allclose(group.jct_s.mean(),index.avg_jct_s)
np.testing.assert_allclose(group.jct_s.quantile(.95),index.p95_jct_s)
identity=job.groupby(["seed","job_id"])[["query","size","num_stages","num_tasks","t_arrival_s"]].nunique(dropna=False)
assert len(identity)==2500 and (identity==1).all().all(),identity.max()
for i,rec in enumerate(manifest["validation_runs"]):
    sub=ep[ep.train_seed==i]
    assert len(sub)==50 and sub.method.eq(f"Decima/s{i}").all() and sub.checkpoint.eq(rec["best"]["path"]).all()
    assert sha(Path(rec["best"]["path"]))==rec["sha256"]
print("PASS | 550 complete episodes, 27500 job records, 2500 paired jobs across eleven policies, 5 frozen model hashes.")
agg=ep.groupby(["algo","seed"])[fields].mean()
for key in fields:
    stats=agg[key].unstack("algo")
    result=pd.read_csv(ana/f"summary_{key}.csv").set_index("method").sort_index()
    assert result.n_episodes.eq(50).all()
    np.testing.assert_allclose(result["mean"],stats.mean())
    np.testing.assert_allclose(result["std"],stats.std())
    np.testing.assert_allclose(result[["ci95_low","ci95_high"]],[bootstrap_ci(stats[name].values) for name in result.index])
paired=pd.read_csv(ana/"paired_Decima.csv")
assert len(paired)==6 and paired.n_pairs.eq(50).all()
wide=agg.avg_jct_s.unstack("algo")
records=[]
for r in paired.itertuples():
    b=wide[r.baseline]
    diff=b-wide.Decima
    rel=100*diff/b
    np.testing.assert_allclose([r.mean_diff,r.rel_improvement_pct,r.rel_ci95_low,r.rel_ci95_high,r.p_wilcoxon],[diff.mean(),rel.mean(),*bootstrap_ci(rel.values),wilcoxon(wide.Decima,b).pvalue],atol=1e-16)
    lo,hi=bootstrap_ci(diff.values)
    records.append(dict(baseline=r.baseline,mean_diff_s=diff.mean(),ci95_low_s=lo,ci95_high_s=hi,wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum())))
np.testing.assert_allclose(paired.p_wilcoxon_holm,holm(paired.p_wilcoxon.tolist()),atol=1e-16)
pd.DataFrame(records).to_csv(ana/"paired_effects_seconds.csv",index=False)
models=ep[ep.train_seed>=0].groupby("train_seed")[fields].mean()
models.to_csv(ana/"per_training_seed.csv")
np.testing.assert_allclose(models.avg_jct_s.std(),pd.read_csv(ana/"train_seed_spread.csv")["std"].iloc[0])
print("PASS | 50 workload units, 5 metrics, bootstrap intervals, 6 two-sided Wilcoxon comparisons, Holm adjustment, training seed variation.")
