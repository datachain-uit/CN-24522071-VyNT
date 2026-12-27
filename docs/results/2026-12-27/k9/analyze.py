"""Exploratory K9 analysis. Reads K8 records and K2 templates only. No simulator."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

out = Path(__file__).resolve().parent
root = out.parents[3]
file = root / 'results/final/tpch_small_test/jobs.csv'
archive = root / 'docs/results/2026-12-23/k8'
manifest = json.loads((archive/'manifest.json').read_text(encoding='utf-8-sig'))
digest = hashlib.sha256(file.read_bytes()).hexdigest()
assert manifest['run_id']=='K8-20261223-01' and digest == manifest['hashes']['jobs.csv']
profiles = pd.read_csv(root / 'docs/results/2026-12-01/k2/tpch_templates.csv')
raw = pd.read_csv(file)
assert len(raw) == 27500 and len(profiles) == 154
key = ['seed','job_id']
attrs = ['query','size','t_arrival_s']
jobs = raw[key+attrs].drop_duplicates()
assert len(jobs)==2500 and jobs.groupby('seed').size().eq(50).all()
values = raw.pivot(index=key,columns='method',values='jct_s')
assert values.shape==(2500,11) and values.notna().all().all()
learned = [f'Decima/s{i}' for i in range(5)]
refs = ['SRPT-CP','SJF-CP']
values['Decima'] = values[learned].mean(axis=1)
df = jobs.merge(values.reset_index(),on=key,validate='1:1').merge(
    profiles[['query','size','cp_time_s']],on=['query','size'],validate='m:1')
assert len(df)==2500 and set(df.seed)==set(range(2000000,2000050))
# Cut on the catalogue, not the test outcomes. cp_time_s is the ideal path duration.
q = profiles.cp_time_s.quantile([1/3,2/3]).values
df['path'] = pd.cut(df.cp_time_s,[-np.inf,*q,np.inf],labels=['short','middle','long'])
rank = df.sort_values(key).groupby('seed').t_arrival_s.rank(method='first')
df['arrival'] = pd.cut(rank,[0,25,50],labels=['first25','last25'])
rows, pairs = [], []
for axis in ['size','path','arrival']:
    for group,d in df.groupby(axis,observed=True):
        m = d.groupby('seed')[refs+learned+['Decima']].mean()
        for ref in refs:
            delta = m[ref]-m.Decima
            diff = delta.round(9)
            p = wilcoxon(diff,alternative='two-sided',zero_method='wilcox').pvalue if diff.ne(0).any() else 1.
            ci = np.percentile(np.random.default_rng(0).choice(delta.values,(10000,len(m))).mean(1),[2.5,97.5])
            by_model = m[ref].mean()-m[learned].mean()
            rows.append([axis,group,ref,len(d),len(m),m.Decima.mean(),m[ref].mean(),
                         delta.mean(),*ci,(diff>0).sum(),(diff<0).sum(),p,by_model.min(),by_model.max(),
                         (d[ref]-d.Decima).sum()/2500])
            for seed,v in delta.items():
                pairs.append([axis,group,ref,seed,v])
res = pd.DataFrame(rows,columns='axis group baseline jobs workloads decima_s baseline_s delta_s low_s high_s wins losses p model_min_s model_max_s contribution_s'.split())
assert len(res)==24
assert res.workloads.eq(50).all() and res.p.between(0,1).all()
order = res.p.sort_values().index
res.loc[order,'holm'] = (res.p[order]*np.arange(len(order),0,-1)).cummax().clip(upper=1)
reported = pd.read_csv(archive/'paired_effects_seconds.csv').set_index('baseline')
for ref in refs:
    totals = res[res.baseline==ref].groupby('axis').contribution_s.sum()
    assert np.allclose(totals,(df[ref]-df.Decima).mean())
    assert np.allclose(totals, reported.loc[ref,'mean_diff_s'])
res.to_csv(out/'groups.csv',index=False)
pd.DataFrame(pairs,columns=['axis','group','baseline','seed','delta_s']).to_csv(out/'pairs.csv',index=False)
print('jobs SHA256',digest,'CP cuts (s)',q)
print(res.drop(columns='p').round(4).to_string(index=False))
