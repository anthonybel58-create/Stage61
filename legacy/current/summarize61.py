from pathlib import Path
import pandas as pd,numpy as np
D=Path(__file__).parent
x=pd.concat([pd.read_csv(f) for f in sorted(D.glob('s61_eval_*_sampled.csv'))],ignore_index=True)
d=pd.concat([pd.read_csv(f) for f in sorted(D.glob('s61_dec_*_sampled.csv'))],ignore_index=True)
tr=pd.concat([pd.read_csv(f) for f in sorted(D.glob('s61_train_*.csv'))],ignore_index=True)
assert len(x)==672 and x.groupby(['mode','train_seed','profile']).size().eq(6).all()
assert len(d)==x.decisions.sum()
assert (x[['productive_pct','blocked_pct','idle_pct','return_pct']].sum(axis=1)-100).abs().max()<1e-8
assert (x.timely_kg<=x.safe_kg).all() and (x.safe_kg<=x.total_kg).all()
assert tr.groupby(['mode','train_seed']).size().unstack().eq(pd.Series({11:8,29:4}),axis=1).all().all()
cols=['safe_pct','violation','productive_pct','useful_pct','blocked_pct','idle_pct','unsafe_minutes','oxygen_g','safe_kg','mean_ms','p95_ms','over5_pct','mean_candidates','mandatory']
def agg(z):
 y=z[cols].mean();y['violation_pct']=100*y.pop('violation');y['oxygen_per_safe_kg']=z.oxygen_g.sum()/z.safe_kg.sum() if z.safe_kg.sum() else np.nan;y['wait_oxygen_pct']=100*z.wait_oxygen_g.sum()/z.oxygen_g.sum() if z.oxygen_g.sum() else np.nan;y['n']=len(z);return y
summary=x.groupby(['mode','profile']).apply(agg,include_groups=False).reset_index()
overall=x.groupby('mode').apply(agg,include_groups=False).reset_index()
# Only matched physical profiles, equal equipment and identical jobs, comparing longer and changed closures/telemetry.
key=['mode','train_seed','seed'];pairs=[]
for known,unknown in [('pause','long'),('large','large_shift')]:
 a=x[x.profile==known].set_index(key);b=x[x.profile==unknown].set_index(key);assert a.total_kg.equals(b.total_kg)
 y=(a.safe_pct-b.safe_pct).rename('loss_pp').reset_index();y['pair']=known+'->'+unknown;pairs.append(y)
pa=pd.concat(pairs);overall=overall.merge(pa.groupby('mode').loss_pp.mean().rename('shift_loss_pp'),on='mode')
seed=x.groupby(['mode','train_seed']).apply(agg,include_groups=False).reset_index()
q=pd.concat([pd.read_csv(f) for f in sorted(D.glob('s61_eval_base_*_greedy.csv'))+sorted(D.glob('s61_eval_base_*_grouped.csv'))],ignore_index=True)
r=x[(x['mode']=='base')&(x['seed']==992100)&x.profile.isin(['normal','long','scale240'])];dep=pd.concat([q,r]);deps=dep.groupby('policy').apply(agg,include_groups=False).reset_index()
for name,z in [('evaluation',x),('decisions',d),('training',tr),('summary',summary),('overall',overall),('by_seed',seed),('adaptability',pa),('deployment',dep),('deployment_summary',deps)]:z.to_csv(D/f'fish_stage61_{name}.csv',index=False)
print('tests',len(x),'decisions',len(d),'deployment',len(dep),'training episodes',tr.groupby(['mode','train_seed']).episodes.max().sum())
print(overall[['mode','safe_pct','violation_pct','productive_pct','mean_ms','oxygen_per_safe_kg','shift_loss_pp','idle_pct','unsafe_minutes','blocked_pct','mandatory']].round(4).to_string(index=False))
print('\n240 task profile');print(summary[summary.profile=='scale240'][['mode','safe_pct','violation_pct','mean_ms','mean_candidates','oxygen_per_safe_kg','productive_pct']].round(4).to_string(index=False))
print('\nseed');print(seed[['mode','train_seed','safe_pct','violation_pct']].round(3).to_string(index=False))
print('\ndeployment');print(deps[['policy','safe_pct','violation_pct','idle_pct']].round(3).to_string(index=False))
