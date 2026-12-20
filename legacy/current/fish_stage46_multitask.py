"""Synthetic multi-batch dispatch, minute-scale; no biological safety model."""
import numpy as np,pandas as pd,math
from collections import namedtuple
from pathlib import Path
OUT=Path(__file__).parent; H=150
P=['normal','contention','dock_closure','combined']
J=namedtuple('Job','i release kg due load travel unload')
def scenario(seed,p):
 r=np.random.default_rng(seed); n=8 if p=='normal' else 12; jobs=[]
 for i,a in enumerate(sorted(r.integers(0,36 if p=='normal' else 22,n))):
  kg=int(r.integers(30,91)); jobs.append(J(i,int(a),kg,int(a+r.integers(25,65)),math.ceil(kg/20),int(r.integers(7,11)),math.ceil(kg/30)))
 b=np.zeros(H+1,bool); o=b.copy()
 if p in P[2:]:
  a=int(r.integers(12,26)); b[a:a+int(r.integers(12,25))]=1
 if p=='combined':
  a=int(r.integers(8,28)); o[a:a+int(r.integers(15,31))]=1; o|=r.random(H+1)<.1
 return jobs,b,o

def slack(j,t,dock): return j.due-max(t+j.load+j.travel,dock)-j.unload

def feat(j,t,dock):
 s=slack(j,t,dock); return [s/30,j.load/5,j.kg/90,(t-j.release)/40,max(0,-s)/30,j.kg/90*max(0,min(1,(s+8)/20))]
def forecast(order,t,free,dock):
 free=list(free); pump=t; v=0
 for j in order:
  k=int(free[1]<free[0]); pump=max(pump,free[k])+j.load; done=max(pump+j.travel,dock)+j.unload; dock=done; free[k]=done+j.travel
  v+=j.kg*((done<=j.due)-.03*max(0,done-j.due)-.006*(done-j.release))
 return v

def choose(q,t,m,dock,free,w):
 if m=='fifo': return min(q,key=lambda j:(j.release,j.i))
 if m=='edf': return min(q,key=lambda j:(j.due,j.i))
 if m=='spt': return min(q,key=lambda j:(j.load+j.travel+j.unload,j.due,j.i))
 if m=='slack': return min(q,key=lambda j:(slack(j,t,dock),j.i))
 if m=='learned': return min(q,key=lambda j:(sum(a*b for a,b in zip(feat(j,t,dock),w)),j.i))
 if m=='rollout':
  return max(q,key=lambda j:max(forecast([j]+sorted([k for k in q if k!=j],key=key),t,free,dock) for key in [lambda k:k.due,lambda k:k.load+k.travel+k.unload,lambda k:k.due-k.load-k.travel-k.unload,lambda k:-k.kg]))
 raise ValueError(m)

def run(seed,p,m,w=None,fallback=True):
 jobs,b,o=scenario(seed,p); pending=jobs.copy(); q=[]; tanks=[None,None]; done={}; local=0; peak=0
 for t in range(H+1):
  while pending and pending[0].release<=t: q.append(pending.pop(0))
  for k,z in enumerate(tanks):
   if z is None: continue
   j,phase,end=z
   if phase=='load' and end<=t: tanks[k]=(j,'travel',t+j.travel)
   elif phase=='travel' and end<=t: tanks[k]=(j,'queue',t)
   elif phase=='return' and end<=t: tanks[k]=None
  active=[k for k,z in enumerate(tanks) if z and z[1]=='unload']; assert len(active)<=1
  if active and not b[t]:
   k=active[0]; j,_,left=tanks[k]; left-=1
   if left==0: done[j.i]=t; tanks[k]=(j,'return',t+j.travel)
   else: tanks[k]=(j,'unload',left)
  queued=[k for k,z in enumerate(tanks) if z and z[1]=='queue']; peak=max(peak,len(queued))
  if queued and not b[t] and not any(z and z[1]=='unload' for z in tanks):
   k=min(queued,key=lambda k:(tanks[k][2],k)); j=tanks[k][0]; tanks[k]=(j,'unload',j.unload)
  free=[k for k,z in enumerate(tanks) if z is None]
  if q and free and not any(z and z[1]=='load' for z in tanks) and (not o[t] or fallback):
   if o[t]: j=choose(q,t,'slack',t,[t,t],w); local+=1
   else:
    dock=t+sum(z[2] if z[1]=='unload' else z[0].unload for z in tanks if z and z[1] in ('unload','queue'))+(5 if b[t] else 0)
    tf=[]
    for z in tanks:
     if z is None: tf.append(t); continue
     j,phase,e=z
     if phase=='return': tf.append(e)
     elif phase in ('queue','unload'): tf.append(dock+j.travel)
     else: tf.append(max(dock,e+(j.travel if phase=='load' else 0))+j.unload+j.travel)
    j=choose(q,t,m,dock,tf,w)
   q.remove(j); tanks[free[0]]=(j,'load',t+j.load)
  assert sum(bool(z and z[1]=='load') for z in tanks)<=1
  assert sum(bool(z and z[1]=='unload') for z in tanks)<=1
  assert len({z[0].i for z in tanks if z})==sum(z is not None for z in tanks)
  if len(done)==len(jobs): break
 total=sum(j.kg for j in jobs); delivered=sum(j.kg for j in jobs if j.i in done); timely=sum(j.kg for j in jobs if j.i in done and done[j.i]<=j.due)
 late=sum(j.kg*max(0,done.get(j.i,H+1)-j.due) for j in jobs)/total
 return dict(seed=seed,profile=p,method=m,total_kg=total,delivered_kg=delivered,on_time_kg=timely,on_time_pct=100*timely/total,weighted_lateness_min=late,completed=len(done),jobs=len(jobs),disconnected_starts=local,peak_queue=peak,resource_conflicts=0)

def train(seed):
 r=np.random.default_rng(seed); mu=np.array([1.,0,0,0,0,0]); sd=np.ones(6); best=None; bestscore=-1e9; log=[]
 cases=[(s,p) for s in range(100,106) for p in P]
 for it in range(8):
  ws=np.vstack([mu,mu+r.normal(size=(9,6))*sd]); scores=[]
  for w in ws:
   rows=[run(s,p,'learned',w) for s,p in cases]; scores.append(np.mean([x['on_time_pct']-.3*x['weighted_lateness_min'] for x in rows]))
  idx=np.argsort(scores)[-3:]
  if scores[idx[-1]]>bestscore: bestscore=scores[idx[-1]]; best=ws[idx[-1]].copy()
  mu=.3*mu+.7*ws[idx].mean(0); sd=np.maximum(.12,.3*sd+.7*ws[idx].std(0)); log.append(dict(train_seed=seed,iteration=it+1,score=bestscore))
 return best,log

def main():
 rows=[]; logs=[]; weights=[]
 for s in [11,29,47]:
  w,l=train(s); weights.append(w); logs+=l; print('trained',s,l[-1],flush=True)
 for p in P:
  for s in range(1000,1100):
   for m in ['fifo','edf','spt','slack','rollout']: rows.append(run(s,p,m))
   for k,w in enumerate(weights):
    a=run(s,p,'learned',w); a['train_seed']=[11,29,47][k]; rows.append(a)
   if p=='combined':
    a=run(s,p,'slack',fallback=False); a['method']='slack_stop'; rows.append(a)
 df=pd.DataFrame(rows); df.to_csv(OUT/'fish_stage46_evaluation.csv',index=False); pd.DataFrame(logs).to_csv(OUT/'fish_stage46_training.csv',index=False); pd.DataFrame(weights,index=[11,29,47],columns=['slack','load','kg','age','negative_slack','timely_kg']).to_csv(OUT/'fish_stage46_weights.csv')
 sm=df.groupby(['profile','method']).agg(n=('seed','size'),on_time_pct=('on_time_pct','mean'),delivered_kg=('delivered_kg','mean'),total_kg=('total_kg','mean'),weighted_lateness_min=('weighted_lateness_min','mean'),resource_conflicts=('resource_conflicts','sum'),disconnected_starts=('disconnected_starts','mean')).reset_index(); sm.to_csv(OUT/'fish_stage46_summary.csv',index=False); print(sm.to_string(index=False))
if __name__=='__main__': main()
