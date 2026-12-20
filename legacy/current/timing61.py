import fish_stage61 as m
import numpy as np,pandas as pd,time
m.torch.set_num_threads(1)
rows=[]
for seed in [11,29]:
 net=m.load(seed,'base');net.eval()
 for n in [15,60,120,240]:
  p='micro';m.s.P[p]=(n,4);e=m.Env(992100,p,'base')
  while e.t<22 and not e.terminal:
   ob=e.observe();e.step(ob,np.zeros(len(ob),int))
  assert len(e.avail())==n
  for rep in range(45):
   for mode in (['base','compress'] if rep%2==0 else ['compress','base']):
    e.variant=mode;st=time.perf_counter_ns();ob=e.observe();m.act(net,ob,'grouped');ms=(time.perf_counter_ns()-st)/1e6
    if rep>=5:rows.append(dict(train_seed=seed,tasks=n,mode=mode,rep=rep,ms=ms,candidates=sum(len(o[2]) for o in ob)))
x=pd.DataFrame(rows);x.to_csv(m.D/'fish_stage61_timing.csv',index=False)
g=x.groupby(['tasks','mode']).agg(median_ms=('ms','median'),p95_ms=('ms',lambda v:v.quantile(.95)),candidates=('candidates','mean')).reset_index();g.to_csv(m.D/'fish_stage61_timing_summary.csv',index=False);print(g.to_string(index=False))
