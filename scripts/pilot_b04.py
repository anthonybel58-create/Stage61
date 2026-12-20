"""Small paired replay; no retraining or edits to stage61-rebuild-v1.0."""
from time import perf_counter_ns
from scripts.simulate import directory,network,Env,torch,act,np,pd
from scripts.original import DATA,verify
from configs.stage61 import TEST
from src.b04 import BEnv

ARMS={'base':('base',None),'base_B':('base','full'),'replan':('replan',None),
      'gate':('replan','gate'),'full':('replan','full')}

def play(p,seed,weight,arm,net,log):
    mode,part=ARMS[arm]
    e=BEnv(seed,p,part) if part else Env(seed,p,mode)
    torch.manual_seed(1000000+seed)
    while not e.terminal:
        t=e.t
        start=perf_counter_ns()
        obs=e.observe()
        actions,_=act(net,obs,'sampled')
        ms=(perf_counter_ns()-start)/1e6
        n=sum(len(o[4]) for o in obs)
        reward=e.step(obs,actions)
        log.append((arm,p,seed,weight,t,ms,n,reward,' '.join(map(str,actions))))
    return dict(e.result(),arm=arm,weight=weight,batches=int(e.bad.sum()),
                changed=getattr(e,'changed',0),started=int(sum(e.start>=0)),
                completed=int(sum(e.done>=0)),severe=int(e.worst>1+1e-9))

def summarize(x,d,out):
    rows=[]
    for profile in ['all']+TEST:
        for arm in ARMS:
            g=x[x.arm==arm]
            h=d[d.arm==arm]
            if profile!='all':
                g=g[g.profile==profile]
                h=h[h.profile==profile]
            rows.append(dict(profile=profile,arm=arm,n=len(g),total=g.total_kg.sum(),
                     kg=g.timely_kg.sum(),pct=100*g.timely_kg.sum()/g.total_kg.sum(),
                     mean_pct=g.safe_pct.mean(),violations=g.violation.sum(),
                     violation_pct=100*g.violation.mean(),batches=g.batches.sum(),
                     severe=g.severe.sum(),mean_area=g.deficit.mean(),peak=g.max_deficit.max(),
                     loaded=g.started.sum(),completed=g.completed.sum(),forced=g.mandatory.sum(),
                     changed=g.changed.sum(),decisions=len(h),p50=h.ms.median(),p95=h.ms.quantile(.95)))
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    changes=[]
    for arm,control in [('base_B','base'),('gate','replan'),('full','replan'),('full','gate')]:
        keys=['profile','seed','weight']
        a,b=[x[x.arm==m].set_index(keys).sort_index() for m in (arm,control)]
        assert a.index.equals(b.index) and (a.total_kg==b.total_kg).all()
        for k in ('timely_kg','violation','batches','deficit','max_deficit'):
            z=a[k]-b[k]
            changes.append(dict(arm=arm,control=control,metric=k,delta=z.sum(),
                            lower=(z< -1e-9).sum(),same=(z.abs()<=1e-9).sum(),higher=(z>1e-9).sum()))
    pd.DataFrame(changes).to_csv(out/'paired.csv',index=False)

def main():
    verify()
    torch.set_num_threads(1)
    out=directory()
    print(out,flush=True)
    old=pd.read_csv(DATA/'fish_stage61_evaluation.csv').set_index(['mode','profile','seed','train_seed'])
    rows,log=[],[]
    for w in (11,29):
        models={m:network(m,w) for m in ('base','replan')}
        for p in TEST:
            for seed in range(992100,992103):
                order=list(ARMS)
                i=(seed+w+TEST.index(p))%len(order)
                for arm in order[i:]+order[:i]:
                    r=play(p,seed,w,arm,models[ARMS[arm][0]],log)
                    if arm in ('base','replan'):
                        ref=old.loc[(arm,p,seed,w)]
                        for k in ref.index.intersection(r.keys()):
                            np.testing.assert_allclose(r[k],ref[k],atol=1e-10,rtol=1e-10)
                    rows.append(r)
    x=pd.DataFrame(rows)
    d=pd.DataFrame(log,columns=['arm','profile','seed','weight','t','ms','candidates','reward','actions'])
    assert len(x)==210 and x.decisions.sum()==len(d)
    x.to_csv(out/'episodes.csv',index=False)
    d.to_csv(out/'decisions.csv',index=False)
    summarize(x,d,out)
    verify()
    print(len(x),len(d))
if __name__=='__main__':
    main()
