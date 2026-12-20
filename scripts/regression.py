"""Replay historical samples. Compare every physical metric, excluding wall-clock fields."""
from scripts.simulate import directory,network,episode,torch,np,pd
from scripts.original import DATA,verify

def run():
    verify()
    torch.set_num_threads(1)
    out=directory()
    print(out,flush=True)
    archived=pd.read_csv(DATA/'fish_stage61_evaluation.csv')
    assert len(archived)==672 and not archived.duplicated(['mode','train_seed','seed','profile']).any()
    logs=[]
    for (mode,seed),group in archived.groupby(['mode','train_seed']):
        net=network(mode,int(seed))
        for old in group.itertuples():
            trace=[]
            r=episode(mode,old.profile,int(old.seed),net,old.policy,trace)
            r['mean_candidates']=np.mean([sum(map(len,t['choices'])) for t in trace])
            mismatch=[]
            for k,v in r.items():
                if k=='profile':
                    continue
                if not np.isclose(v,getattr(old,k),rtol=1e-10,atol=1e-10):
                    mismatch.append(k)
            logs.append(dict(r,mode=mode,train_seed=seed,policy=old.policy,mismatch=','.join(mismatch)))
        print(mode,seed,len(logs),sum(bool(r['mismatch']) for r in logs),flush=True)
    pd.DataFrame(logs).to_csv(out/'comparison.csv',index=False)
    verify()
    assert all(not r['mismatch'] for r in logs)
if __name__=='__main__':
    run()

