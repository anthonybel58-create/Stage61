"""Read-only checkpoints, unique run directory, original one-based action indices."""
from src.environment import Env
from src.algorithms import act,load,torch
from configs.stage61 import ROOT,MODES,P
import argparse,json,subprocess,sys
from datetime import datetime
import numpy as np
import pandas as pd

def directory():
    folder=ROOT/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    try:
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        commit=None
    (folder/'run.json').write_text(json.dumps(dict(command=sys.argv,git=commit,python=sys.version,
        torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__),indent=2),encoding='utf8')
    return folder

def network(mode,seed):
    return load(seed,None if mode=='frozen' else 'base' if mode in ('safe','old_recovery') else mode).eval()

def episode(mode,profile,seed,net,policy='sampled',trace=None):
    env=Env(seed,profile,'base' if mode=='frozen' else mode)
    torch.manual_seed(1000000+seed)
    while not env.terminal:
        obs=env.observe()
        actions,_=act(net,obs,policy)
        if trace is not None:
            row=dict(t=env.t,phase=env.ph.tolist(),job=env.j.tolist(),last=env.last,
                     actors=[int(o[0]) for o in obs],choices=[o[4].tolist() for o in obs],
                     actions=actions.tolist())
        reward=env.step(obs,actions)
        if trace is not None:
            trace.append(dict(row,reward=reward,next_t=env.t))
    return env.result()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=MODES,default='base')
    parser.add_argument('--profile',choices=P,default='normal')
    parser.add_argument('--seed',type=int,default=992100)
    parser.add_argument('--weight',type=int,choices=[11,29],default=11)
    parser.add_argument('--policy',choices=['sampled','greedy','grouped'],default='sampled')
    a=parser.parse_args()
    torch.set_num_threads(1)
    out=directory()
    trace=[]
    result=episode(a.mode,a.profile,a.seed,network(a.mode,a.weight),a.policy,trace)
    pd.DataFrame(trace).to_csv(out/'trace.csv',index=False)
    pd.DataFrame([dict(result,mode=a.mode,weight=a.weight,policy=a.policy)]).to_csv(out/'result.csv',index=False)
    print(out)
    print(json.dumps(result,default=lambda x:x.item(),indent=2))
if __name__=='__main__':
    main()

