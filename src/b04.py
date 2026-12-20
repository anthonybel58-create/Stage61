"""Stage 61 adapter for fish_b_v04/adaptive.py and risk.py.

Use the existing snapshot and Stage 61 net DO slope. No access to a future
closure, profile label, hidden RNG or extra hardware. Estimates are conditional
on a finite scenario grid and assume work-conserving unloading.
"""
from functools import lru_cache
from itertools import permutations
import numpy as np
from configs.stage61 import H
from .environment import Env

RISK_LIMIT, TAIL_LIMIT, TEAM_LIMIT, CAP = .25, .0625, .32, 1.
PENALTIES = (44., 25., 30.)

@lru_cache(None)
def scenarios():
    # Four equal families: normal, short, long, repeated. Each has nine paths.
    calendar = np.arange(H+1)
    rows=[]
    for start in (12,19,25):
        for duration in (12,18,24):
            short=(calendar>=start)&(calendar<start+duration)
            long=(calendar>=start)&(calendar<start+duration+24)
            second=start+57
            rows.extend([np.zeros(H+1,bool),short,long,
                         long|((calendar>=second)&(calendar<second+duration))])
    paths=np.stack(rows)
    paths.flags.writeable=False
    return paths

@lru_cache(512)
def forecast(last,closed):
    paths=scenarios()
    match=paths[paths[:,last]==closed]
    if not len(match):
        raise ValueError('observation outside the Stage 61 calendar')
    # Index by time of arrival. Closed inlet blocks both start and service.
    grid=np.arange(H+1)
    opened=np.where(match,H,grid)
    nxt=np.minimum.accumulate(opened[:,::-1],axis=1)[:,::-1]
    nxt.flags.writeable=False
    return nxt

def finish(nxt,arrival,service,ongoing=False):
    rows=np.arange(len(nxt))[:,None]
    at=np.minimum(H,arrival).astype(int)
    if not ongoing:
        at=nxt[rows,at]
    for i in range(int(np.max(service))):
        at=np.where(i<service,nxt[rows,np.minimum(H,at+1)],at)
    return at

def deficit(job,elapsed):
    return np.maximum(0.,5.-job[...,7]+job[...,8]*elapsed)

def risks(d):
    return (np.mean(d>1e-9,axis=0),np.mean(d>CAP+1e-9,axis=0),
            np.mean(d*d,axis=0))

def penalty(p,severe,square):
    return PENALTIES[0]*p+PENALTIES[1]*square+PENALTIES[2]*severe

def admit(env,ids):
    t=env.t
    nxt=forecast(env.last,bool(env.cl[env.last]))
    phase,jobs,ends=env.hist[env.last]
    pending=[]
    for ph,j,end in zip(phase,jobs,ends):
        if 1<=ph<=4:
            a=env.a[j]
            arrival=t if ph>=3 else max(t,end)+(a[4] if ph==1 else 0)
            pending.append((ph!=4,arrival,int(j),int(end if ph==4 else a[5])))
    # Dispatch has its own loading timestamps. Never use actual remote phases.
    clock=np.full((len(nxt),1),t)
    team=0.
    for new,at,j,service in sorted(pending):
        clock=finish(nxt,np.maximum(clock,at),service,not new)
        team+=float(risks(deficit(env.a[j],clock-env.start[j]))[0][0])
    a=env.a[ids]
    arrival=t+a[:,3]+a[:,4]
    end=finish(nxt,np.maximum(clock,arrival),a[:,5])
    p,severe,square=risks(deficit(a,end-t))
    # Planning must not treat the simulation horizon as a successful unload.
    nominal=(arrival+a[:,5]<=H)&(a[:,9]>=arrival+a[:,5]-t)
    return nominal&(p<=RISK_LIMIT)&(severe<=TAIL_LIMIT)&(p+team<=TEAM_LIMIT)&(
        a[:,1]>penalty(p,severe,square))

def dock(env,ks):
    # The receiver sees its own queue and current opening, not the next outage.
    t=env.t
    nxt=forecast(t,False)
    def score(order):
        clock=np.full((len(nxt),1),t)
        worst=bad=area=value=0.
        margin=np.inf
        for k in order:
            j=env.j[k]
            a=env.a[j]
            clock=finish(nxt,clock,int(a[5]))
            dt=clock-env.start[j]
            d=deficit(a,dt)
            p,q,sq=risks(d)
            worst=max(worst,float(d.max()))
            bad+=float(p[0])
            # Sum of positive per-minute deficits (arithmetic progression).
            n=np.maximum(0,dt-np.floor(a[9]))
            area+=float(np.mean(n*d-a[8]*n*(n-1)/2))
            value+=float(a[1]*np.mean((clock<=a[2])&(d<=1e-9))-penalty(p,q,sq)[0])
            margin=min(margin,float(a[9]-dt.max()))
        return (-max(0,worst-CAP),-bad,-area,value,margin)
    return max(permutations(map(int,ks)),key=score)[0]

class BEnv(Env):
    """Replace Stage 61 replan admission; optionally replace dock priority."""
    def __init__(self,seed,profile,part='full'):
        if part not in ('gate','full'):
            raise ValueError(part)
        super().__init__(seed,profile,'base')
        self.part=part
        self.changed=0

    def observe(self):
        out=super().observe()
        ships=[o for o in out if not o[1]]
        if ships:
            ids=ships[0][4]
            keep=admit(self,ids)
            self.pruned+=int((~keep).sum())
            out=[(k,r,f[keep],g,q[keep]) if not r else (k,r,f,g,q)
                 for k,r,f,g,q in out]
        if out and out[-1][1]:
            k,r,f,g,ks=out[-1]
            ids=self.j[ks]
            margin=self.a[ids,9]-(self.t-self.start[ids]+self.a[ids,5])
            if len(ks)>1 or np.any((margin>=0)&(margin<4)):
                old=legacy_first(self,ks)
                chosen=dock(self,ks) if self.part=='full' and len(ks)>1 else old
                self.changed+=int(chosen!=old)
                mask=ks==chosen
                g=g.copy()
                g[3]=1/self.k
                g[6]=2
                out[-1]=(k,r,f[mask],g,ks[mask])
        return out

def legacy_first(env,ks):
    def score(order):
        t=env.t
        timely=safe=slack=0.
        for k in order:
            j=env.j[k]
            a=env.a[j]
            t+=a[5]
            m=a[9]-(t-env.start[j])
            if m>=0 and not env.bad[j]:
                timely+=a[1]*int(t<=a[2])
                safe+=a[1]
                slack+=a[1]*min(m,30)
        return timely,safe,slack
    return max(permutations(map(int,ks)),key=score)[0]
