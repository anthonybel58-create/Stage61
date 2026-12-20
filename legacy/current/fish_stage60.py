"""Stage60: equipment-agent MAPPO prototype, same synthetic stage59 fish parameters.
Independent vessel bids and receiver choice, shared vessel actor, separate receiver actor,
centralized critic, per-agent clipped PPO. No actual future closures exposed to policies.
"""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import math,time,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.distributions import Categorical
from fish_stage46_multitask import H
D=Path(__file__).parent; F=10; G=7; C=14; K=8; GAMMA=.995
P={'normal':(15,2),'pause':(15,2),'large':(60,4),'long':(15,2),'large_shift':(60,4),'repeat':(15,4),'scale240':(240,4)}
TRAIN=['normal','pause','large']; TEST=list(P)[:-1]; MODES=['base','reward','recovery','compress','all']
def generate(seed,p):
 n,k=P[p];r=np.random.default_rng(seed);a=[]
 for i in range(n):
  rel=int(r.integers(0,22));kg=int(r.integers(30,91));due=rel+int(r.integers(25,65));tr=int(r.integers(7,11));u,v=r.random(2);sup=8+6*v;c=6.6+.8*u;dec=max(0,(.3*kg-sup)*1000/(60*3000));a.append([rel,kg,due,math.ceil(kg/20),tr,math.ceil(kg/30),sup,c,dec,(c-5)/max(dec,1e-8)])
 r=np.random.default_rng(seed+81001);cl=np.zeros(H+1,bool);o=cl.copy();lag=0
 if p!='normal':
  t=int(r.integers(12,26));d=int(r.integers(12,25)) if p in TRAIN else int(r.integers(36,49));cl[t:t+d]=True
  if p=='repeat':t=int(r.integers(68,83));cl[t:t+int(r.integers(12,25))]=True
 if p in ('large_shift','repeat','scale240'):
  t=int(r.integers(8,20));o[t:t+35]=True;lag=5
 return np.array(a),cl,o,lag,k
class Env:
 # ph: 0 idle, 1 load, 2 travel, 3 queue, 4 unload, 5 return
 def __init__(self,seed,p,mode):
  self.seed=seed;self.p=p;self.mode=mode;self.a,self.cl,self.o,self.lag,self.k=generate(seed,p);self.n=len(self.a);self.total=self.a[:,1].sum();self.t=-1;self.ph=np.zeros(self.k,int);self.j=np.full(self.k,-1,int);self.end=np.zeros(self.k,int);self.start=np.full(self.n,-1,int);self.done=np.full(self.n,-1,int);self.bad=np.zeros(self.n,bool);self.hist=[];self.last=0;self.r=0.;self.deficit=0.;self.worst=0.;self.bad_minutes=0;self.work=np.zeros(self.n,int);self.count=np.zeros(4,int);self.oxygen=0.;self.waitoxygen=0.;self.conflicts=0;self.arbitrations=0;self.terminal=False;self.decision_count=0;self.advance()
 def avail(self):return np.flatnonzero((self.a[:,0]<=self.t)&(self.start<0))
 def advance(self):
  while self.t<H:
   # account elapsed interval using state after actions at previous time
   if self.t>=0:
    for k,ph in enumerate(self.ph):
     j=self.j[k]
     if ph==0:self.count[0]+=1
     elif ph==5:self.count[3]+=1
     else:
      g=self.a[j,6]/60;self.oxygen+=g
      if ph==3 or (ph==4 and self.cl[self.t+1]):self.count[2]+=1;self.waitoxygen+=g
      else:self.count[1]+=1;self.work[j]+=1
   self.t+=1;t=self.t
   for k,ph in enumerate(self.ph):
    j=self.j[k]
    if 1<=ph<=4:
     deficit=max(0.,5-(self.a[j,7]-self.a[j,8]*(t-self.start[j])))
     if deficit>1e-9:
      self.deficit+=deficit;self.worst=max(self.worst,deficit);self.bad_minutes+=1
      if not self.bad[j]:
       if not self.bad.any():self.r-=.35
       self.bad[j]=True;self.r-=.5*self.a[j,1]/self.total
    if ph==1 and self.end[k]<=t:self.ph[k]=2;self.end[k]=t+int(self.a[j,4])
    elif ph==2 and self.end[k]<=t:self.ph[k]=3;self.end[k]=t
    elif ph==5 and self.end[k]<=t:self.ph[k]=0;self.j[k]=-1
   for k in np.flatnonzero(self.ph==4):
    if not self.cl[t]:
     self.end[k]-=1;j=self.j[k]
     if self.end[k]==0:
      self.done[j]=t;self.ph[k]=5;self.end[k]=t+int(self.a[j,4]);self.r+=self.a[j,1]/self.total*(.05+int(t<=self.a[j,2] and not self.bad[j]))
   self.hist.append((self.ph.copy(),self.j.copy(),self.end.copy()))
   if not self.o[t]:self.last=max(0,t-self.lag)
   if t>=H:break
   q=self.avail();dock=np.any(self.ph==3) and not self.cl[t] and not np.any(self.ph==4);dispatch=len(q)>0 and np.any(self.ph==0) and not np.any(self.ph==1)
   if dock or dispatch:return
  self.terminal=True
 def est(self,q,actual=False):
  t=self.t;z,jj,ends=self.hist[self.last] if not actual else (self.ph,self.j,self.end);closed=self.cl[self.last] if not actual else self.cl[t];age=t-self.last if not actual else 0
  a=self.a[q];arr=t+a[:,3]+a[:,4];dock=np.full(len(q),float(t));active=[]
  for ph,j,end in zip(z,jj,ends):
   if 1<=ph<=4:
    at=t if ph>=3 else max(t,end)+(self.a[j,4] if ph==1 else 0);un=end if ph==4 else self.a[j,5];active.append((at,un))
  for at,un in sorted(active):dock=np.where(at<=arr,np.maximum(dock,at)+un,dock)
  eta=np.maximum(arr,dock)-t+a[:,5]+5*closed
  return eta,age,closed,z
 def features(self,q,eta):
  a=self.a[q];t=self.t;return np.column_stack([a[:,1]/90,a[:,3]/5,a[:,4]/10,a[:,5]/3,np.clip((a[:,2]-t)/65,-3,3),(t-a[:,0])/65,np.minimum(a[:,9]/30,3),np.clip((a[:,9]-eta)/30,-3,3),np.minimum(eta/30,5),np.clip((a[:,2]-t-eta)/30,-5,3)]).astype(np.float32)
 def observe(self):
  t=self.t;out=[];q=self.avail();mode=self.mode
  if len(q) and np.any(self.ph==0) and not np.any(self.ph==1):
   eta,age,closed,z=self.est(q);a=self.a[q];slack=a[:,2]-t-eta;margin=a[:,9]-eta
   valid=np.ones(len(q),bool)
   if mode in ('recovery','all','safe'):
    # recovery admission based on last received status, backlog and age, not true future.
    reserve=(48+age if mode=='safe' else (10+age+12*closed+2*np.sum((z>=1)&(z<=4))))
    valid=margin>=reserve
   q=q[valid];eta=eta[valid];slack=slack[valid];margin=margin[valid];a=self.a[q]
   if mode in ('compress','all') and len(q)>K:
    # Cheap vectorized preselection, no candidate neural embeddings computed yet.
    score=a[:,1]/np.maximum(eta,1)*(1+.4*np.clip(slack/20,-1,1)+.4*np.clip(margin/20,-1,1))
    picks=np.argpartition(-score,K-1)[:K];picks=picks[np.argsort(-score[picks],kind='stable')];q=q[picks];eta=eta[picks]
   f=self.features(q,eta)
   for k in np.flatnonzero(self.ph==0):
    g=np.array([t/H,age/40,float(closed),np.sum((z>=1)&(z<=4))/self.k,len(self.avail())/60,k/max(1,self.k-1),0],np.float32);out.append((int(k),0,f,g,q))
  if np.any(self.ph==3) and not self.cl[t] and not np.any(self.ph==4):
   ks=np.flatnonzero(self.ph==3);ids=self.j[ks];a=self.a[ids];elapsed=t-self.start[ids];eta=elapsed+a[:,5];margin=a[:,9]-eta
   if mode in ('recovery','all') and margin.min()<12:
    # mandatory priority to smallest remaining safe slack, still local only
    i=int(np.argmin(margin));ks=ks[i:i+1];ids=self.j[ks];eta=eta[i:i+1]
   f=self.features(ids,eta);f[:,8]=(t-self.end[ks])/30;g=np.array([t/H,0,0,len(ks)/self.k,0,0,1],np.float32);out.append((self.k,1,f,g,ks))
  return out
 def central(self):
  q=self.avail();t=self.t;active=(self.ph>=1)&(self.ph<=4);ids=self.j[active];slack=self.a[ids,9]-(t-self.start[ids]) if len(ids) else np.array([60.]);
  return np.array([t/H,len(q)/60,self.a[q,1].sum()/3600,float(self.cl[t]),float(self.o[t]),(t-self.last)/40,*[np.mean(self.ph==i) for i in range(6)],np.clip(slack.min()/30,-3,3),self.done.__ge__(0).mean()],np.float32)
 def potential(self):
  # Long-horizon, deterministic approximate rollout of already released work (training only).
  # Forecast ignores future closures and respects one loader / one receiver / vessel release.
  t=self.t;free=np.full(self.k,float(t));dock=t;pump=t;value=0.;active=[]
  for k,(ph,j,end) in enumerate(zip(self.ph,self.j,self.end)):
   if ph==5:free[k]=end
   elif 1<=ph<=4:
    arr=t if ph>=3 else max(t,end)+(self.a[j,4] if ph==1 else 0);u=end if ph==4 else self.a[j,5];active.append((arr,k,j,u));
    if ph==1:pump=max(pump,end)
  if self.cl[t]:dock+=12
  for arr,k,j,u in sorted(active):
   dock=max(arr,dock)+u;free[k]=dock+self.a[j,4];value+=self.a[j,1]*int(dock<=self.a[j,2] and dock-self.start[j]<=self.a[j,9] and not self.bad[j])
  q=self.avail();q=q[np.argsort(self.a[q,2],kind='stable')]
  for j in q[:20]:
   a=self.a[j];k=int(np.argmin(free));st=max(pump,free[k]);end=max(st+a[3]+a[4],dock)+a[5]
   if end<=a[2] and end-st<=a[9]:value+=a[1];pump=st+a[3];dock=end;free[k]=end+a[4]
  return .7*value/self.total
 def step(self,obs,actions):
  r=self.r;phi=self.potential() if self.mode in ('reward','all') else 0.;t=self.t;bids=[]
  for (agent,role,f,g,ids),a in zip(obs,actions):
   if a==0:continue
   if role==1:
    k=int(ids[a-1]);assert self.ph[k]==3;self.ph[k]=4;self.end[k]=int(self.a[self.j[k],5])
   else:bids.append((agent,int(ids[a-1])))
  if bids:
   self.arbitrations+=int(len(bids)>1);k,j=min(bids,key=lambda z:((z[0]-t)%self.k));assert self.ph[k]==0 and self.start[j]<0;self.ph[k]=1;self.j[k]=j;self.end[k]=t+int(self.a[j,3]);self.start[j]=t
  assert np.sum(self.ph==1)<=1 and np.sum(self.ph==4)<=1
  assert len(set(self.j[self.ph>0]))==np.sum(self.ph>0)
  self.decision_count+=1;self.advance();reward=self.r-r
  if self.mode in ('reward','all'):reward+=GAMMA*(0. if self.terminal else self.potential())-phi
  return reward
 def result(self):
  safe=(self.done>=0)&~self.bad;timely=safe&(self.done<=self.a[:,2]);kg=self.a[:,1];assert self.count.sum()==self.k*H;assert np.all(self.done[self.done>=0]>=self.start[self.done>=0]);assert kg[timely].sum()<=kg[safe].sum()<=kg[self.done>=0].sum()<=self.total
  return dict(seed=self.seed,profile=self.p,safe_pct=100*kg[timely].sum()/self.total,violation=int(self.bad.any()),unsafe_minutes=self.bad_minutes,deficit=self.deficit,max_deficit=self.worst,productive_pct=100*self.count[1]/(self.k*H),useful_pct=100*self.work[timely].sum()/(self.k*H),blocked_pct=100*self.count[2]/(self.k*H),idle_pct=100*self.count[0]/(self.k*H),return_pct=100*self.count[3]/(self.k*H),oxygen_g=self.oxygen,wait_oxygen_g=self.waitoxygen,safe_kg=kg[safe].sum(),timely_kg=kg[timely].sum(),total_kg=self.total,arbitrations=self.arbitrations,decisions=self.decision_count)
class Actor(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Sequential(nn.Linear(F,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh());self.job=nn.Sequential(nn.Linear(64+G,48),nn.Tanh(),nn.Linear(48,1));self.wait=nn.Sequential(nn.Linear(32+G,32),nn.Tanh(),nn.Linear(32,1))
 def forward(self,x,g,m):
  h=self.enc(x);p=(h*m[:,:,None]).sum(1)/m.sum(1,keepdim=True).clamp(min=1);v=torch.cat([p,g],1);l=self.job(torch.cat([h,v[:,None,:].expand(-1,h.shape[1],-1)],2)).squeeze(-1).masked_fill(~m,-1e9);return Categorical(logits=torch.cat([self.wait(v),l],1))
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.actors=nn.ModuleList([Actor(),Actor()]);self.critic=nn.Sequential(nn.Linear(C,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
def pack(obs):
 n=max(1,max(len(o[2]) for o in obs));x=np.zeros((len(obs),n,F),np.float32);m=np.zeros((len(obs),n),bool);g=np.stack([o[3] for o in obs]);
 for i,o in enumerate(obs):x[i,:len(o[2])]=o[2];m[i,:len(o[2])]=True
 return torch.from_numpy(x),torch.from_numpy(g),torch.from_numpy(m)
def act(net,obs,greedy=False):
 actions=np.zeros(len(obs),int);lp=np.zeros(len(obs),np.float32)
 with torch.no_grad():
  for role in (0,1):
   ix=[i for i,o in enumerate(obs) if o[1]==role]
   if not ix:continue
   d=net.actors[role](*pack([obs[i] for i in ix]));a=d.probs.argmax(1) if greedy else d.sample();actions[ix]=a.numpy();lp[ix]=d.log_prob(a).numpy()
 return actions,lp
def train(mode,seed,updates,episodes=12,warm=False):
 torch.manual_seed(seed);rng=np.random.default_rng(seed+60000);net=Model();
 if warm:net.load_state_dict(torch.load(D/f's60_base_{seed}.pt',weights_only=True))
 opt=torch.optim.Adam(net.parameters(),lr=3e-4 if warm else 5e-4);rows=[];events=0;acts=0;label=("continued" if mode=="base" else mode) if warm else mode
 if warm:rng=np.random.default_rng(seed+61000)
 for u in range(updates):
  # Deterministic same scenario schedule for all variants.
  es=[Env(int(rng.integers(100000,600000)),TRAIN[i%3],mode) for i in range(episodes)];tr=[[] for e in es]
  while True:
   ids=[i for i,e in enumerate(es) if not e.terminal]
   if not ids:break
   ob=[es[i].observe() for i in ids];cent=np.stack([es[i].central() for i in ids]);flat=[o for oo in ob for o in oo];ac,lp=act(net,flat)
   with torch.no_grad():vs=net.critic(torch.from_numpy(cent)).flatten().numpy()
   pos=0
   for h,i in enumerate(ids):
    n=len(ob[h]);aa=ac[pos:pos+n];ll=lp[pos:pos+n];r=es[i].step(ob[h],aa);tr[i].append((cent[h],vs[h],ob[h],aa,ll,r));pos+=n
  vv=[];ar=[[],[]]
  for traj in tr:
   nxt=adv=0.
   for c,v,ob,a,l,r in reversed(traj):
    adv=r+GAMMA*nxt-v+GAMMA*.95*adv;vv.append((c,v+adv));nxt=v
    for o,aa,ll in zip(ob,a,l):ar[o[1]].append((o,aa,ll,adv))
  events+=len(vv);acts+=sum(map(len,ar));cx=torch.tensor(np.stack([x[0] for x in vv]));cy=torch.tensor([x[1] for x in vv],dtype=torch.float32)
  for _ in range(3):
   for ix in np.array_split(rng.permutation(len(vv)),math.ceil(len(vv)/256)):
    loss=.5*(net.critic(cx[ix]).flatten()-cy[ix]).square().mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
   for role,data in enumerate(ar):
    if not data:continue
    for ix in np.array_split(rng.permutation(len(data)),math.ceil(len(data)/256)):
     ob,a,l,ad=zip(*(data[i] for i in ix));d=net.actors[role](*pack(ob));a=torch.tensor(a);l=torch.tensor(l);ad=torch.tensor(ad,dtype=torch.float32);ad=(ad-ad.mean())/(ad.std(unbiased=False)+1e-6);ratio=(d.log_prob(a)-l).exp();loss=-torch.minimum(ratio*ad,ratio.clamp(.8,1.2)*ad).mean()-.01*d.entropy().mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
  res=[e.result() for e in es];rows.append(dict(mode=mode,train_seed=seed,update=u+1,events=events,agent_actions=acts,episodes=(u+1)*episodes,safe_pct=np.mean([r['safe_pct'] for r in res]),violation_pct=100*np.mean([r['violation'] for r in res])))
  if (u+1)%4==0:print(mode,seed,rows[-1],flush=True)
  torch.save(net.state_dict(),D/f's60_{label}_{seed}.pt');pd.DataFrame(rows).assign(mode=label).to_csv(D/f's60_train_{label}_{seed}.csv',index=False)
 return net
def evaluate(mode,seed,net,n=12,profiles=TEST,greedy=False):
 rows=[];dr=[]
 for p in profiles:
  for i in range(n):
   e=Env(990100+i,p,mode);torch.manual_seed(990100+i+60000);times=[];counts=[]
   while not e.terminal:
    st=time.perf_counter_ns();ob=e.observe()
    if mode=='EDF':
     acts=[]
     for agent,role,f,g,ids in ob:acts.append(0 if not len(ids) else (1+int(np.argmin(e.a[ids,2])) if role==0 else 1+int(np.argmin(e.end[ids]))))
    else:acts,_=act(net,ob,greedy)
    ms=(time.perf_counter_ns()-st)/1e6;times.append(ms);counts.append(sum(len(o[2]) for o in ob));dr.append(dict(mode=mode,train_seed=seed,profile=p,seed=e.seed,t=e.t,ms=ms,candidates=counts[-1],actors=len(ob)));e.step(ob,acts)
   row=e.result();row.update(mode=mode,train_seed=seed,mean_ms=np.mean(times),p95_ms=np.quantile(times,.95),max_ms=max(times),over5_pct=100*np.mean(np.array(times)>5),mean_candidates=np.mean(counts));rows.append(row)
 pd.DataFrame(rows).to_csv(D/f's60_eval_{mode}_{seed}.csv',index=False);pd.DataFrame(dr).to_csv(D/f's60_dec_{mode}_{seed}.csv',index=False);print('eval',mode,seed,len(rows),flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);cmd,mode,seed=sys.argv[1:4];seed=int(seed)
 if cmd in ('train','warm'):train(mode,seed,int(sys.argv[4]),warm=cmd=='warm');
 else:
  net=None
  if mode!='EDF':net=Model();net.load_state_dict(torch.load(D/f's60_{"base" if mode=="safe" else mode}_{seed}.pt',weights_only=True));net.eval()
  evaluate(mode,seed,net,int(sys.argv[4]) if len(sys.argv)>4 else 12,TEST+(['scale240'] if len(sys.argv)>5 else []))
