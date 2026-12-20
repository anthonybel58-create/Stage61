"""Stage 61: controlled prototype comparison, simulation only. No external data.
Same stage60 physical model, per-agent counterfactual training credit, local dock
replanning, adaptive vectorized candidate compression. See README for limits.
"""
import fish_stage60 as s
from fish_stage60 import np,pd,torch,nn,Categorical,math,time
from itertools import permutations
from pathlib import Path
import sys
D=Path(__file__).parent
s.P['scale120']=(120,4)
TRAIN=['normal','pause','large','scale120']
# generate treats new profile as shifted; explicitly define training closure range.
if 'scale120' not in s.TRAIN:s.TRAIN.append('scale120')
TEST=['normal','pause','large','long','large_shift','repeat','scale240']
MODES=['base','credit','replan','compress','all','old_recovery','safe']
class Env(s.Env):
 def __init__(self,seed,p,mode):
  super().__init__(seed,p,'base');self.variant=mode;self.last_credit=np.array([]);self.forced=0;self.pruned=0;self.raw=0
 def observe(self):
  if self.variant in ('old_recovery','safe'):
   self.mode='recovery' if self.variant=='old_recovery' else 'safe';out=super().observe();self.mode='base';return out
  t=self.t;out=[];q=self.avail();replan=self.variant in ('replan','all');compress=self.variant in ('compress','all')
  if len(q) and np.any(self.ph==0) and not np.any(self.ph==1):
   eta,age,closed,z=self.est(q);a=self.a[q];slack=a[:,2]-t-eta;margin=a[:,9]-eta;raw=len(q)
   if replan:
    # Stale snapshot only. No future outage timing. Defer unstarted jobs when
    # receiving capacity is occupied; avoid adding jobs whose safety margin is small.
    nactive=int(np.sum((z>=1)&(z<=4)));reserve=8+age+16*closed+2*nactive
    valid=(margin>=reserve)
    q=q[valid];eta=eta[valid];slack=slack[valid];margin=margin[valid];a=self.a[q]
   if compress and len(q)>32:
    # Keep max 12, including two distinct urgency anchors. One shared selection.
    score=a[:,1]/np.maximum(eta,1)*(1+.4*np.clip(slack/20,-1,1)+.4*np.clip(margin/20,-1,1))
    feasible=(slack>=0)&(margin>=0);bonus=np.where(feasible,2.,0.)
    order=np.argpartition(-(score+bonus),11)[:12]
    if feasible.any():
     ix=np.flatnonzero(feasible);anchors=[ix[np.argmin(slack[ix])],ix[np.argmin(margin[ix])]]
     ids=list(dict.fromkeys([*map(int,anchors),*map(int,order)]))[:12];order=np.array(ids)
    q=q[order];eta=eta[order]
   self.raw+=raw;self.pruned+=raw-len(q)
   f=self.features(q,eta);nq=raw
   for k in np.flatnonzero(self.ph==0):
    g=np.array([t/s.H,age/40,float(closed),np.sum((z>=1)&(z<=4))/self.k,nq/60,k/max(1,self.k-1),0],np.float32);out.append((int(k),0,f,g,q))
  if np.any(self.ph==3) and not self.cl[t] and not np.any(self.ph==4):
   ks=np.flatnonzero(self.ph==3);ids=self.j[ks];a=self.a[ids];elapsed=t-self.start[ids];eta=elapsed+a[:,5];margin=a[:,9]-eta;mandatory=False
   if replan:
    # Local receiver replans current queued jobs. Enumerate <=4! orders, score
    # safe timely mass first, safe mass second, weighted safe margin third.
    # If a one-minute delay can lose an otherwise safe job, prohibit waiting.
    def key(order):
     clock=t;timely=safe=0.;m=0.
     for i in order:
      clock+=a[i,5];sm=a[i,9]-(clock-self.start[ids[i]])
      if sm>=0 and not self.bad[ids[i]]:
       safe+=a[i,1];timely+=a[i,1]*int(clock<=a[i,2]);m+=a[i,1]*min(sm,30)
     return timely,safe,m
    if len(ks)>1 or np.any((margin>=0)&(margin<4)):
     best=max(permutations(range(len(ks))),key=key);i=best[0];ks=ks[i:i+1];ids=ids[i:i+1];eta=eta[i:i+1];mandatory=True
   f=self.features(ids,eta);f[:,8]=(t-self.end[ks])/30;g=np.array([t/s.H,0,0,len(ks)/self.k,0,0,2 if mandatory else 1],np.float32);out.append((self.k,1,f,g,ks))
  return out
 def projected_value(self,obs,actions):
  # Central training only. Counterfactual deterministic rollout at current time,
  # on released tasks; no actual future closures/releases. Estimate safe timely mass.
  t=self.t;ph=self.ph.copy();js=self.j.copy();end=self.end.copy();start=self.start.copy();bids=[]
  for (agent,role,f,g,ids),a in zip(obs,actions):
   if not a:continue
   if role==1:k=int(ids[a-1]);ph[k]=4;end[k]=int(self.a[js[k],5])
   else:bids.append((agent,int(ids[a-1])))
  if bids:
   k,j=min(bids,key=lambda z:((z[0]-t)%self.k));ph[k]=1;js[k]=j;end[k]=t+int(self.a[j,3]);start[j]=t
  free=np.full(self.k,float(t));dock=t+12*int(self.cl[t]);pump=t;value=0.;active=[]
  for k,(p,j,e) in enumerate(zip(ph,js,end)):
   if p==5:free[k]=e
   elif 1<=p<=4:
    arr=t if p>=3 else max(t,e)+(self.a[j,4] if p==1 else 0);un=e if p==4 else self.a[j,5];active.append((0 if p==4 else 1,arr,self.a[j,9]+start[j],k,j,un))
    if p==1:pump=max(pump,e)
  for _,arr,_,k,j,u in sorted(active):
   dock=max(arr,dock)+u;free[k]=dock+self.a[j,4];safe=dock-start[j]<=self.a[j,9] and not self.bad[j];value+=self.a[j,1]*(int(safe and dock<=self.a[j,2])-.5*int(not safe))
  q=np.flatnonzero((self.a[:,0]<=t)&(start<0));q=q[np.argsort(self.a[q,2],kind='stable')]
  for j in q[:24]:
   a=self.a[j];k=int(np.argmin(free));st=max(pump,free[k]);ed=max(st+a[3]+a[4],dock)+a[5]
   if ed<=a[2] and ed-st<=a[9]:value+=a[1];pump=st+a[3];dock=ed;free[k]=ed+a[4]
  return value/self.total
 def step(self,obs,actions,training=False):
  self.last_credit=np.zeros(len(obs),np.float32)
  if training and self.variant in ('credit','all') and np.any(actions):
   v=self.projected_value(obs,actions)
   for i,a in enumerate(actions):
    if a:
     cf=actions.copy();cf[i]=0;self.last_credit[i]=v-self.projected_value(obs,cf)
  self.forced+=sum(int(o[3][6]==2) for o in obs)
  return super().step(obs,actions)
 def result(self):
  return dict(super().result(),mandatory=self.forced,pruned=self.pruned,raw_candidates=self.raw)
def dist(net,role,obs):
 d=net.actors[role](*s.pack(obs));forced=torch.tensor([o[3][6]==2 for o in obs]);logits=d.logits.clone();logits[:,0]=logits[:,0].masked_fill(forced,-1e9);return Categorical(logits=logits)
def act(net,obs,policy='sampled'):
 a=np.zeros(len(obs),int);lp=np.zeros(len(obs),np.float32)
 with torch.no_grad():
  for role in (0,1):
   ix=[i for i,o in enumerate(obs) if o[1]==role]
   if not ix:continue
   d=dist(net,role,[obs[i] for i in ix]);p=d.probs
   if policy=='sampled':ac=d.sample()
   elif policy=='greedy':ac=p.argmax(1)
   else:ac=torch.where(p[:,0]>=.5,0,1+p[:,1:].argmax(1))
   a[ix]=ac.numpy();lp[ix]=d.log_prob(ac).numpy()
 return a,lp
def load(seed,mode=None):
 net=s.Model();net.load_state_dict(torch.load(D/(f's60_continued_{seed}.pt' if mode is None else f's61_{mode}_{seed}.pt'),weights_only=True));return net
def train(mode,seed,updates=8,episodes=12):
 torch.manual_seed(seed+61000);rng=np.random.default_rng(seed+61100);net=load(seed);opt=torch.optim.Adam(net.parameters(),lr=3e-4);rows=[];events=acts=0
 for u in range(updates):
  es=[Env(int(rng.integers(600000,900000)),TRAIN[i%4],mode) for i in range(episodes)];tr=[[] for e in es]
  while True:
   ids=[i for i,e in enumerate(es) if not e.terminal]
   if not ids:break
   ob=[es[i].observe() for i in ids];cent=np.stack([es[i].central() for i in ids]);flat=[o for oo in ob for o in oo];ac,lp=act(net,flat)
   with torch.no_grad():vs=net.critic(torch.from_numpy(cent)).flatten().numpy()
   pos=0
   for h,i in enumerate(ids):
    n=len(ob[h]);aa=ac[pos:pos+n];ll=lp[pos:pos+n];r=es[i].step(ob[h],aa,True);tr[i].append((cent[h],vs[h],ob[h],aa,ll,r,es[i].last_credit.copy()));pos+=n
  vv=[];ar=[[],[]]
  for traj in tr:
   nxt=adv=0.
   for c,v,ob,a,l,r,cr in reversed(traj):
    adv=r+s.GAMMA*nxt-v+s.GAMMA*.95*adv;vv.append((c,v+adv));nxt=v
    for o,aa,ll,cc in zip(ob,a,l,cr):ar[o[1]].append((o,aa,ll,adv+.5*cc))
  events+=len(vv);acts+=sum(map(len,ar));cx=torch.tensor(np.stack([x[0] for x in vv]));cy=torch.tensor([x[1] for x in vv],dtype=torch.float32)
  # Separate update RNG so physical scenario seeds stay identical across variants.
  rr=np.random.default_rng(seed+62000+u)
  for _ in range(3):
   for ix in np.array_split(rr.permutation(len(vv)),math.ceil(len(vv)/256)):
    loss=.5*(net.critic(cx[ix]).flatten()-cy[ix]).square().mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
   for role,data in enumerate(ar):
    if not data:continue
    for ix in np.array_split(rr.permutation(len(data)),math.ceil(len(data)/256)):
     ob,a,l,ad=zip(*(data[i] for i in ix));d=dist(net,role,ob);a=torch.tensor(a);l=torch.tensor(l);ad=torch.tensor(ad,dtype=torch.float32);ad=(ad-ad.mean())/(ad.std(unbiased=False)+1e-6);ratio=(d.log_prob(a)-l).exp();loss=-torch.minimum(ratio*ad,ratio.clamp(.8,1.2)*ad).mean()-.01*d.entropy().mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
  res=[e.result() for e in es];rows.append(dict(mode=mode,train_seed=seed,update=u+1,events=events,agent_actions=acts,episodes=(u+1)*episodes,safe_pct=np.mean([r['safe_pct'] for r in res]),violation_pct=100*np.mean([r['violation'] for r in res])))
  torch.save(net.state_dict(),D/f's61_{mode}_{seed}.pt');pd.DataFrame(rows).to_csv(D/f's61_train_{mode}_{seed}.csv',index=False)
  print(mode,seed,u+1,round(rows[-1]['safe_pct'],2),flush=True)
def evaluate(mode,seed,n=8,policy='sampled',profiles=TEST):
 net=load(seed,None if mode=='frozen' else 'base' if mode in ('safe','old_recovery') else mode);net.eval();rows=[];dr=[]
 for p in profiles:
  for i in range(n):
   e=Env(992100+i,p,'base' if mode=='frozen' else mode);torch.manual_seed(1992100+i);times=[];counts=[]
   while not e.terminal:
    st=time.perf_counter_ns();ob=e.observe();ac,_=act(net,ob,policy);ms=(time.perf_counter_ns()-st)/1e6;times.append(ms);counts.append(sum(len(o[2]) for o in ob));dr.append(dict(mode=mode,train_seed=seed,profile=p,seed=e.seed,t=e.t,ms=ms,candidates=counts[-1],policy=policy));e.step(ob,ac)
   row=e.result();row.update(mode=mode,train_seed=seed,policy=policy,mean_ms=np.mean(times),p95_ms=np.quantile(times,.95),max_ms=max(times),over5_pct=100*np.mean(np.array(times)>5),mean_candidates=np.mean(counts));rows.append(row)
 pd.DataFrame(rows).to_csv(D/f's61_eval_{mode}_{seed}_{policy}.csv',index=False);pd.DataFrame(dr).to_csv(D/f's61_dec_{mode}_{seed}_{policy}.csv',index=False);print('eval',mode,seed,policy,len(rows),flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);cmd,mode,seed=sys.argv[1:4];seed=int(seed)
 if cmd=='train':train(mode,seed,int(sys.argv[4]) if len(sys.argv)>4 else 8)
 else:evaluate(mode,seed,int(sys.argv[4]) if len(sys.argv)>4 else 8,sys.argv[5] if len(sys.argv)>5 else 'sampled')
