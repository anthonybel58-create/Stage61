"""Stage 61 update loop. Write only to the new per-run directory."""
import math
import numpy as np
import pandas as pd
import torch
from torch import nn
from configs import stage61 as s
from configs.stage61 import TRAIN
from .environment import Env
from .algorithms import load, act, dist
def train(mode, seed, D, updates=8, episodes=12):
    torch.manual_seed(seed + 61000)
    rng = np.random.default_rng(seed + 61100)
    net = load(seed)
    opt = torch.optim.Adam(net.parameters(), lr=0.0003)
    rows = []
    events = acts = 0
    for u in range(updates):
        es = [Env(int(rng.integers(600000, 900000)), TRAIN[i % 4], mode) for i in range(episodes)]
        tr = [[] for e in es]
        while True:
            ids = [i for i, e in enumerate(es) if not e.terminal]
            if not ids:
                break
            ob = [es[i].observe() for i in ids]
            cent = np.stack([es[i].central() for i in ids])
            flat = [o for oo in ob for o in oo]
            ac, lp = act(net, flat)
            with torch.no_grad():
                vs = net.critic(torch.from_numpy(cent)).flatten().numpy()
            pos = 0
            for h, i in enumerate(ids):
                n = len(ob[h])
                aa = ac[pos:pos + n]
                ll = lp[pos:pos + n]
                r = es[i].step(ob[h], aa, True)
                tr[i].append((cent[h], vs[h], ob[h], aa, ll, r, es[i].last_credit.copy()))
                pos += n
        vv = []
        ar = [[], []]
        for traj in tr:
            nxt = adv = 0.0
            for c, v, ob, a, l, r, cr in reversed(traj):
                adv = r + s.GAMMA * nxt - v + s.GAMMA * 0.95 * adv
                vv.append((c, v + adv))
                nxt = v
                for o, aa, ll, cc in zip(ob, a, l, cr):
                    ar[o[1]].append((o, aa, ll, adv + 0.5 * cc))
        events += len(vv)
        acts += sum(map(len, ar))
        cx = torch.tensor(np.stack([x[0] for x in vv]))
        cy = torch.tensor([x[1] for x in vv], dtype=torch.float32)
        rr = np.random.default_rng(seed + 62000 + u)
        for _ in range(3):
            for ix in np.array_split(rr.permutation(len(vv)), math.ceil(len(vv) / 256)):
                loss = 0.5 * (net.critic(cx[ix]).flatten() - cy[ix]).square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
            for role, data in enumerate(ar):
                if not data:
                    continue
                for ix in np.array_split(rr.permutation(len(data)), math.ceil(len(data) / 256)):
                    ob, a, l, ad = zip(*(data[i] for i in ix))
                    d = dist(net, role, ob)
                    a = torch.tensor(a)
                    l = torch.tensor(l)
                    ad = torch.tensor(ad, dtype=torch.float32)
                    ad = (ad - ad.mean()) / (ad.std(unbiased=False) + 1e-06)
                    ratio = (d.log_prob(a) - l).exp()
                    loss = -torch.minimum(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean() - 0.01 * d.entropy().mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
        res = [e.result() for e in es]
        rows.append(dict(mode=mode, train_seed=seed, update=u + 1, events=events, agent_actions=acts, episodes=(u + 1) * episodes, safe_pct=np.mean([r['safe_pct'] for r in res]), violation_pct=100 * np.mean([r['violation'] for r in res])))
        torch.save(net.state_dict(), D / f's61_{mode}_{seed}.pt')
        pd.DataFrame(rows).to_csv(D / f's61_train_{mode}_{seed}.csv', index=False)
        print(mode, seed, u + 1, round(rows[-1]['safe_pct'], 2), flush=True)
