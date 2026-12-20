"""Shared vessel actors, receiver actor and centralized critic."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from configs.stage61 import F,G,C,CHECKPOINTS
class Actor(nn.Module):

    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(F, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh())
        self.job = nn.Sequential(nn.Linear(64 + G, 48), nn.Tanh(), nn.Linear(48, 1))
        self.wait = nn.Sequential(nn.Linear(32 + G, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, x, g, m):
        h = self.enc(x)
        p = (h * m[:, :, None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        v = torch.cat([p, g], 1)
        l = self.job(torch.cat([h, v[:, None, :].expand(-1, h.shape[1], -1)], 2)).squeeze(-1).masked_fill(~m, -1000000000.0)
        return Categorical(logits=torch.cat([self.wait(v), l], 1))

class Model(nn.Module):

    def __init__(self):
        super().__init__()
        self.actors = nn.ModuleList([Actor(), Actor()])
        self.critic = nn.Sequential(nn.Linear(C, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

def pack(obs):
    n = max(1, max((len(o[2]) for o in obs)))
    x = np.zeros((len(obs), n, F), np.float32)
    m = np.zeros((len(obs), n), bool)
    g = np.stack([o[3] for o in obs])
    for i, o in enumerate(obs):
        x[i, :len(o[2])] = o[2]
        m[i, :len(o[2])] = True
    return (torch.from_numpy(x), torch.from_numpy(g), torch.from_numpy(m))
def dist(net, role, obs):
    d = net.actors[role](*pack(obs))
    forced = torch.tensor([o[3][6] == 2 for o in obs])
    logits = d.logits.clone()
    logits[:, 0] = logits[:, 0].masked_fill(forced, -1000000000.0)
    return Categorical(logits=logits)

def act(net, obs, policy='sampled'):
    a = np.zeros(len(obs), int)
    lp = np.zeros(len(obs), np.float32)
    with torch.no_grad():
        for role in (0, 1):
            ix = [i for i, o in enumerate(obs) if o[1] == role]
            if not ix:
                continue
            d = dist(net, role, [obs[i] for i in ix])
            p = d.probs
            if policy == 'sampled':
                ac = d.sample()
            elif policy == 'greedy':
                ac = p.argmax(1)
            else:
                ac = torch.where(p[:, 0] >= 0.5, 0, 1 + p[:, 1:].argmax(1))
            a[ix] = ac.numpy()
            lp[ix] = d.log_prob(ac).numpy()
    return (a, lp)

def load(seed, mode=None):
    net = Model()
    net.load_state_dict(torch.load(CHECKPOINTS / (f's60_continued_{seed}.pt' if mode is None else f's61_{mode}_{seed}.pt'), weights_only=True))
    return net
