"""Six phases: idle, loading, travel, queue, unload, return."""
import numpy as np
from itertools import permutations
from configs import stage61 as s
from .physics import Clock, generate
from .observations import Observations
from .resources import Resources
from .evaluation import Metrics

class PhysicalEnv(Clock,Observations,Resources,Metrics):
    def __init__(self, seed, p, mode):
        self.seed = seed
        self.p = p
        self.mode = mode
        self.a, self.cl, self.o, self.lag, self.k = generate(seed, p)
        self.n = len(self.a)
        self.total = self.a[:, 1].sum()
        self.t = -1
        self.ph = np.zeros(self.k, int)
        self.j = np.full(self.k, -1, int)
        self.end = np.zeros(self.k, int)
        self.start = np.full(self.n, -1, int)
        self.done = np.full(self.n, -1, int)
        self.bad = np.zeros(self.n, bool)
        self.hist = []
        self.last = 0
        self.r = 0.0
        self.deficit = 0.0
        self.worst = 0.0
        self.bad_minutes = 0
        self.work = np.zeros(self.n, int)
        self.count = np.zeros(4, int)
        self.oxygen = 0.0
        self.waitoxygen = 0.0
        self.conflicts = 0
        self.arbitrations = 0
        self.terminal = False
        self.decision_count = 0
        self.advance()

    def avail(self):
        return np.flatnonzero((self.a[:, 0] <= self.t) & (self.start < 0))

class Env(PhysicalEnv):

    def __init__(self, seed, p, mode):
        super().__init__(seed, p, 'base')
        self.variant = mode
        self.last_credit = np.array([])
        self.forced = 0
        self.pruned = 0
        self.raw = 0

    def observe(self):
        if self.variant in ('old_recovery', 'safe'):
            self.mode = 'recovery' if self.variant == 'old_recovery' else 'safe'
            out = super().observe()
            self.mode = 'base'
            return out
        t = self.t
        out = []
        q = self.avail()
        replan = self.variant in ('replan', 'all')
        compress = self.variant in ('compress', 'all')
        if len(q) and np.any(self.ph == 0) and (not np.any(self.ph == 1)):
            eta, age, closed, z = self.est(q)
            a = self.a[q]
            slack = a[:, 2] - t - eta
            margin = a[:, 9] - eta
            raw = len(q)
            if replan:
                nactive = int(np.sum((z >= 1) & (z <= 4)))
                reserve = 8 + age + 16 * closed + 2 * nactive
                valid = margin >= reserve
                q = q[valid]
                eta = eta[valid]
                slack = slack[valid]
                margin = margin[valid]
                a = self.a[q]
            if compress and len(q) > 32:
                score = a[:, 1] / np.maximum(eta, 1) * (1 + 0.4 * np.clip(slack / 20, -1, 1) + 0.4 * np.clip(margin / 20, -1, 1))
                feasible = (slack >= 0) & (margin >= 0)
                bonus = np.where(feasible, 2.0, 0.0)
                order = np.argpartition(-(score + bonus), 11)[:12]
                if feasible.any():
                    ix = np.flatnonzero(feasible)
                    anchors = [ix[np.argmin(slack[ix])], ix[np.argmin(margin[ix])]]
                    ids = list(dict.fromkeys([*map(int, anchors), *map(int, order)]))[:12]
                    order = np.array(ids)
                q = q[order]
                eta = eta[order]
            self.raw += raw
            self.pruned += raw - len(q)
            f = self.features(q, eta)
            nq = raw
            for k in np.flatnonzero(self.ph == 0):
                g = np.array([t / s.H, age / 40, float(closed), np.sum((z >= 1) & (z <= 4)) / self.k, nq / 60, k / max(1, self.k - 1), 0], np.float32)
                out.append((int(k), 0, f, g, q))
        if np.any(self.ph == 3) and (not self.cl[t]) and (not np.any(self.ph == 4)):
            ks = np.flatnonzero(self.ph == 3)
            ids = self.j[ks]
            a = self.a[ids]
            elapsed = t - self.start[ids]
            eta = elapsed + a[:, 5]
            margin = a[:, 9] - eta
            mandatory = False
            if replan:

                def key(order):
                    clock = t
                    timely = safe = 0.0
                    m = 0.0
                    for i in order:
                        clock += a[i, 5]
                        sm = a[i, 9] - (clock - self.start[ids[i]])
                        if sm >= 0 and (not self.bad[ids[i]]):
                            safe += a[i, 1]
                            timely += a[i, 1] * int(clock <= a[i, 2])
                            m += a[i, 1] * min(sm, 30)
                    return (timely, safe, m)
                if len(ks) > 1 or np.any((margin >= 0) & (margin < 4)):
                    best = max(permutations(range(len(ks))), key=key)
                    i = best[0]
                    ks = ks[i:i + 1]
                    ids = ids[i:i + 1]
                    eta = eta[i:i + 1]
                    mandatory = True
            f = self.features(ids, eta)
            f[:, 8] = (t - self.end[ks]) / 30
            g = np.array([t / s.H, 0, 0, len(ks) / self.k, 0, 0, 2 if mandatory else 1], np.float32)
            out.append((self.k, 1, f, g, ks))
        return out

    def projected_value(self, obs, actions):
        t = self.t
        ph = self.ph.copy()
        js = self.j.copy()
        end = self.end.copy()
        start = self.start.copy()
        bids = []
        for (agent, role, f, g, ids), a in zip(obs, actions):
            if not a:
                continue
            if role == 1:
                k = int(ids[a - 1])
                ph[k] = 4
                end[k] = int(self.a[js[k], 5])
            else:
                bids.append((agent, int(ids[a - 1])))
        if bids:
            k, j = min(bids, key=lambda z: (z[0] - t) % self.k)
            ph[k] = 1
            js[k] = j
            end[k] = t + int(self.a[j, 3])
            start[j] = t
        free = np.full(self.k, float(t))
        dock = t + 12 * int(self.cl[t])
        pump = t
        value = 0.0
        active = []
        for k, (p, j, e) in enumerate(zip(ph, js, end)):
            if p == 5:
                free[k] = e
            elif 1 <= p <= 4:
                arr = t if p >= 3 else max(t, e) + (self.a[j, 4] if p == 1 else 0)
                un = e if p == 4 else self.a[j, 5]
                active.append((0 if p == 4 else 1, arr, self.a[j, 9] + start[j], k, j, un))
                if p == 1:
                    pump = max(pump, e)
        for _, arr, _, k, j, u in sorted(active):
            dock = max(arr, dock) + u
            free[k] = dock + self.a[j, 4]
            safe = dock - start[j] <= self.a[j, 9] and (not self.bad[j])
            value += self.a[j, 1] * (int(safe and dock <= self.a[j, 2]) - 0.5 * int(not safe))
        q = np.flatnonzero((self.a[:, 0] <= t) & (start < 0))
        q = q[np.argsort(self.a[q, 2], kind='stable')]
        for j in q[:24]:
            a = self.a[j]
            k = int(np.argmin(free))
            st = max(pump, free[k])
            ed = max(st + a[3] + a[4], dock) + a[5]
            if ed <= a[2] and ed - st <= a[9]:
                value += a[1]
                pump = st + a[3]
                dock = ed
                free[k] = ed + a[4]
        return value / self.total

    def step(self, obs, actions, training=False):
        self.last_credit = np.zeros(len(obs), np.float32)
        if training and self.variant in ('credit', 'all') and np.any(actions):
            v = self.projected_value(obs, actions)
            for i, a in enumerate(actions):
                if a:
                    cf = actions.copy()
                    cf[i] = 0
                    self.last_credit[i] = v - self.projected_value(obs, cf)
        self.forced += sum((int(o[3][6] == 2) for o in obs))
        return super().step(obs, actions)

    def result(self):
        return dict(super().result(), mandatory=self.forced, pruned=self.pruned, raw_candidates=self.raw)
