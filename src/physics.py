"""Stage 60 synthetic jobs and clock shared by Stage 61."""
import math
import numpy as np
from configs.stage61 import H, P, TRAIN
def generate(seed, p):
    n, k = P[p]
    r = np.random.default_rng(seed)
    a = []
    for i in range(n):
        rel = int(r.integers(0, 22))
        kg = int(r.integers(30, 91))
        due = rel + int(r.integers(25, 65))
        tr = int(r.integers(7, 11))
        u, v = r.random(2)
        sup = 8 + 6 * v
        c = 6.6 + 0.8 * u
        dec = max(0, (0.3 * kg - sup) * 1000 / (60 * 3000))
        a.append([rel, kg, due, math.ceil(kg / 20), tr, math.ceil(kg / 30), sup, c, dec, (c - 5) / max(dec, 1e-08)])
    r = np.random.default_rng(seed + 81001)
    cl = np.zeros(H + 1, bool)
    o = cl.copy()
    lag = 0
    if p != 'normal':
        t = int(r.integers(12, 26))
        d = int(r.integers(12, 25)) if p in TRAIN else int(r.integers(36, 49))
        cl[t:t + d] = True
        if p == 'repeat':
            t = int(r.integers(68, 83))
            cl[t:t + int(r.integers(12, 25))] = True
    if p in ('large_shift', 'repeat', 'scale240'):
        t = int(r.integers(8, 20))
        o[t:t + 35] = True
        lag = 5
    return (np.array(a), cl, o, lag, k)

class Clock:
    def advance(self):
        while self.t < H:
            if self.t >= 0:
                for k, ph in enumerate(self.ph):
                    j = self.j[k]
                    if ph == 0:
                        self.count[0] += 1
                    elif ph == 5:
                        self.count[3] += 1
                    else:
                        g = self.a[j, 6] / 60
                        self.oxygen += g
                        if ph == 3 or (ph == 4 and self.cl[self.t + 1]):
                            self.count[2] += 1
                            self.waitoxygen += g
                        else:
                            self.count[1] += 1
                            self.work[j] += 1
            self.t += 1
            t = self.t
            for k, ph in enumerate(self.ph):
                j = self.j[k]
                if 1 <= ph <= 4:
                    deficit = max(0.0, 5 - (self.a[j, 7] - self.a[j, 8] * (t - self.start[j])))
                    if deficit > 1e-09:
                        self.deficit += deficit
                        self.worst = max(self.worst, deficit)
                        self.bad_minutes += 1
                        if not self.bad[j]:
                            if not self.bad.any():
                                self.r -= 0.35
                            self.bad[j] = True
                            self.r -= 0.5 * self.a[j, 1] / self.total
                if ph == 1 and self.end[k] <= t:
                    self.ph[k] = 2
                    self.end[k] = t + int(self.a[j, 4])
                elif ph == 2 and self.end[k] <= t:
                    self.ph[k] = 3
                    self.end[k] = t
                elif ph == 5 and self.end[k] <= t:
                    self.ph[k] = 0
                    self.j[k] = -1
            for k in np.flatnonzero(self.ph == 4):
                if not self.cl[t]:
                    self.end[k] -= 1
                    j = self.j[k]
                    if self.end[k] == 0:
                        self.done[j] = t
                        self.ph[k] = 5
                        self.end[k] = t + int(self.a[j, 4])
                        self.r += self.a[j, 1] / self.total * (0.05 + int(t <= self.a[j, 2] and (not self.bad[j])))
            self.hist.append((self.ph.copy(), self.j.copy(), self.end.copy()))
            if not self.o[t]:
                self.last = max(0, t - self.lag)
            if t >= H:
                break
            q = self.avail()
            dock = np.any(self.ph == 3) and (not self.cl[t]) and (not np.any(self.ph == 4))
            dispatch = len(q) > 0 and np.any(self.ph == 0) and (not np.any(self.ph == 1))
            if dock or dispatch:
                return
        self.terminal = True
