"""Loader and dock arbitration with original reward accounting."""
import numpy as np
from configs.stage61 import GAMMA
class Resources:
    def potential(self):
        t = self.t
        free = np.full(self.k, float(t))
        dock = t
        pump = t
        value = 0.0
        active = []
        for k, (ph, j, end) in enumerate(zip(self.ph, self.j, self.end)):
            if ph == 5:
                free[k] = end
            elif 1 <= ph <= 4:
                arr = t if ph >= 3 else max(t, end) + (self.a[j, 4] if ph == 1 else 0)
                u = end if ph == 4 else self.a[j, 5]
                active.append((arr, k, j, u))
                if ph == 1:
                    pump = max(pump, end)
        if self.cl[t]:
            dock += 12
        for arr, k, j, u in sorted(active):
            dock = max(arr, dock) + u
            free[k] = dock + self.a[j, 4]
            value += self.a[j, 1] * int(dock <= self.a[j, 2] and dock - self.start[j] <= self.a[j, 9] and (not self.bad[j]))
        q = self.avail()
        q = q[np.argsort(self.a[q, 2], kind='stable')]
        for j in q[:20]:
            a = self.a[j]
            k = int(np.argmin(free))
            st = max(pump, free[k])
            end = max(st + a[3] + a[4], dock) + a[5]
            if end <= a[2] and end - st <= a[9]:
                value += a[1]
                pump = st + a[3]
                dock = end
                free[k] = end + a[4]
        return 0.7 * value / self.total

    def step(self, obs, actions):
        r = self.r
        phi = self.potential() if self.mode in ('reward', 'all') else 0.0
        t = self.t
        bids = []
        for (agent, role, f, g, ids), a in zip(obs, actions):
            if a == 0:
                continue
            if role == 1:
                k = int(ids[a - 1])
                assert self.ph[k] == 3
                self.ph[k] = 4
                self.end[k] = int(self.a[self.j[k], 5])
            else:
                bids.append((agent, int(ids[a - 1])))
        if bids:
            self.arbitrations += int(len(bids) > 1)
            k, j = min(bids, key=lambda z: (z[0] - t) % self.k)
            assert self.ph[k] == 0 and self.start[j] < 0
            self.ph[k] = 1
            self.j[k] = j
            self.end[k] = t + int(self.a[j, 3])
            self.start[j] = t
        assert np.sum(self.ph == 1) <= 1 and np.sum(self.ph == 4) <= 1
        assert len(set(self.j[self.ph > 0])) == np.sum(self.ph > 0)
        self.decision_count += 1
        self.advance()
        reward = self.r - r
        if self.mode in ('reward', 'all'):
            reward += GAMMA * (0.0 if self.terminal else self.potential()) - phi
        return reward
