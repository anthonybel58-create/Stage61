"""Delayed common snapshot, candidate features and central training state."""
import numpy as np
from configs.stage61 import H, K
class Observations:
    def est(self, q, actual=False):
        t = self.t
        z, jj, ends = self.hist[self.last] if not actual else (self.ph, self.j, self.end)
        closed = self.cl[self.last] if not actual else self.cl[t]
        age = t - self.last if not actual else 0
        a = self.a[q]
        arr = t + a[:, 3] + a[:, 4]
        dock = np.full(len(q), float(t))
        active = []
        for ph, j, end in zip(z, jj, ends):
            if 1 <= ph <= 4:
                at = t if ph >= 3 else max(t, end) + (self.a[j, 4] if ph == 1 else 0)
                un = end if ph == 4 else self.a[j, 5]
                active.append((at, un))
        for at, un in sorted(active):
            dock = np.where(at <= arr, np.maximum(dock, at) + un, dock)
        eta = np.maximum(arr, dock) - t + a[:, 5] + 5 * closed
        return (eta, age, closed, z)

    def features(self, q, eta):
        a = self.a[q]
        t = self.t
        return np.column_stack([a[:, 1] / 90, a[:, 3] / 5, a[:, 4] / 10, a[:, 5] / 3, np.clip((a[:, 2] - t) / 65, -3, 3), (t - a[:, 0]) / 65, np.minimum(a[:, 9] / 30, 3), np.clip((a[:, 9] - eta) / 30, -3, 3), np.minimum(eta / 30, 5), np.clip((a[:, 2] - t - eta) / 30, -5, 3)]).astype(np.float32)

    def observe(self):
        t = self.t
        out = []
        q = self.avail()
        mode = self.mode
        if len(q) and np.any(self.ph == 0) and (not np.any(self.ph == 1)):
            eta, age, closed, z = self.est(q)
            a = self.a[q]
            slack = a[:, 2] - t - eta
            margin = a[:, 9] - eta
            valid = np.ones(len(q), bool)
            if mode in ('recovery', 'all', 'safe'):
                reserve = 48 + age if mode == 'safe' else 10 + age + 12 * closed + 2 * np.sum((z >= 1) & (z <= 4))
                valid = margin >= reserve
            q = q[valid]
            eta = eta[valid]
            slack = slack[valid]
            margin = margin[valid]
            a = self.a[q]
            if mode in ('compress', 'all') and len(q) > K:
                score = a[:, 1] / np.maximum(eta, 1) * (1 + 0.4 * np.clip(slack / 20, -1, 1) + 0.4 * np.clip(margin / 20, -1, 1))
                picks = np.argpartition(-score, K - 1)[:K]
                picks = picks[np.argsort(-score[picks], kind='stable')]
                q = q[picks]
                eta = eta[picks]
            f = self.features(q, eta)
            for k in np.flatnonzero(self.ph == 0):
                g = np.array([t / H, age / 40, float(closed), np.sum((z >= 1) & (z <= 4)) / self.k, len(self.avail()) / 60, k / max(1, self.k - 1), 0], np.float32)
                out.append((int(k), 0, f, g, q))
        if np.any(self.ph == 3) and (not self.cl[t]) and (not np.any(self.ph == 4)):
            ks = np.flatnonzero(self.ph == 3)
            ids = self.j[ks]
            a = self.a[ids]
            elapsed = t - self.start[ids]
            eta = elapsed + a[:, 5]
            margin = a[:, 9] - eta
            if mode in ('recovery', 'all') and margin.min() < 12:
                i = int(np.argmin(margin))
                ks = ks[i:i + 1]
                ids = self.j[ks]
                eta = eta[i:i + 1]
            f = self.features(ids, eta)
            f[:, 8] = (t - self.end[ks]) / 30
            g = np.array([t / H, 0, 0, len(ks) / self.k, 0, 0, 1], np.float32)
            out.append((self.k, 1, f, g, ks))
        return out

    def central(self):
        q = self.avail()
        t = self.t
        active = (self.ph >= 1) & (self.ph <= 4)
        ids = self.j[active]
        slack = self.a[ids, 9] - (t - self.start[ids]) if len(ids) else np.array([60.0])
        return np.array([t / H, len(q) / 60, self.a[q, 1].sum() / 3600, float(self.cl[t]), float(self.o[t]), (t - self.last) / 40, *[np.mean(self.ph == i) for i in range(6)], np.clip(slack.min() / 30, -3, 3), self.done.__ge__(0).mean()], np.float32)
