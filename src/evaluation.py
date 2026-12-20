"""Original completion, utilization and violation metrics."""
import numpy as np
from configs.stage61 import H
class Metrics:
    def result(self):
        safe = (self.done >= 0) & ~self.bad
        timely = safe & (self.done <= self.a[:, 2])
        kg = self.a[:, 1]
        assert self.count.sum() == self.k * H
        assert np.all(self.done[self.done >= 0] >= self.start[self.done >= 0])
        assert kg[timely].sum() <= kg[safe].sum() <= kg[self.done >= 0].sum() <= self.total
        return dict(seed=self.seed, profile=self.p, safe_pct=100 * kg[timely].sum() / self.total, violation=int(self.bad.any()), unsafe_minutes=self.bad_minutes, deficit=self.deficit, max_deficit=self.worst, productive_pct=100 * self.count[1] / (self.k * H), useful_pct=100 * self.work[timely].sum() / (self.k * H), blocked_pct=100 * self.count[2] / (self.k * H), idle_pct=100 * self.count[0] / (self.k * H), return_pct=100 * self.count[3] / (self.k * H), oxygen_g=self.oxygen, wait_oxygen_g=self.waitoxygen, safe_kg=kg[safe].sum(), timely_kg=kg[timely].sum(), total_kg=self.total, arbitrations=self.arbitrations, decisions=self.decision_count)
