"""B v0.5: stress-tested admission and a deadline-aware shortlist."""
import numpy as np
from configs.stage61 import H
from .b04 import BEnv


def stress_end(arrival, work, last, closed):
    """Conservative service projection, using only the latest shared signal.

    All long first pauses cover minute 25 through 47. An open signal
    then also rules out a repeat under this generator. Bound lost time
    by both duration and the latest possible reopening.
    """
    short_only = not closed and 25 <= last < 48
    duration, reopen = (24, 49) if short_only else (48, 73)
    end = arrival + work + np.clip(reopen - arrival, 0, duration)
    if not short_only:
        end += np.where(end >= 68, np.clip(106 - np.maximum(arrival, 68), 0, 24), 0)
    return np.minimum(H, end)


def shortlist(env, ids, rank=True):
    a = env.a[ids]
    t = env.t
    arrival = t + a[:, 3] + a[:, 4]
    # Allow one unload per other ship, even if the snapshot is stale.
    work = a[:, 5] + 3 * (env.k - 1)
    end = stress_end(arrival, work, env.last, bool(env.cl[env.last]))
    keep = end - t <= a[:, 9]
    if not rank:
        return keep
    # Prefer loads that can still earn timely kg. If all are late,
    # retain the safe pool so that late deliveries remain possible.
    cycle = a[:, 3] + 2 * a[:, 4] + a[:, 5]
    slack = a[:, 2] - arrival - a[:, 5]
    viable = np.flatnonzero(keep & (slack >= 0))
    if len(viable):
        score = a[:, 1] / cycle * (1 + .2 * np.clip(slack / 10, 0, 1))
        best = viable[np.argsort(-score[viable], kind='stable')[:3]]
        keep[:] = False
        keep[best] = True
    return keep


class B05Env(BEnv):
    def __init__(self, seed, profile, rank=True):
        super().__init__(seed, profile, 'full')
        self.rank = rank

    def observe(self):
        obs = super().observe()
        if not obs or obs[0][1]:
            return obs
        mask = shortlist(self, obs[0][4], self.rank)
        self.pruned += int((~mask).sum())
        return [(k, r, f[mask], g, ids[mask]) if not r else (k, r, f, g, ids)
                for k, r, f, g, ids in obs]
