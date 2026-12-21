"""Use the unchanged baseline clock and resource step on shared input tables."""
import math
from unittest.mock import patch
import numpy as np
from configs.stage61 import H
from src.environment import PhysicalEnv
from scripts.acceptance import PLAN, summarize


def baseline(seed, cfg, jobs, stops):
    if (H != PLAN['minutes'] or cfg.water_l != 3000 or cfg.threshold != 5 or
            any(o.device != 'unload' for o in stops)):
        raise ValueError('unsupported baseline fixture')
    supply = PLAN['old_supply_g_h']
    table = []
    for job in jobs:
        slope = max(0., (.3*job.kg-supply)*1000/(60*3000))
        table.append([job.release, job.kg, job.due, math.ceil(job.kg/cfg.load_kg_min),
                      math.ceil(cfg.distance_m/cfg.speed_m_min), math.ceil(job.kg/cfg.unload_kg_min),
                      supply, cfg.initial_do, slope, (cfg.initial_do-5)/max(slope, 1e-8)])
    closed = np.zeros(H+1, bool)
    for o in stops:
        closed[o.start:o.end] = True
    inputs = np.array(table), closed, np.zeros_like(closed), 0, cfg.ships
    with patch('src.environment.generate', return_value=inputs):
        env = PhysicalEnv(seed, 'normal', 'base')
    owners = [None]*len(jobs)
    while not env.terminal:
        obs = []
        free = np.flatnonzero(env.ph == 0)
        ready = env.avail()
        if len(free) and len(ready) and not np.any(env.ph == 1):
            i, j = int(free[0]), int(ready[0])
            owners[j] = i
            obs.append((i, 0, None, None, [j]))
        if not closed[env.t] and not np.any(env.ph == 4):
            queue = np.flatnonzero(env.ph == 3)
            if len(queue):
                i = min(queue, key=lambda k: (env.end[k], k))
                obs.append((cfg.ships, 1, None, None, [int(i)]))
        env.step(obs, [1]*len(obs))
    start = [int(x) if x >= 0 else None for x in env.start]
    done = [int(x) if x >= 0 else None for x in env.done]
    rows = []
    for j, t0 in enumerate(start):
        if t0 is not None:
            for t in range(t0, done[j] or H):
                rows.append(dict(job=j, ship=owners[j], t=t,
                                 do_end=cfg.initial_do-env.a[j, 8]*(t+1-t0)))
    report, batches = summarize(cfg, jobs, start, done, rows)
    metrics = env.result()
    for key, col in [('low_minutes', 'unsafe_minutes'), ('area', 'deficit'),
                     ('peak', 'max_deficit'), ('timely_kg', 'timely_kg'), ('safe_kg', 'safe_kg')]:
        if not math.isclose(report[key], metrics[col], abs_tol=1e-8):
            raise ValueError((key, metrics[col], report[key]))
    report.update(native_low=env.bad_minutes, native_timely=metrics['timely_kg'])
    for j, b in enumerate(batches):
        b.update(ship=owners[j])
    return report, batches, rows


def check_pair(a, b):
    for x, y in zip(a, b, strict=True):
        for k in ('job', 'kg', 'release', 'due', 'ship', 'start', 'done'):
            if x[k] != y[k]:
                raise ValueError((k, x, y))
