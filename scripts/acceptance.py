"""Predefined engineering fixtures and common end-of-minute metrics."""
from dataclasses import asdict, replace
from pathlib import Path
from math import ceil
import json
import random
from src.tank import Equipment
from src.transfer import Transfer, Batch, Outage

PLAN = json.loads((Path(__file__).resolve().parents[1]/'configs/acceptance.json').read_text())


def fixture(seed, case, factor='reference', level=0):
    cfg = Equipment.load()
    if case in PLAN['backup']:
        cfg = replace(cfg, reserve_mg=PLAN['reserve_mg'])
    if factor not in ('mass_delta_kg', 'reference'):
        cfg = replace(cfg, **{factor: level})
    rng = random.Random(seed)
    jobs = []
    for j in range(PLAN['job_count']):
        kg = rng.randint(*PLAN['kg_range']) + (level if factor == 'mass_delta_kg' else 0)
        release = j * PLAN['release_gap']
        if kg > cfg.max_kg:
            raise ValueError('capacity confounds comparison')
        jobs.append(Batch(kg, release, release+PLAN['deadline_offset']))
    stops = []
    for device, start, end, *target in PLAN['scenarios'][case]:
        if end == '5+second_load':
            end = 5 + ceil(jobs[1].kg/cfg.load_kg_min)
        stops.append(Outage(device, start, end, *target))
    return cfg, jobs, stops


def summarize(cfg, jobs, start, done, rows):
    low = [0]*len(jobs)
    area = peak = 0.
    minimum = float('inf')
    for r in rows:
        if r['job'] is not None:
            minimum = min(minimum, r['do_end'])
            d = max(0., cfg.threshold-r['do_end'])
            if d > 1e-9:
                low[r['job']] += 1
                area += d
                peak = max(peak, d)
    total = sum(b.kg for b in jobs)
    safe = timely = 0
    batches = []
    for j, b in enumerate(jobs):
        ok = done[j] is not None and not low[j]
        safe += b.kg if ok else 0
        timely += b.kg if ok and done[j] <= b.due else 0
        batches.append(dict(job=j, **asdict(b), start=start[j], done=done[j], low=low[j]))
    return dict(total=total, completed=sum(t is not None for t in done),
                safe_kg=safe, timely_kg=timely, safe_pct=100*safe/total,
                timely_pct=100*timely/total, low_batches=sum(bool(n) for n in low),
                low_minutes=sum(low), area=area, peak=peak, min_do=minimum), batches


def physical(cfg, jobs, stops):
    env = Transfer(cfg, jobs, stops)
    start = [None]*len(jobs)
    rows = []
    for t in range(PLAN['minutes']):
        free, ready = env.available()
        request = None
        if free and ready:
            request = free[0], ready[0]
            start[ready[0]] = t
        rows.extend(env.step(request))
    report, batches = summarize(cfg, jobs, start, env.done, rows)
    metrics = env.metrics()
    report.update(native_low=metrics['low_minutes'], native_timely=metrics['safe_timely_kg'],
                  draw=metrics['draw_mg'], remaining=sum(s.tank.stock for s in env.ships), unmet=metrics['unmet_mg'])
    for j, b in enumerate(batches):
        b.update(ship=env.owner[j], received=env.received[j], source=env.source[j])
    return report, batches, rows


def designs():
    for seed in PLAN['seeds']:
        for case in PLAN['scenarios']:
            yield seed, case, 'reference', 0
            if case in PLAN['paired']:
                for factor, levels in PLAN['levels'].items():
                    for level in levels:
                        yield seed, case, factor, level
