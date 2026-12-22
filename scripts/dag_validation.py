"""Replay matched physical scenarios, check DAG and publish per-event evidence."""
from pathlib import Path
from dataclasses import replace
from collections import Counter
from random import Random
import json
import sys
import hashlib

from scripts.physical import save
from src.dependency import build, descendants
from src.task_analysis import analyze
from src.transfer import Transfer, Batch, Outage
from src.tank import Equipment

P = json.loads((Path(__file__).resolve().parents[1]/'configs/dag.json').read_text())
KW = {k: P[k] for k in ('horizon','limit','buffer')}


def requests(env):
    ships, jobs = env.available()
    if ships and jobs:
        return ships[0], jobs[0]


def fixture(seed, case):
    rng = Random(seed)
    cfg = replace(Equipment.load(), reserve_mg=P['reserve_mg'].get(case, 0))
    jobs = [Batch(rng.randint(*P['special_kg'].get(case, P['kg'])), r, r+P['due_offset'])
            for r in P['special_release'].get(case, P['release'])]
    return Transfer(cfg, jobs, [Outage(*o) for o in P['cases'][case]])


def require(condition, msg):
    if not condition:
        raise ArithmeticError(msg)


def trial(seed, case):
    env = fixture(seed, case)
    ref = analyze(env, [], requests, **KW)
    plan = analyze(env, [], requests, reference=ref, announced=env.outages, **KW)
    rows, snapshots, revisions = [], [], []
    points = {0, 1, 15, 30, 60, 100, P['horizon']}
    for o in env.outages:
        points.update((o.start, o.end))
    for now in range(P['horizon']+1):
        if now in points:
            view = analyze(env, rows, requests, reference=ref, announced=env.outages, **KW)
            require(view.times == plan.times and view.edges == plan.edges, (case, now))
            for j, risk in view.risk.items():
                snapshots.append(dict(t=now, job=j, **risk))
            # A second forecast receives only incidents that have started.
            announced = [o for o in env.outages if o.start <= now]
            online = analyze(env, rows, requests, announced=announced, **KW)
            for j, risk in online.risk.items():
                revisions.append(dict(t=now, job=j, finish=risk['finish'], status=risk['status'],
                                      deadline=risk['deadline'], margin=risk['margin'],
                                      announced=len(announced)))
        if now < P['horizon']:
            rows.extend(env.step(requests(env)))
    nodes, edges, actual = build(env.cfg, env.jobs, rows)
    require(actual == plan.times and edges == plan.edges, (case, 'actual graph'))
    if case == 'independent':
        require((1,'out') not in descendants(edges, (0,'out')) and
                plan.changes[1,'out'] == (0,0), 'false propagation')
    if case == 'isolated':
        require(plan.changes[0,'unload'][1] == 1 and
                all(plan.changes[1,p] == (0,0) for p in ('load','out','queue','unload','return')),
                'isolated branch should not move')
    if case == 'censored':
        require(all(r['reason'] == 'censored' and r['margin'] is None for r in plan.risk.values()),
                'unknown deadline expected')
    if case == 'absorbed':
        require(plan.changes[0,'load'][1] == 5 and plan.changes[1,'load'] == (0,0), 'gap')
    tasks, links, jobs = [], [], []
    for v, a in sorted(nodes.items()):
        s, f = actual[v]
        tasks.append(dict(job=v[0], phase=v[1], ship=a.ship, work=a.work, release=a.release,
                          base_s=ref.times[v][0], base_f=ref.times[v][1], start=s, end=f,
                          delta_s=plan.changes[v][0], delta_f=plan.changes[v][1],
                          reachable=len(descendants(edges, v))))
    for u, v, kind in sorted(set(edges) | set(ref.edges)):
        gap, absorb = plan.gaps.get((u,v,kind), (None,None))
        links.append(dict(src=u[0], src_phase=u[1], dst=v[0], dst_phase=v[1], kind=kind,
                          base=(u,v,kind) in ref.edges, current=(u,v,kind) in edges,
                          base_gap=gap, absorbed_on_edge=absorb))
    for j, job in enumerate(env.jobs):
        risk = plan.risk[j]
        require(env.done[j] == risk['finish'] and bool(env.low[j]) == risk['infeasible'],
                (case, j, 'outcome'))
        u = (j,'unload')
        jobs.append(dict(job=j, kg=job.kg, release=job.release, ship=env.owner[j],
                         base_finish=ref.times[u][1], base_deadline=ref.risk[j]['deadline'],
                         base_margin=ref.risk[j]['margin'], delta=plan.changes[u][1],
                         queue=actual[u][0]-actual[j,'queue'][1],
                         actual_low_minutes=env.low[j], **risk))
    return dict(minutes=rows, nodes=tasks, edges=links, jobs=jobs, snapshots=snapshots,
                revisions=revisions)


def summary(case, jobs):
    labels = Counter(r['status'] for r in jobs)
    return dict(case=case, jobs=len(jobs), delayed=sum(r['delta'] > 0 for r in jobs),
                delay_min=sum(max(0,r['delta']) for r in jobs),
                earlier=sum(r['delta'] < 0 for r in jobs),
                late=sum(r['late'] for r in jobs),
                new_late=sum(r['late'] and r['base_finish'] <= r['due'] for r in jobs),
                negative=sum(r['margin'] is not None and r['margin'] < 0 for r in jobs),
                **{s: labels[s] for s in ('risk','infeasible','unknown','boundary','reserve')},
                low_minutes=sum(r['actual_low_minutes'] for r in jobs))


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    tables = {}
    totals = []
    for case in P['cases']:
        jobs = []
        for seed in P['seeds']:
            data = trial(seed, case)
            require(data == trial(seed, case), (case, seed, 'replay'))
            for name, records in data.items():
                tables.setdefault(name, []).extend(dict(case=case, seed=seed, **r) for r in records)
            jobs.extend(data['jobs'])
        totals.append(summary(case, jobs))
    tables['summary'] = totals
    for name, records in tables.items():
        save(out/(name+'.csv'), records)
    hashes = ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n'
                     for p in sorted(out.iterdir()))
    (out/'SHA256SUMS').write_bytes(hashes.encode())
    print({k:len(v) for k,v in tables.items()})


if __name__ == '__main__':
    main(Path(sys.argv[1]))
