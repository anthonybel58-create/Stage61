"""Read-only snapshots. No future event list is copied into the projection."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from .dependency import build, solve, compare
from .life import evaluate
from .transfer import Outage


@dataclass
class Snapshot:
    nodes: dict
    edges: list
    times: dict
    observed: dict
    changes: dict
    gaps: dict
    risk: dict


def analyze(env, history, request, *, announced=(), reference=None, earliest=None,
            horizon=150, limit=180, buffer=2):
    """Call after any physical step, supplying the full trace from t=0.

    request(copy) is an externally supplied deterministic fixture. Only declared
    future outages are assumed. Past outages are retained through the observation.
    """
    now = env.t
    if not (0 <= now <= horizon <= limit and type(buffer) is int and buffer >= 0):
        raise ValueError('invalid analysis window')
    if len(history) != now*env.cfg.ships or any(
            divmod(k, env.cfg.ships) != (r['t'], r['ship']) for k, r in enumerate(history)):
        raise ValueError('history must be contiguous')
    shadow = deepcopy(env)
    shadow.outages = tuple(announced)
    past = tuple(Outage(o.device, o.start, min(o.end, now), o.ship)
                 for o in env.outages if o.start < now)
    future = tuple(Outage(o.device, max(o.start, now), o.end, o.ship)
                   for o in shadow.outages if o.end > now)
    stops = past + future
    rows = list(history)
    while shadow.t < horizon:
        rows.extend(shadow.step(request(shadow)))
    nodes, edges, actual = build(env.cfg, env.jobs, rows, earliest)
    times = solve(nodes, edges, stops)
    # External dispatch holds, including a missed opportunity before now,
    # are not a physical resource constraint. Treat them as explicit releases.
    holds = dict(earliest or {})
    for v, (start, _) in actual.items():
        if v[1] == 'load' and start > times[v][0]:
            holds[v[0]] = start
    if holds != (earliest or {}):
        nodes, edges, actual = build(env.cfg, env.jobs, rows, holds)
        times = solve(nodes, edges, stops)
    for v, (s, f) in actual.items():
        if times[v][0] != s or (f is not None and times[v][1] != f):
            raise ArithmeticError(('service timing', v, times[v], actual[v]))
    base = reference.times if reference is not None else times
    shared = set(reference.edges if reference is not None else edges)
    changes, gaps = compare(times, base, [e for e in edges if e in shared])
    by_job = defaultdict(list)
    for row in rows:
        if row['job'] is not None:
            by_job[row['job']].append(row)
    risk = {j: evaluate(env.cfg, job, by_job[j], now, stops, limit, buffer)
            for j, job in enumerate(env.jobs)}
    return Snapshot(nodes, edges, times, actual, changes, gaps, risk)
