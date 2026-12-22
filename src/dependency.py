"""Event DAG. Time is the left boundary of a one-minute service interval."""
from collections import defaultdict
from dataclasses import dataclass
from graphlib import TopologicalSorter
from math import ceil


@dataclass(frozen=True)
class Activity:
    ship: int
    phase: str
    work: int
    release: int = 0


def blocked(stops, resource, ship, t):
    return any(o.device == resource and o.ship in (None, ship)
               and o.start <= t < o.end for o in stops)


def timing(a, ready, stops):
    device = 'sail' if a.phase in ('out', 'return') else a.phase
    start = ready
    if device in ('load', 'unload'):
        while blocked(stops, device, a.ship, start):
            start += 1
    end = start
    todo = a.work
    while todo:
        if not blocked(stops, device, a.ship, end):
            todo -= 1
        end += 1
    return start, end


def solve(nodes, edges, stops=()):
    parents = {v: set() for v in nodes}
    for u, v, _ in edges:
        if u not in nodes or v not in nodes:
            raise ValueError('missing endpoint')
        parents[v].add(u)
    times = {}
    for v in TopologicalSorter(parents).static_order():
        a = nodes[v]
        ready = max([a.release] + [times[u][1] for u in parents[v]])
        times[v] = timing(a, ready, stops)
    return times


def descendants(edges, source):
    children = defaultdict(set)
    for u, v, _ in edges:
        children[u].add(v)
    pending, seen = [source], {source}
    while pending:
        for v in children[pending.pop()] - seen:
            seen.add(v)
            pending.append(v)
    return seen - {source}


def build(cfg, jobs, rows, earliest=None):
    """Extract service order only. Durations come independently from specifications."""
    earliest = earliest or {}
    nodes, edges, actual = {}, [], {}
    previous, last_ship, last_resource = {}, {}, {}
    sail = ceil(cfg.distance_m/cfg.speed_m_min)
    for r in rows:
        i, j, p, t = r['ship'], r['job'], r['phase'], r['t']
        if p == 'idle':
            continue
        if p == 'return':
            j = previous[i]
        if p == 'queue':
            continue
        v = (j, p)
        if v not in nodes:
            job = jobs[j]
            work = dict(load=ceil(job.kg/cfg.load_kg_min), out=sail,
                        unload=ceil(job.kg/cfg.unload_kg_min), **{'return': sail})
            release = max(job.release, earliest.get(j, 0)) if p == 'load' else 0
            nodes[v] = Activity(i, p, work[p], release)
            actual[v] = (t, None)
            if p == 'load':
                previous[i] = j
                if i in last_ship:
                    edges.append((last_ship[i], v, 'ship'))
                last_ship[i] = (j, 'return')
            else:
                before = {'out': 'load', 'unload': 'queue', 'return': 'unload'}[p]
                edges.append(((j, before), v, 'flow'))
            if p in ('load', 'unload'):
                if p in last_resource:
                    edges.append((last_resource[p], v, p))
                last_resource[p] = v
        if r['next_phase'] != p:
            actual[v] = (actual[v][0], t+1)
            if p == 'out':
                q = (j, 'queue')
                nodes[q] = Activity(i, 'queue', 0)
                edges.append((v, q, 'flow'))
                actual[q] = (t+1, t+1)
    return nodes, edges, actual


def compare(times, reference, edges):
    """Net differences, including earlier finishes caused by resource reordering."""
    changes = {v: (s-reference[v][0], f-reference[v][1])
               for v, (s, f) in times.items() if v in reference}
    gaps = {}
    for u, v, kind in edges:
        if u in reference and v in reference:
            gap = reference[v][0]-reference[u][1]
            if gap >= 0 and u in changes:
                gaps[u, v, kind] = (gap, min(gap, max(0, changes[u][1])))
    return changes, gaps
