"""Conditional deadlines, never a certificate of safety."""
from math import ceil
from dataclasses import replace
from .dependency import Activity, timing, blocked
from .tank import Tank


def first_low(cfg, rows):
    return next((r['t'] for r in rows if r['mean_kg'] > 0 and
                 min(r['do_start'], r['do_end']) < cfg.threshold), None)


def pressure(cfg, water_do, stock, kg, ship, start, limit, stops):
    tank = Tank(replace(cfg, initial_do=water_do, reserve_mg=stock))
    for t in range(start, limit):
        before = tank.do
        tank.advance(kg, max(1., cfg.handling_factor), not blocked(stops, 'pump', ship, t))
        if min(before, tank.do) < cfg.threshold:
            return t
    return None


def evaluate(cfg, job, rows, now, stops, limit, buffer):
    result = dict(due=job.due, finish=None, slack=None, conservative=None, first_low=None,
                  deadline=None, remaining=None, margin=None, status='unknown',
                  reason='no_completion', late=None, infeasible=False)
    if job.kg > cfg.max_kg:
        result.update(status='infeasible', reason='capacity', infeasible=True)
        return result
    actual = first_low(cfg, rows)
    result['first_low'] = actual
    if actual is not None:
        result.update(status='infeasible', reason='observed_low' if actual < now
                      else 'projected_low', infeasible=True)
    finished = next((r['t']+1 for r in rows if r['next_phase'] == 'return'), None)
    if finished is None:
        if actual is not None:
            result.update(deadline=actual, remaining=max(0, actual-now))
        return result
    result.update(finish=finished, slack=job.due-finished, late=finished > job.due)
    if finished <= now:
        if actual is None:
            result.update(status='complete', reason='delivered')
        else:
            result.update(deadline=actual, remaining=0)
        return result
    anchor = next(r for r in rows if r['phase'] == 'unload' and r['t'] >= now)
    at, ship = anchor['t'], anchor['ship']
    kg = 2*anchor['mean_kg']-anchor['kg']
    work = ceil(kg/cfg.unload_kg_min)
    _, end = timing(Activity(ship, 'unload', work), at+buffer, stops)
    result['conservative'] = end
    deadline = first_low(cfg, (r for r in rows if r['t'] < at))
    if deadline is None:
        deadline = pressure(cfg, anchor['do_start'], anchor['stock']+anchor['draw'],
                            kg, ship, at, limit, stops)
    if deadline is None:
        if actual is None:
            result.update(reason='censored')
        return result
    margin = deadline-end
    result.update(deadline=deadline, remaining=max(0, deadline-now), margin=margin)
    if actual is None:
        result.update(status='risk' if margin < 0 else 'boundary' if margin == 0 else 'reserve',
                      reason='conditional_stress')
    return result
