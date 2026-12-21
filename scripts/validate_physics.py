"""Run, replay, audit and archive all validation trials with deterministic output."""
from pathlib import Path
from collections import defaultdict
from dataclasses import asdict
from statistics import mean
from math import isclose, exp
import csv
import gzip
import hashlib
import io
import json
import sys
from scripts.acceptance import designs, fixture, physical, PLAN
from scripts.compare_physics import baseline, check_pair
from scripts.physical import save


def audit(cfg, jobs, report, batches, trace):
    water = [cfg.initial_do]*cfg.ships
    stock = [cfg.reserve_mg]*cfg.ships
    cargo = [0.]*cfg.ships
    source = [b.kg for b in jobs]
    received = [0.]*len(jobs)
    maxima = dict(oxygen_error=0., mass_error=0., stock_error=0.)
    if len(trace) != cfg.ships*PLAN['minutes']:
        raise ValueError('truncated trace')
    for pos, r in enumerate(trace):
        t, i = divmod(pos, cfg.ships)
        if not i:
            roles, active = set(), set()
        j, p, kg = r['job'], r['phase'], r['kg']
        if ((t, i) != (r['t'], r['ship']) or (p in ('load', 'unload') and p in roles)
                or (j is not None and (j in active or batches[j]['ship'] != i))
                or not 0 <= kg <= cfg.max_kg or r['stock'] < 0 or r['do_end'] < 0
                or (not r['pump'] and r['air'] != 0) or (r['stopped'] and kg != cargo[i])):
            raise ValueError((t, i, p, j))
        roles.add(p)
        active.add(j)
        target = cargo[i]
        if not r['stopped']:
            if p == 'load':
                target += min(source[j], cfg.load_kg_min)
            if p == 'unload':
                target = max(0., target-cfg.unload_kg_min)
        mean_kg = (cargo[i]+target)/2
        k = cfg.kla_min*cfg.air_lpm/cfg.max_air_lpm if r['pump'] else 0.
        air = cfg.water_l*(cfg.saturation-water[i])*(1-exp(-k))
        need = max(0., (cfg.trigger-water[i])*cfg.water_l-air)
        draw = min(stock[i], cfg.limit_mg_min, need/cfg.efficiency) if mean_kg else 0.
        factor = 1.
        if not r['stopped']:
            if p in ('load', 'unload'):
                factor = cfg.handling_factor
            elif p == 'out':
                factor = cfg.travel_factor
        demand = cfg.demand_mg_kg_h/60*factor*mean_kg
        expected = [(target, kg), (mean_kg, r['mean_kg']), (water[i], r['do_start']),
                    (air, r['air']), (draw, r['draw']), (demand, r['used']+r['unmet'])]
        if any(not isclose(a, b, abs_tol=1e-7, rel_tol=1e-11) for a, b in expected):
            raise ValueError((t, i, expected))
        if kg != cargo[i]:
            if p == 'load':
                source[j] -= kg-cargo[i]
            elif p == 'unload':
                received[j] += cargo[i]-kg
            else:
                raise ValueError('invalid mass movement')
        cargo[i] = kg
        if j is not None:
            maxima['mass_error'] = max(maxima['mass_error'],
                                       abs(source[j]+kg+received[j]-jobs[j].kg))
        delta = (r['do_end']-water[i])*cfg.water_l
        maxima['oxygen_error'] = max(maxima['oxygen_error'],
                                     abs(delta-r['air']-cfg.efficiency*r['draw']+r['used']))
        water[i] = r['do_end']
        stock[i] -= r['draw']
        maxima['stock_error'] = max(maxima['stock_error'], abs(stock[i]-r['stock']))
    if (max(maxima.values()) > 1e-7 or not isclose(sum(stock), report['remaining'])
            or any(not isclose(b['received'], received[j]) for j, b in enumerate(batches))):
        raise ValueError(maxima)
    return maxima


def aggregate(episodes):
    groups = defaultdict(list)
    keys = ['model', 'case', 'factor', 'level']
    for e in episodes:
        groups[tuple(e[k] for k in keys)].append(e)
    for key, group in groups.items():
        row = dict(zip(keys, key))
        row['runs'] = len(group)
        for k in ('total', 'completed', 'safe_kg', 'timely_kg', 'low_batches', 'low_minutes',
                  'area', 'native_low', 'native_timely'):
            row[k] = round(sum(x[k] for x in group), 6)
        for k in ('safe_pct', 'timely_pct', 'peak', 'min_do'):
            row[k] = round(mean(x[k] for x in group), 6)
        row['worst_do'] = min(x['min_do'] for x in group)
        yield row


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    episodes, batches, pairs, ledger, settings = [], [], [], [], []
    cols = 'run t ship job phase next_phase stopped pump kg density distance do_start do_end air draw stock used unmet mean_kg'.split()
    with (out/'minutes.csv.gz').open('wb') as raw, gzip.GzipFile(
            filename='', fileobj=raw, mode='wb', mtime=0, compresslevel=6) as gz, io.TextIOWrapper(
                gz, encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        writer.writeheader()

        def record(model, result):
            idx = len(episodes)
            report, jobs, rows = result
            episodes.append(dict(run=idx, model=model, seed=seed, case=case,
                                 factor=factor, level=level, **report))
            for b in jobs:
                batches.append(dict(run=idx, **b))
            writer.writerows(dict(run=idx, **r) for r in rows)
            return idx

        for seed, case, factor, level in designs():
            args = fixture(seed, case, factor, level)
            new = physical(*args)
            if new != physical(*args):
                raise ValueError('new replay mismatch')
            idx = record('physical', new)
            cfg, jobs, stops = args
            settings.append(dict(run=idx, config=asdict(cfg), outages=[asdict(o) for o in stops]))
            ledger.append(dict(run=idx, rows=len(new[2]), **audit(cfg, jobs, *new)))
            if factor == 'reference' and case in PLAN['paired']:
                old = baseline(seed, *args)
                if old != baseline(seed, *args):
                    raise ValueError('baseline replay mismatch')
                check_pair(new[1], old[1])
                other = record('baseline', old)
                pairs.append(dict(new=idx, old=other, seed=seed, case=case, matched=len(jobs),
                                  **{k: new[0][k]-old[0][k] for k in
                                     ('low_minutes', 'area', 'peak', 'safe_pct', 'timely_pct')}))
    for name, data in [('episodes', episodes), ('batches', batches), ('paired', pairs),
                       ('ledger', ledger), ('summary', list(aggregate(episodes)))]:
        save(out/(name+'.csv'), data)
    (out/'inputs.json').write_bytes(json.dumps(dict(plan=PLAN, physical=settings),
                                              sort_keys=True, indent=1).encode())
    sums = ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n'
                   for p in sorted(out.iterdir()))
    (out/'SHA256SUMS').write_bytes(sums.encode())
    print(len(episodes), 'episodes replayed,', len(pairs), 'pairs matched')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
