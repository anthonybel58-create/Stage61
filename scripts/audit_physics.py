"""Check the exported ledger independently of simulator state, then summarize."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import sys
from math import isclose


def require(ok, key):
    if not ok:
        raise ValueError(f'Invalid physical ledger: {key}')


def near(x, y):
    require(isclose(x, y, abs_tol=1e-7, rel_tol=1e-11), (x, y))


def audit(folder):
    def rows(name):
        with (folder/name).open(encoding='utf8', newline='') as f:
            return list(csv.DictReader(f))

    manifest = json.loads((folder/'manifest.json').read_text())
    cfg = manifest['config']
    expected = {(str(s), name) for s in manifest['seeds'] for name in manifest['outages']}
    n = cfg['ships']
    records = defaultdict(list)
    jobs = defaultdict(list)
    for table, filename in [(records, 'minutes.csv'), (jobs, 'batches.csv')]:
        for r in rows(filename):
            table[r['seed'], r['scenario']].append(r)
        require(set(table) == expected, filename)
    episodes = rows('episodes.csv')
    require(len(episodes) == len(expected) == len({(r['seed'], r['scenario']) for r in episodes}),
            'episode keys')
    summaries = []
    for e in episodes:
        key = e['seed'], e['scenario']
        stock = [float(manifest['backup_mg_per_ship'] if key[1] == 'backup'
                       else cfg['reserve_mg'])] * n
        do = [cfg['initial_do']] * n
        mass = [0.] * n
        delivered, loaded, low = defaultdict(float), defaultdict(float), defaultdict(int)
        trace = records[key]
        require(len(trace) == n * manifest['horizon'], key)
        require(len(jobs[key]) == len({b['job'] for b in jobs[key]}) == 8, key)
        roles = set()
        for pos, r in enumerate(trace):
            i = pos % n
            if not i:
                roles.clear()
            require((int(r['t']), int(r['ship'])) == divmod(pos, n), key)
            if r['phase'] in ('load', 'unload'):
                require(r['phase'] not in roles, key)
                roles.add(r['phase'])
            before, after = float(r['do_start']), float(r['do_end'])
            near(before, do[i])
            draw = float(r['draw'])
            require(0 <= draw <= min(stock[i], cfg['limit_mg_min']) + 1e-9, key)
            stock[i] -= draw
            near(stock[i], float(r['stock']))
            near((after-before)*cfg['water_l'], float(r['air']) +
                 draw*cfg['efficiency'] - float(r['used']))
            do[i] = after
            kg, j = float(r['kg']), r['job']
            if kg > mass[i]:
                require(r['phase'] == 'load', key)
                loaded[j] += kg - mass[i]
            if kg < mass[i]:
                require(r['phase'] == 'unload', key)
                delivered[j] += mass[i] - kg
            if kg + mass[i] and min(before, after) < cfg['threshold']:
                low[j] += 1
            mass[i] = kg
        for batch in jobs[key]:
            j = batch['job']
            near(loaded[j] + float(batch['source']), float(batch['kg']))
            near(delivered[j], float(batch['received']))
            near(low[j], int(batch['low']))
        near(sum(loaded.values()), sum(delivered.values()) + sum(mass))
        near(sum(delivered.values()), float(e['received_kg']))
        near(sum(low.values()), int(e['low_minutes']))
        near(sum(stock), float(e['remaining_mg']))
        near(sum(float(r['draw']) for r in trace), float(e['draw_mg']))
    for name in manifest['outages']:
        subset = [r for r in episodes if r['scenario'] == name]
        sums = {k: round(sum(float(r[k]) for r in subset), 6)
                for k in ('completed', 'received_kg', 'safe_timely_kg', 'low_batches',
                          'low_minutes', 'draw_mg', 'unmet_mg')}
        values = [float(r['min_do']) for r in subset if r['min_do']]
        summaries.append(dict(scenario=name, runs=len(subset), **sums,
                              min_do=round(min(values), 6) if values else None))
    with (folder/'summary.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(summaries)
    files = sorted([*folder.glob('*.csv'), folder/'manifest.json'])
    checks = ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in files)
    (folder/'SHA256SUMS').write_bytes(checks.encode())
    print(len(episodes), 'episodes passed ledger audit')


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
