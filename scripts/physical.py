"""Small engineering fixtures. No learned policy or training."""
import argparse
import csv
import hashlib
import json
import random
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from src.tank import Equipment
from src.transfer import Transfer, Batch, Outage

SCENARIOS = {
    'air': (),
    'loading_stop': (Outage('load', 2, 8),),
    'receiver_stop': (Outage('unload', 15, 37),),
    'delay': (Outage('sail', 6, 18, 0),),
    'pump_failure': (Outage('pump', 0, 60, 0),),
    'combined': (Outage('pump', 0, 60, 0), Outage('unload', 15, 37)),
}
SCENARIOS['backup'] = SCENARIOS['combined']
SEEDS = (6101, 6102, 6103, 6104)


def simulate(cfg, seed, name, minutes=150):
    rng = random.Random(seed)
    jobs = [Batch(rng.randint(60, 90), 4*j, 4*j+65) for j in range(8)]
    if name == 'backup':
        cfg = replace(cfg, reserve_mg=3000)
    env = Transfer(cfg, jobs, SCENARIOS[name])
    trace = []
    for _ in range(minutes):
        # Deterministic test fixture, not a change to Stage61 arbitration.
        ships, ready = env.available()
        request = (ships[0], ready[0]) if ships and ready else None
        trace.extend(env.step(request))
    report = dict(seed=seed, scenario=name, **env.metrics(),
                  min_do=min((min(r['do_start'], r['do_end']) for r in trace
                              if r['mean_kg']), default=None),
                  total_kg=sum(b.kg for b in jobs),
                  remaining_mg=sum(s.tank.stock for s in env.ships))
    batches = [dict(seed=seed, scenario=name, job=j, **asdict(b),
                    ship=env.owner[j], completed=env.done[j], low=env.low[j],
                    source=env.source[j], received=env.received[j])
               for j, b in enumerate(jobs)]
    return report, batches, trace


def save(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    cfg = Equipment.load(args.config) if args.config else Equipment.load()
    if cfg.reserve_mg:
        parser.error('reference suite requires reserve_mg=0, backup overrides it')
    out = args.out or Path('runs') / datetime.now().strftime('physical-%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(config=asdict(cfg), seeds=SEEDS, horizon=150, backup_mg_per_ship=3000,
                    outages={key: [asdict(o) for o in values] for key, values in SCENARIOS.items()})
    (out/'manifest.json').write_bytes((json.dumps(manifest, indent=2)+'\n').encode())
    summary, jobs, hashes, samples = [], [], [], []
    for seed in SEEDS:
        for name in SCENARIOS:
            result = simulate(cfg, seed, name)
            if result != simulate(cfg, seed, name):
                raise RuntimeError('replay mismatch')
            report, batches, trace = result
            summary.append(report)
            jobs.extend(batches)
            raw = json.dumps(trace, sort_keys=True, allow_nan=False).encode()
            hashes.append(dict(seed=seed, scenario=name, rows=len(trace),
                               sha256=hashlib.sha256(raw).hexdigest()))
            samples.extend(dict(seed=seed, scenario=name, **r) for r in trace)
    save(out/'episodes.csv', summary)
    save(out/'batches.csv', jobs)
    save(out/'replay.csv', hashes)
    save(out/'minutes.csv', samples)
    print(out, len(summary), sum(x['rows'] for x in hashes), 'matched')


if __name__ == '__main__':
    main()
