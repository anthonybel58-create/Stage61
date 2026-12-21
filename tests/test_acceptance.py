"""Physical acceptance criteria independent of the dispatch policy."""
import unittest
import random
from dataclasses import replace
from math import exp
from src.transfer import Batch, Transfer, Outage
from src.tank import Equipment


class Acceptance(unittest.TestCase):
    def test_long_wait_and_pump_recovery(self):
        e = Transfer(Equipment.load(), [Batch(80, 0, 70)],
                     [Outage('unload', 12, 50), Outage('pump', 13, 45, 0)])
        rows = [e.step((0, 0) if t == 0 else None)[0] for t in range(53)]
        for r in rows[13:45]:
            self.assertEqual((r['phase'], r['air'], r['used']), ('queue', 0, 400))
            self.assertAlmostEqual(r['do_start'] - r['do_end'], 400/3000)
        self.assertGreater(rows[45]['air'], 0)
        self.assertEqual(e.done, [53])
        self.assertEqual(rows[49]['phase'], 'queue')

    def test_backup_after_depletion(self):
        c = replace(Equipment.load(), initial_do=4, reserve_mg=900)
        e = Transfer(c, [Batch(80, 0, 60)], [Outage('pump', 0, 10)])
        a = [e.step((0, 0) if t == 0 else None)[0] for t in range(6)]
        self.assertEqual([r['draw'] for r in a], [600, 300, 0, 0, 0, 0])
        self.assertAlmostEqual(a[4]['do_end'], a[4]['do_start'] - 440/3000)
        self.assertEqual(e.ships[1].tank.stock, 900)

    def test_tightest_capacity(self):
        for cfg in (replace(Equipment.load(), water_l=2000),
                    replace(Equipment.load(), capacity_kg=60)):
            e = Transfer(cfg, [Batch(60, 0, 1), Batch(60.001, 0, 2)])
            self.assertEqual(e.available()[1], [0])

    def test_randomized_balance(self):
        for seed in range(20):
            rng = random.Random(seed)
            cfg = replace(Equipment.load(), ships=4, reserve_mg=1700, initial_do=6)
            jobs = [Batch(rng.randint(1, 90), i, i+60) for i in range(20)]
            e = Transfer(cfg, jobs, [Outage('pump', 5, 65), Outage('unload', 16, 50),
                                     Outage('load', 3, 10), Outage('sail', 20, 33, 1)])
            for _ in range(150):
                free, ready = e.available()
                req = (rng.choice(free), rng.choice(ready)) if free and ready else None
                trace = e.step(req)
                for p in ('load', 'unload'):
                    self.assertLessEqual(sum(r['phase'] == p for r in trace), 1)
                for j, job in enumerate(jobs):
                    cargo = [s.kg for s in e.ships if s.job == j]
                    self.assertLessEqual(len(cargo), 1)
                    self.assertAlmostEqual(job.kg, e.source[j]+sum(cargo)+e.received[j])
                for r in trace:
                    k = .045 if r['pump'] else 0
                    predicted = 8 + (r['do_start'] - 8)*exp(-k)
                    predicted += (.6*r['draw'] - r['used'])/3000
                    self.assertAlmostEqual(predicted, r['do_end'])
                    self.assertGreaterEqual(r['stock'], 0)
                    self.assertLessEqual(r['density'], 30)
