import unittest
from scripts.acceptance import PLAN, fixture, physical, designs


class DesignTests(unittest.TestCase):
    def test_ties(self):
        for seed in PLAN['seeds']:
            _, _, rows = physical(*fixture(seed, 'tie'))
            arrivals = [(r['t'], r['ship']) for r in rows if r['next_phase'] == 'queue'
                        and r['phase'] == 'out']
            self.assertEqual(arrivals[0][0], arrivals[1][0])
            self.assertEqual(next(r['ship'] for r in rows if r['phase'] == 'unload'), 0)

    def test_one_factor(self):
        self.assertEqual(len(set(designs())), 328)
        for seed, case, f, level in designs():
            c, jobs, stops = fixture(seed, case, f, level)
            ref, old, base_stops = fixture(seed, case)
            self.assertEqual(stops, base_stops)
            changes = [k for k in vars(c) if getattr(c, k) != getattr(ref, k)]
            self.assertEqual(changes, [] if f in ('mass_delta_kg','reference') else [f])
            for x, y in zip(jobs, old, strict=True):
                self.assertEqual(x.kg-y.kg, level if f == 'mass_delta_kg' else 0)
                self.assertEqual((x.release, x.due), (y.release, y.due))

    def test_depleted(self):
        for seed in PLAN['seeds']:
            _, _, rows = physical(*fixture(seed, 'depleted'))
            tank = [r for r in rows if r['ship'] == 0]
            idx = next(i for i, r in enumerate(tank) if r['stock'] == 0)
            self.assertTrue(any(r['used'] > 0 for r in tank[idx+1:]))
            self.assertTrue(all(r['draw'] == 0 for r in tank[idx+1:]))
