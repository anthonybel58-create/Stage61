from dataclasses import replace
import unittest
from src.transfer import Batch, Outage, Transfer
from src.tank import Equipment
from src.task_analysis import analyze


def dispatch(env):
    ships, jobs = env.available()
    if ships and jobs:
        return ships[0], jobs[0]


class AnalysisTests(unittest.TestCase):
    def test_reorder(self):
        stop = (Outage('sail', 5, 16, 0),)
        e = Transfer(Equipment.load(), [Batch(80, 0, 65)]*4, stop)
        past = []
        for _ in range(5):
            past.extend(e.step(dispatch(e)))
        ref = analyze(e, past, dispatch)
        self.assertIn(((0,'unload'), (1,'unload'), 'unload'), ref.edges)
        updated = analyze(e, past, dispatch, announced=stop, reference=ref)
        self.assertIn(((1,'unload'), (0,'unload'), 'unload'), updated.edges)
        self.assertEqual(e.t, 5)
        self.assertEqual(e.owner, [0, 1, None, None])
        self.assertNotEqual(updated.changes[0,'unload'][1], 0)
        self.assertTrue(all(ref.times[j,'load'] == updated.times[j,'load'] for j in (0, 1)))
        with self.assertRaises(ValueError):
            analyze(e, past[:-1], dispatch)

    def test_all_minutes(self):
        stops = (Outage('pump', 0, 43, 0), Outage('unload', 13, 42))
        e = Transfer(replace(Equipment.load(), reserve_mg=3000), [Batch(80,0,60)]*4, stops)
        past = []
        ref = analyze(e, past, dispatch, announced=stops)
        for _ in range(100):
            past.extend(e.step(dispatch(e)))
            cur = analyze(e, past, dispatch, announced=stops)
            self.assertEqual(cur.times, ref.times)
        self.assertEqual(cur.risk[0]['reason'], 'observed_low')
        self.assertTrue(cur.risk[0]['infeasible'])

    def test_no_future_assumed(self):
        cfg = Equipment.load()
        a = Transfer(cfg, [Batch(75,0,50)], [Outage('pump', 1, 70)])
        b = Transfer(cfg, a.jobs)
        self.assertEqual(analyze(a, [], dispatch), analyze(b, [], dispatch))
        self.assertIsNone(analyze(b, [], dispatch, horizon=5).risk[0]['finish'])
