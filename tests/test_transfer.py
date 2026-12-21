import unittest
from dataclasses import replace
from src.transfer import Batch, Outage, Transfer
from src.tank import Equipment


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.c = replace(Equipment.load(), distance_m=110, speed_m_min=100)

    def test_clock(self):
        e = Transfer(self.c, [Batch(40, 0, 6)])
        rows = [e.step((0, 0) if i == 0 else None)[0] for i in range(8)]
        self.assertEqual([r['phase'] for r in rows],
                         ['load', 'load', 'out', 'out', 'unload', 'unload', 'return', 'return'])
        self.assertEqual(rows[3]['next_phase'], 'queue')
        self.assertEqual(e.done, [6])
        self.assertEqual(e.metrics()['safe_timely_kg'], 40)
        self.assertEqual(e.ships[0].phase, 'idle')
        self.assertEqual([r['mean_kg'] for r in rows], [10, 30, 40, 40, 25, 5, 0, 0])

    def test_reject(self):
        e = Transfer(self.c, [Batch(90, 1, 20), Batch(91, 0, 10), Batch(10, 0, 5)])
        for r in [(0, 0), (0, 1), (-1, 2)]:
            with self.assertRaises(ValueError):
                e.step(r)
        self.assertEqual(e.t, 0)
        e.step()
        e.step((0, 0))
        with self.assertRaises(ValueError):
            e.step((1, 2))
        for _ in range(4):
            e.step()
        with self.assertRaises(ValueError):
            e.step((1, 0))
        self.assertEqual(e.ships[0].kg, 90)

    def test_queue_and_pause(self):
        e = Transfer(self.c, [Batch(20, 0, 5)] * 2,
                     [Outage('unload', 3, 6), Outage('sail', 1, 2, 0)])
        e.step((0, 0))
        e.step((1, 1))
        for _ in range(4):
            e.step()
        self.assertEqual([s.arrival for s in e.ships], [4, 4])
        self.assertEqual(e.done, [None, None])
        e.step()
        e.step()
        self.assertEqual(e.done, [7, 8])
        self.assertEqual(e.metrics()['safe_timely_kg'], 0)

    def test_interrupted_work(self):
        e = Transfer(self.c, [Batch(40, 0, 10)], [Outage('load', 1, 3), Outage('unload', 7, 9)])
        e.step((0, 0))
        for _ in range(2):
            e.step()
            self.assertEqual(e.source, [20])
        for _ in range(6):
            e.step()
        self.assertEqual(e.received, [30])
        self.assertEqual(e.done, [None])
        self.assertEqual(e.ships[0].kg, 10)
        self.assertEqual(e.metrics()['safe_timely_kg'], 0)
        e.step()
        self.assertEqual(e.done, [10])

    def test_conservation_guard(self):
        e = Transfer(self.c, [Batch(20, 0, 5)])
        e.source[0] -= 1
        with self.assertRaises(ArithmeticError):
            e.check()

    def test_second_voyage(self):
        cfg = replace(self.c, initial_do=4, reserve_mg=600)
        e = Transfer(cfg, [Batch(20, 0, 15)] * 2, [Outage('pump', 0, 20, 0)])
        e.step((0, 0))
        for _ in range(5):
            e.step()
        self.assertEqual(e.ships[0].tank.stock, 0)
        previous = e.ships[0].tank.do
        row = e.step((0, 1))[0]
        self.assertEqual(row['do_start'], previous)
        self.assertEqual(row['draw'], 0)
        self.assertEqual(e.ships[1].tank.stock, 600)
        self.assertEqual(e.low, [4, 1])

    def test_inputs(self):
        for invalid in [lambda: Batch(-1, 0, 1), lambda: Batch(2, 3, 1),
                        lambda: Outage('pump', 1, 1), lambda: Outage('load', 1, 2, 0),
                        lambda: Transfer(self.c, [], [Outage('sail', 1, 2, 2)])]:
            with self.assertRaises(ValueError):
                invalid()

    def test_do_boundary(self):
        e = Transfer(replace(self.c, initial_do=5, demand_mg_kg_h=0, kla_min=0),
                     [Batch(20, 0, 1)])
        e.step((0, 0))
        self.assertEqual(e.low, [0])

    def test_fractional_rate(self):
        cfg = replace(self.c, load_kg_min=.1, unload_kg_min=.1)
        e = Transfer(cfg, [Batch(1, 0, 22)])
        for n in range(22):
            e.step((0, 0) if not n else None)
        self.assertEqual(e.done, [22])
