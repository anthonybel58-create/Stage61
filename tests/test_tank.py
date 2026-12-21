import unittest
from math import exp
from dataclasses import replace
from src.tank import Tank, Equipment


class TankTests(unittest.TestCase):
    def setUp(self):
        self.c = Equipment.load()

    def test_equipment(self):
        self.assertEqual(self.c.max_kg, 90)
        for changes in [dict(water_l=0), dict(efficiency=1.1), dict(air_lpm=121),
                        dict(ships=1.5), dict(reserve_mg=-1), dict(kla_min=float('nan'))]:
            with self.assertRaises(ValueError):
                replace(self.c, **changes)

    def test_empty_reaeration(self):
        t = Tank(self.c)
        for _ in range(10):
            t.advance(0, 1)
        self.assertAlmostEqual(t.do, 8 - exp(-.45))
        self.assertEqual(t.draw, 0)

    def test_pump_out(self):
        t = Tank(self.c)
        self.assertEqual(t.advance(60, 1.4, False), (0, 0, 420, 0))
        self.assertAlmostEqual(t.do, 6.86)

    def test_finite_reserve(self):
        t = Tank(replace(self.c, initial_do=4, reserve_mg=750))
        for draw in [600, 150, 0]:
            self.assertEqual(t.advance(60, 1, False)[1], draw)
        self.assertEqual(t.stock, 0)
        self.assertEqual(t.water, 12000 + 450 - 900)

    def test_limit_to_trigger(self):
        t = Tank(replace(self.c, initial_do=5.99, reserve_mg=750))
        self.assertAlmostEqual(t.advance(60, 1, False)[1], 50)
        self.assertAlmostEqual(t.do, 5.9)

    def test_anoxia(self):
        t = Tank(replace(self.c, initial_do=0))
        self.assertEqual(t.advance(60, 1, False), (0, 0, 0, 300))
        self.assertEqual(t.water, 0)
