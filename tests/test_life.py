import unittest
from dataclasses import replace
from src.life import pressure, evaluate
from src.tank import Equipment
from src.transfer import Outage, Batch


class LifeTests(unittest.TestCase):
    def setUp(self):
        self.c = replace(Equipment.load(), handling_factor=1, unload_kg_min=60)
        self.stop = (Outage('pump', 0, 100),)

    def test_hand(self):
        # 60 kg uses 300 mg/min. 3000 L at 6 mg/L has 3000 mg above threshold.
        self.assertEqual(pressure(self.c, 6, 0, 60, 0, 0, 50, self.stop), 10)
        self.assertEqual(pressure(self.c, 6, 3000, 60, 0, 0, 50, self.stop), 16)
        self.assertIsNone(pressure(self.c, 6, 0, 60, 0, 0, 10, self.stop))
        self.assertIsNone(pressure(self.c, 6, 0, 60, 0, 0, 50, ()))

    def test_signs(self):
        r = dict(t=5, phase='unload', next_phase='return', ship=0, mean_kg=30,
                 kg=0, do_start=6, do_end=5.95, stock=0, draw=0)
        for buf, label in [(8,'reserve'),(9,'boundary'),(10,'risk')]:
            a = evaluate(self.c, Batch(60,0,20), [r], 0, self.stop, 60, buf)
            self.assertEqual((a['deadline'], a['status'], a['margin']), (15, label, 9-buf))
            self.assertFalse(a['late'])
        self.assertTrue(evaluate(self.c, Batch(91,0,20), [], 0, (), 60, 2)['infeasible'])
        a = evaluate(self.c, Batch(60,0,20), [], 0, (), 60, 2)
        self.assertEqual((a['reason'], a['deadline']), ('no_completion', None))
