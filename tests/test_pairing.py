import unittest
from scripts.acceptance import PLAN, physical, fixture
from scripts.compare_physics import baseline, check_pair


class PairTests(unittest.TestCase):
    def test_same_tasks_and_times(self):
        for case in PLAN['paired']:
            for seed in PLAN['seeds']:
                args = fixture(seed, case)
                old = baseline(seed, *args)
                new = physical(*args)
                check_pair(old[1], new[1])
                self.assertEqual(len(old[1]), 8)
                self.assertTrue(all(b['start'] is not None for b in old[1]))

    def test_guard(self):
        args = fixture(6111, 'normal')
        batches = physical(*args)[1]
        with self.assertRaises(ValueError):
            check_pair(batches, [dict(b, due=b['due']+1) for b in batches])
        with self.assertRaises(ValueError):
            baseline(6111, *fixture(6111, 'pump'))
