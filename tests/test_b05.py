import unittest
import numpy as np
from src.b05 import B05Env, stress_end, shortlist
from src.environment import Env
from scripts.simulate import network, torch, act
from configs.stage61 import TEST


class StressTests(unittest.TestCase):
    def test_pause_boundaries(self):
        arrivals = np.array([20, 50, 80, 106, 149])
        np.testing.assert_array_equal(stress_end(arrivals, 3, 0, False),
                                      [95, 100, 107, 109, 150])
        for t in [25, 47]:
            self.assertEqual(stress_end(60, 3, t, False), 63)
            self.assertEqual(stress_end(60, 3, t, True), 100)
        self.assertEqual(stress_end(60, 3, 48, False), 100)

    def test_no_future(self):
        for profile in TEST:
            a = B05Env(995001, profile)
            b = B05Env(995001, profile)
            b.cl[b.last+1:] = ~b.cl[b.last+1:]
            b.o[b.last+1:] = ~b.o[b.last+1:]
            b.p = 'unknown'
            for left, right in zip(a.observe(), b.observe(), strict=True):
                for x, y in zip(left, right):
                    np.testing.assert_array_equal(x, y)

    def test_pool(self):
        e = B05Env(995002, 'normal')
        ids = np.arange(6)
        e.a[ids, 9] = 200
        e.a[ids, 2] = 100
        e.a[0, 9] = 1
        e.a[1, 2] = 0
        keep = shortlist(e, ids)
        self.assertEqual(keep.sum(), 3)
        self.assertFalse(keep[:2].any())
        e.a[ids, 2] = 0
        self.assertEqual(shortlist(e, ids).sum(), 5)
        self.assertEqual(shortlist(e, ids[:0]).size, 0)

    def test_environment_parity(self):
        torch.set_num_threads(1)
        net = network('replan', 29)
        for profile in ('normal', 'repeat', 'large_shift'):
            torch.manual_seed(123)
            a = B05Env(995003, profile)
            b = Env(995003, profile, 'base')
            while not a.terminal:
                obs = a.observe()
                actions, _ = act(net, obs)
                self.assertEqual(a.step(obs, actions), b.step(obs, actions))
                for name in ('ph', 'j', 'end', 'bad', 'done', 'last', 'start', 'deficit'):
                    np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
            self.assertEqual(a.result()['timely_kg'], b.result()['timely_kg'])
