import unittest
from graphlib import CycleError
from src.dependency import Activity, solve, descendants, compare
from src.transfer import Outage


class GraphTests(unittest.TestCase):
    def test_diamond(self):
        nodes = {k: Activity(i, 'load' if k == 'a' else 'out', d, r)
                 for i, (k, d, r) in enumerate([('a', 3, 0), ('b', 2, 0),
                                                ('c', 4, 0), ('d', 1, 8), ('e', 7, 0)])}
        edges = [(u, v, 'flow') for u, v in ['ab', 'ac', 'bd', 'cd']]
        ref = solve(nodes, edges)
        self.assertEqual(ref['d'], (8, 9))
        result = solve(nodes, edges, [Outage('load', 1, 5)])
        self.assertEqual(result['d'], (11, 12))
        self.assertEqual(descendants(edges, 'a'), set('bcd'))
        self.assertEqual(result['e'], ref['e'])
        self.assertEqual(compare(result, ref, edges)[1]['c','d','flow'], (1, 1))
        with self.assertRaises(CycleError):
            solve(nodes, edges + [('d','a','flow')])

    def test_pause_and_absorption(self):
        nodes = {0: Activity(0, 'unload', 2), 1: Activity(1, 'unload', 3, 10)}
        edges = [(0, 1, 'unload')]
        self.assertEqual(solve(nodes, edges, [Outage('unload', 0, 6)]),
                         {0: (6, 8), 1: (10, 13)})
        with self.assertRaises(ValueError):
            solve(nodes, [(0, 2, 'ship')])
