import unittest
from scripts.acceptance import physical, fixture
from scripts.validate_physics import audit


class LedgerTests(unittest.TestCase):
    def test_corruption(self):
        c, jobs, outages = fixture(6111, 'combined_backup')
        a, b, rows = physical(c, jobs, outages)
        self.assertLess(audit(c, jobs, a, b, rows)['oxygen_error'], 1e-7)
        for field in ('stock', 'kg', 'do_end', 'draw', 'used'):
            trace = [dict(rows[0]), *rows[1:]]
            trace[0][field] += 1
            with self.assertRaises(ValueError):
                audit(c, jobs, a, b, trace)

    def test_pause_recovery(self):
        for case, phase, start, end in [('load_pause','load',2,8), ('unload_pause','unload',14,26)]:
            _, _, trace = physical(*fixture(6111, case))
            rows = trace[::2]
            for t in range(start, end):
                self.assertEqual(rows[t]['phase'], phase)
                self.assertTrue(rows[t]['stopped'])
                self.assertEqual(rows[t]['kg'], rows[t-1]['kg'])
            self.assertFalse(rows[end]['stopped'])
            self.assertNotEqual(rows[end]['kg'], rows[end-1]['kg'])
