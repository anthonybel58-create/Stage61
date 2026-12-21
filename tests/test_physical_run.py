import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copytree
from scripts.audit_physics import audit
from scripts.physical import simulate, Equipment, SCENARIOS


class RunTests(unittest.TestCase):
    def test_replay(self):
        cfg = Equipment.load()
        for name in SCENARIOS:
            a = simulate(cfg, 6101, name)
            self.assertEqual(a, simulate(cfg, 6101, name))
            if name != 'backup':
                self.assertEqual(a[0]['draw_mg'], 0)
            self.assertEqual(a[0]['completed'], 8)

    def test_same_physical_inputs(self):
        cfg = Equipment.load()
        a, b = (simulate(cfg, 6102, name) for name in ('combined', 'backup'))
        self.assertGreater(b[0]['draw_mg'], 0)
        self.assertEqual(b[0]['draw_mg'] + b[0]['remaining_mg'], 6000)
        for r, s in zip(a[2], b[2], strict=True):
            for key in ('job', 'phase', 'kg', 'pump', 'stopped'):
                self.assertEqual(r[key], s[key])
            self.assertGreaterEqual(s['do_end'] + 1e-10, r['do_end'])

    def test_audit_detects_tampering(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'sample'
            copytree(Path(__file__).resolve().parents[1] / 'reports/physics/data', folder)
            p = folder / 'minutes.csv'
            lines = p.read_text().splitlines()
            head = lines[0].split(',')
            row = lines[1].split(',')
            row[head.index('stock')] = '-1'
            lines[1] = ','.join(row)
            p.write_text('\n'.join(lines))
            with self.assertRaises(ValueError):
                audit(folder)
