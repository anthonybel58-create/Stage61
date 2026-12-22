from unittest import TestCase
from scripts.dag_validation import trial, fixture, requests, P
from src.task_analysis import analyze


class TrialTests(TestCase):
    def test_hand_calculation(self):
        data = trial(6201, 'sailing')
        # 78 and 67 kg each need 4 min load, 9 min trip and 3 min unload.
        # Ship 0 loses 11 minutes, so ship 1 unloads first at 17.
        first, second = data['jobs'][:2]
        self.assertEqual((first['base_finish'], first['finish'], first['delta']), (16, 27, 11))
        self.assertEqual((second['base_finish'], second['finish'], second['delta']), (20, 20, 0))

    def test_actual_graph_isolation(self):
        for case in ('isolated', 'absorbed', 'censored', 'compound'):
            data = trial(6201, case)
            if case == 'isolated':
                self.assertEqual([b['delta'] for b in data['jobs']], [1, 0])
            if case == 'absorbed':
                self.assertEqual([b['delta'] for b in data['jobs']], [5,0,0,0,0,0])
            if case == 'compound':
                self.assertEqual(data['jobs'][0]['margin'], -32)

    def test_forecast_does_not_change_dispatch(self):
        for case in P['cases']:
            a = fixture(6202, case)
            b = fixture(6202, case)
            rows = []
            for t in range(150):
                if t % 15 == 0:
                    analyze(a, rows, requests, announced=a.outages)
                request = requests(b)
                left = a.step(request)
                self.assertEqual(left, b.step(request))
                rows.extend(left)
            self.assertEqual(a.metrics(), b.metrics())

    def test_dynamic_incident(self):
        data = trial(6201, 'sailing')
        updates = {s['t']: s['finish'] for s in data['revisions'] if s['job'] == 0}
        self.assertEqual((updates[0], updates[5]), (16, 27))
