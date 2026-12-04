"""Causal OOD checks, synthetic fixtures, no dataset required."""
import json
import unittest

import numpy as np
import pandas as pd

from src.forecast.ood import (CUMULATIVE, FEATURE_NAMES, INPUT_COLUMNS, OODDetector,
                              describe, evaluate, fit, prefix_descriptors)


def history(temp=25.0, soc=0.6, stress=0.2, n=40):
    efc = np.arange(1, n + 1, dtype=float)
    frame = pd.DataFrame({'EFC': efc, 'duration_hours': np.ones(n),
                          't_mean': np.full(n, temp), 'soc_mean': np.full(n, soc)})
    for col in CUMULATIVE:
        frame[col] = stress * efc
    return frame


class OODTest(unittest.TestCase):
    def setUp(self):
        self.train = {str(i): history(temp=24.0 + i * 0.3) for i in range(6)}
        self.weights = fit(self.train)
        self.model = OODDetector(self.weights)

    def test_features_are_physical(self):
        np.testing.assert_allclose(describe(history()), [25, 0.6, 0.2, 0.2, 0.2, 0.2])
        h = history(n=2)
        h['duration_hours'] = [1, 3]
        h['t_mean'] = [20, 40]
        self.assertAlmostEqual(describe(h)[0], 35)

    def test_in_domain_and_far_out(self):
        self.assertFalse(self.model.classify(history(temp=25))['is_ood'])
        self.assertTrue(self.model.classify(history(temp=55, soc=0.95, stress=20))['is_ood'])

    def test_future_changes_do_not_change_prefix(self):
        full = history(n=40)
        changed = full.copy()
        changed.loc[20:, list(INPUT_COLUMNS)] = 9999
        for i in (0, 8, 19):
            np.testing.assert_allclose(prefix_descriptors(full, [i]), prefix_descriptors(changed, [i]))
            self.assertEqual(self.model.classify(full.iloc[:i+1]), self.model.classify(changed.iloc[:i+1]))
            np.testing.assert_allclose(prefix_descriptors(full, [i])[0], describe(full.iloc[:i+1]))

    def test_private_columns_are_never_used(self):
        h = history()
        augmented = h.assign(soh_pct=0.0, domain_id='secret', cell_id='secret', point_index=999)
        self.assertEqual(self.model.classify(h), self.model.classify(augmented))
        self.assertEqual(fit(self.train), fit({k: v.assign(soh_pct=-99, domain_id='secret') for k,v in self.train.items()}))

    def test_missing_data_flags_control(self):
        h = history()
        h['t_mean'] = np.nan
        for frame in (h, h.iloc[:0]):
            result = self.model.classify(frame)
            self.assertTrue(result['is_ood'])
            self.assertFalse(result['sufficient_history'])
            self.assertIsNone(result['distance'])

    def test_json_roundtrip_and_stateless(self):
        clone = OODDetector(json.loads(json.dumps(self.weights, allow_nan=False)))
        expected = clone.classify(history(n=9))
        self.model.classify(history(temp=90, n=100))
        self.assertEqual(expected, self.model.classify(history(n=9)))

    def test_evaluate_forecast_origins(self):
        frame = history(n=40).assign(domain_id='domain_a')
        row = evaluate(self.model, {'test': frame})[0]
        self.assertEqual(row['origins'], 4)
        self.assertEqual(row['ood_rate'], 0)

    def test_distinct_cell_neighbors(self):
        self.assertEqual(self.weights['n_train_cells'], 6)
        self.assertEqual(self.weights['k'], 3)
        self.assertEqual(tuple(self.weights['feature_names']), FEATURE_NAMES)
        self.assertGreater(self.weights['threshold'], 0)


if __name__ == '__main__':
    unittest.main()
