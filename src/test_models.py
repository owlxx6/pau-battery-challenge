"""Contract tests, run automatically on EVERY registered model, on synthetic data only."""
import pickle
import unittest

import numpy as np

import src.plugins._example  # noqa: F401  (keeps the example plugin tested)
from src.features import build_dataset
from src.models import MODEL_BUILDERS, make_model
from src.plugins import load_plugins
from src.test_features import WINDOW_S, synthetic_measurements


class ContractOnEveryModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_plugins()
        measurements = synthetic_measurements()
        targets = measurements[["cell_id", "cycle"]].drop_duplicates()
        targets = targets.assign(SoH=1.0 - 0.02 * targets.cycle, RUL=(14 - targets.cycle).astype(float))
        dataset, columns = build_dataset(measurements, targets, ["base"], WINDOW_S)
        cls.features = ["cycle"] + columns["base"]
        cls.train, cls.test = dataset[dataset.cell_id != "C0"], dataset[dataset.cell_id == "C0"]

    def test_fit_predict_explain_pickle(self) -> None:
        for name in MODEL_BUILDERS:
            for target in ("SoH", "RUL"):
                with self.subTest(model=name, target=target):
                    model = make_model(name, target).fit(self.train[self.features], self.train[target].to_numpy(),
                                                         groups=self.train.cell_id.to_numpy())
                    prediction = model.predict(self.test[self.features])
                    self.assertEqual(prediction.shape, (len(self.test),))
                    self.assertTrue(np.isfinite(prediction).all())

                    explanation = model.explain(self.test[self.features])
                    self.assertEqual(list(explanation.columns[:len(self.features)]), self.features)
                    if explanation["method"].iloc[0] != "occlusion":  # exact methods must add up
                        total = explanation[self.features + ["base"]].sum(axis=1).to_numpy()
                        np.testing.assert_allclose(total, prediction, rtol=1e-6, atol=1e-6)

                    restored = pickle.loads(pickle.dumps(model))
                    np.testing.assert_allclose(restored.predict(self.test[self.features]), prediction)


if __name__ == "__main__":
    unittest.main()
