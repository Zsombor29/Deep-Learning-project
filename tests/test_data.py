import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from data import load_raw_data, make_model_features, validate_and_clean, FEATURE_COLUMNS


class DatasetPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_raw_data(ROOT / "data" / "raw")
        cls.clean, cls.checks = validate_and_clean(cls.raw)

    def test_expected_row_count_and_models(self):
        self.assertEqual(len(self.clean), 4014)
        self.assertEqual(set(self.clean["Model"].unique()), {"ER", "BA", "MBA"})

    def test_directed_density_definition(self):
        row = self.clean.iloc[0]
        expected = row["Edges"] / (row["Vertices"] * (row["Vertices"] - 1)) * 100
        self.assertAlmostEqual(row["Density_Directed"], expected, places=10)

    def test_reduction_percent_reconciles(self):
        computed = self.clean["ReducedValue"] / self.clean["FullAmount"] * 100
        self.assertLess((computed - self.clean["Reduction_Percent"]).abs().max(), 1e-5)

    def test_feature_matrix_excludes_outputs(self):
        X = make_model_features(self.clean)
        self.assertEqual(list(X.columns), FEATURE_COLUMNS)
        forbidden = {"CyclesFound", "RemovedEdges", "ReducedValue", "Reduction_Percent", "ExecutionTime_ms", "ID"}
        self.assertTrue(forbidden.isdisjoint(X.columns))

    def test_no_logical_invalid_rows(self):
        self.assertTrue((self.clean["Edges"] <= self.clean["Vertices"] * (self.clean["Vertices"] - 1)).all())
        self.assertTrue((self.clean["ReducedValue"] <= self.clean["FullAmount"]).all())
        self.assertTrue((self.clean["RemovedEdges"] <= self.clean["Edges"]).all())


if __name__ == "__main__":
    unittest.main()
