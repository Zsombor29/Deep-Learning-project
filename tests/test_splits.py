import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import load_raw_data, validate_and_clean
from experiment import make_splits, enforce_physical_bounds


class SplitAndBoundsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = load_raw_data(ROOT / "data" / "raw")
        cls.data, _ = validate_and_clean(raw)

    def test_unseen_condition_split_has_no_group_overlap(self):
        train, val, test = make_splits(self.data, "unseen_condition")
        groups = self.data["Generation_Condition"].to_numpy()
        train_g, val_g, test_g = set(groups[train]), set(groups[val]), set(groups[test])
        self.assertFalse(train_g & val_g)
        self.assertFalse(train_g & test_g)
        self.assertFalse(val_g & test_g)

    def test_random_split_preserves_each_graph_family(self):
        train, val, test = make_splits(self.data, "random_stratified")
        expected = {"ER", "BA", "MBA"}
        for idx in [train, val, test]:
            self.assertEqual(set(self.data.iloc[idx]["Model"].unique()), expected)

    def test_cli_plot_backend_is_noninteractive(self):
        import matplotlib
        import sys
        self.assertEqual(matplotlib.get_backend().lower(), "agg")
        self.assertNotIn("tkinter", sys.modules)

    def test_physical_output_bounds(self):
        rows = pd.DataFrame({"Edges": [10, 20], "FullAmount": [100, 200]})
        self.assertTrue(np.allclose(enforce_physical_bounds(np.array([15, 5]), "RemovedEdges", rows), [10, 5]))
        self.assertTrue(np.allclose(enforce_physical_bounds(np.array([150, 50]), "ReducedValue", rows), [100, 50]))
        self.assertTrue(np.allclose(enforce_physical_bounds(np.array([-5, 120]), "Reduction_Percent", rows), [0, 100]))


if __name__ == "__main__":
    unittest.main()
