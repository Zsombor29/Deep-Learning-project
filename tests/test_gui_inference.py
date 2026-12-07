from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gui_inference import infer_generator_defaults, make_prediction, load_validation_selected_models, resolve_prediction_split  # noqa: E402


class GuiInferenceTests(unittest.TestCase):
    def test_default_uses_validation_selected_models_only(self):
        selected = load_validation_selected_models(ROOT, "unseen_condition")
        self.assertEqual(set(selected), {"CyclesFound", "RemovedEdges", "ReducedValue", "Reduction_Percent"})
        result = make_prediction(
            ROOT,
            family="ER",
            vertices=1500,
            edges=1500,
            m_value=1,
            full_amount=82500,
            split_strategy="unseen_condition",
        )
        self.assertEqual(len(result), 4)
        actual = dict(zip(result["target"], result["Modell"]))
        for target in ["CyclesFound", "RemovedEdges", "Reduction_Percent"]:
            self.assertEqual(actual[target], selected[target])
        self.assertEqual(actual["ReducedValue"], "Származtatott")
        pct = float(result.loc[result.target == "Reduction_Percent", "Becslés"].iloc[0])
        value = float(result.loc[result.target == "ReducedValue", "Becslés"].iloc[0])
        self.assertAlmostEqual(value, 82500 * pct / 100.0, places=6)
        removed = float(result.loc[result.target == "RemovedEdges", "Becslés"].iloc[0])
        self.assertGreater(removed, 0.0)
        self.assertGreater(pct, 0.0)

    def test_generator_defaults_follow_family_and_m(self):
        er_edges, er_mean = infer_generator_defaults(ROOT, "ER", 1000, 1)
        mba_edges, mba_mean = infer_generator_defaults(ROOT, "MBA", 1000, 1)
        self.assertEqual(er_edges, 1000)
        self.assertEqual(mba_edges, 1998)
        self.assertGreater(er_mean, 50.0)
        self.assertLess(er_mean, 60.0)
        self.assertGreater(mba_mean, 50.0)
        self.assertLess(mba_mean, 60.0)

    def test_automatic_split_routes_known_and_new_conditions(self):
        known = resolve_prediction_split(ROOT, "ER", 1000, 1000, 1, 55000)
        unseen = resolve_prediction_split(ROOT, "ER", 1500, 1500, 1, 82500)
        altered_edges = resolve_prediction_split(ROOT, "ER", 1000, 3000, 1, 165000)
        self.assertEqual(known, "random_stratified")
        self.assertEqual(unseen, "unseen_condition")
        self.assertEqual(altered_edges, "unseen_condition")

    def test_saved_models_return_four_bounded_predictions(self):
        result = make_prediction(
            ROOT,
            family="ER",
            vertices=1000,
            edges=1000,
            m_value=1,
            full_amount=55000,
            architectures=["RandomForest", "CompactMLP", "DeepMLP", "CompactMLP_tuned"],
            split_strategy="random_stratified",
        )
        self.assertEqual(set(result["target"].unique()), {
            "CyclesFound", "RemovedEdges", "ReducedValue", "Reduction_Percent"
        })
        self.assertEqual(len(result), 13)
        self.assertTrue((result["Becslés"] >= 0).all())
        removed = result[result["target"] == "RemovedEdges"]["Becslés"]
        reduced = result[result["target"] == "ReducedValue"]["Becslés"]
        percent = result[result["target"] == "Reduction_Percent"]["Becslés"]
        self.assertTrue((removed <= 1000).all())
        self.assertTrue((reduced <= 55000).all())
        self.assertTrue(((percent >= 0) & (percent <= 100)).all())

    def test_inconsistent_generator_parameters_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "V=1000 és M=1.*E≈1000"):
            make_prediction(ROOT, "ER", 1000, 3000, 1, 165000, ["RandomForest"])
        with self.assertRaisesRegex(ValueError, "átlagos élérték"):
            make_prediction(ROOT, "ER", 1000, 1000, 1, 100000, ["RandomForest"])

    def test_invalid_graph_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            make_prediction(ROOT, "ER", 1, 0, 1, 100, ["RandomForest"])
        with self.assertRaises(ValueError):
            make_prediction(ROOT, "ER", 10, 1000, 1, 100, ["RandomForest"])
        with self.assertRaises(ValueError):
            make_prediction(ROOT, "ER", 10, 1, 1, 0, ["RandomForest"])


if __name__ == "__main__":
    unittest.main()
