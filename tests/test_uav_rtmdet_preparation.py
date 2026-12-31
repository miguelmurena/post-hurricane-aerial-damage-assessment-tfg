"""Safety and population checks using metadata only; no model execution."""
import copy
import csv
import unittest

from uavdamage.experiments.rtmdet import prepare_uav_rtmdet_five_orthomosaics as prep


class RTMDetPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = prep.read_json(prep.ROOT / prep.CONFIG)
        cls.populations = []
        for spec in cls.config["folds"]:
            with (prep.ROOT / spec["manifest"]).open(newline="") as handle:
                cls.populations.append(list(csv.DictReader(handle)))

    def test_global_reference_reproduces_class_counts_and_includes_all_targets(self):
        metrics = prep.read_json(prep.ROOT / self.config["reference_metrics"])
        result = prep.audit_reference(metrics, self.config)
        self.assertEqual(result["target_count"], 3242)
        self.assertAlmostEqual(result["macro_f1"], .42357982120034654)
        self.assertNotAlmostEqual(result["macro_f1"], result["equal_source_macro_f1"])
        metrics["pooled"]["class_metrics"]["destroyed"]["true_positive"] += 1
        with self.assertRaisesRegex(RuntimeError, "class counts"):
            prep.audit_reference(metrics, self.config)

    def test_kennedy_score_cannot_replace_global_reference(self):
        config = copy.deepcopy(self.config)
        config["comparison"]["reference_macro_f1"] = .296081
        with self.assertRaisesRegex(RuntimeError, "global YOLO"):
            prep.check_scope(config)

    def test_all_five_folds_are_required(self):
        with self.assertRaisesRegex(RuntimeError, "five distinct"):
            prep.audit_folds(self.config, self.populations[:1])

    def test_each_building_is_held_out_once(self):
        result = prep.audit_folds(self.config, self.populations)
        self.assertEqual(result["population"], 3242)
        self.assertTrue(result["each_building_evaluated_once"])
        self.assertIn("flight_group", result["unavailable_or_incomplete_groups"])

    def test_duplicate_group_cannot_cross_train_and_validation(self):
        rows = copy.deepcopy(self.populations)
        train = next(r for r in rows[0] if r["future_split"] == "TRAIN")
        val = next(r for r in rows[0] if r["future_split"] == "VALIDATION")
        train["perceptual_duplicate_group"] = val["perceptual_duplicate_group"] = "artificial-shared-group"
        with self.assertRaisesRegex(RuntimeError, "Leakage across perceptual_duplicate_group"):
            prep.audit_folds(self.config, rows)

    def test_final_event_is_rejected_before_any_asset_access(self):
        rows = copy.deepcopy(self.populations)
        rows[0][0]["event"] = "Hurricane Laura"
        with self.assertRaisesRegex(RuntimeError, "final event"):
            prep.audit_folds(self.config, rows)

    def test_execution_permission_does_not_turn_preparation_into_a_launcher(self):
        for key in (
            "installation",
            "download",
            "synthetic_model_check",
            "timing",
            "training",
            "new_inference",
            "final_event",
        ):
            config = copy.deepcopy(self.config)
            config["authorization"][key] = True
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "metadata preparation only"):
                prep.check_scope(config)

    def test_asset_or_output_path_cannot_escape_repository(self):
        with self.assertRaisesRegex(RuntimeError, "escapes repository"):
            prep.local_path(prep.ROOT, "../outside")


if __name__ == "__main__":
    unittest.main()
