import unittest
import json
from pathlib import Path

from uavdamage.experiments.yolo.run_yolov8_uav_overnight_r160 import (
    candidate_config,
    compare_to_r160,
    load_config,
    paste_ready_text,
    summary_for_comparison,
    validate_candidate_config,
    validate_dataset,
)
from uavdamage.experiments.yolo.yolov8_uav_balanced_sampling import (
    expected_exposure,
    realized_schedule,
    sampling_records,
    validate_profile as validate_sampling_profile,
)
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import (
    a05_parameters,
    validate_profile as validate_transform_profile,
)


class OvernightR160Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()

    def test_exact_three_candidate_order(self):
        self.assertEqual(
            self.config["run_order"],
            [
                "Y8-UAV-A06-BALANCED-R160",
                "Y8-UAV-A03-CROP90-R160",
                "Y8-UAV-A05-SHADOW10-25-R160",
            ],
        )
        self.assertFalse(self.config["training"]["cost_gate_enforced"])
        self.assertTrue(
            self.config["authorization"]["owner_overrode_240_minute_stop"]
        )

    def test_r160_dataset_remains_frozen(self):
        rows, audit = validate_dataset(self.config)
        self.assertEqual(len(rows), 3242)
        self.assertEqual(audit["counts"], {"TRAIN": 2270, "VALIDATION": 972})
        self.assertEqual(audit["final_event_references"], 0)

    def test_profiles_are_exact_and_train_only(self):
        balanced = validate_sampling_profile(
            self.config["candidates"]["Y8-UAV-A06-BALANCED-R160"]["profile"]
        )
        crop = validate_transform_profile(
            self.config["candidates"]["Y8-UAV-A03-CROP90-R160"]["profile"]
        )
        shadow = validate_transform_profile(
            self.config["candidates"]["Y8-UAV-A05-SHADOW10-25-R160"]["profile"]
        )
        self.assertTrue(balanced["train_only"])
        self.assertEqual(crop["render_size"], 160)
        self.assertEqual(shadow["gaussian_radius_px_uniform"], [10 / 3, 20 / 3])
        self.assertTrue(all(profile["validation_augmentation"] == "none" for profile in (balanced, crop, shadow)))

    def test_balanced_sampling_is_tempered_and_deterministic(self):
        profile = self.config["candidates"]["Y8-UAV-A06-BALANCED-R160"]["profile"]
        rows, weights = sampling_records(profile)
        self.assertEqual(len(rows), 2270)
        self.assertEqual(len(weights), 2270)
        exposure = expected_exposure(profile)
        self.assertGreater(exposure["class"]["major damage"], 322 / 2270)
        self.assertGreater(exposure["class"]["destroyed"], 207 / 2270)
        first = realized_schedule(profile, 2)
        second = realized_schedule(profile, 2)
        self.assertEqual(first, second)
        self.assertEqual(first["total_draws"], 4540)

    def test_a05_draws_are_order_independent(self):
        profile = self.config["candidates"]["Y8-UAV-A05-SHADOW10-25-R160"]["profile"]
        sample_id = "0" * 64
        self.assertEqual(
            a05_parameters(profile, sample_id, 3),
            a05_parameters(profile, sample_id, 3),
        )

    def test_timing_and_scientific_configs_are_independent(self):
        for candidate_id in self.config["run_order"]:
            timing = candidate_config(self.config, candidate_id, "timing")
            science = candidate_config(self.config, candidate_id, "scientific")
            validate_candidate_config(self.config, candidate_id, "timing", timing)
            validate_candidate_config(self.config, candidate_id, "scientific", science)
            self.assertEqual(timing["training"]["epochs"], 1)
            self.assertEqual(science["training"]["epochs"], 30)
            self.assertTrue(timing["phase11_candidate"]["model_metrics_prohibited"])
            self.assertFalse(science["phase11_candidate"]["model_metrics_prohibited"])
            self.assertTrue(all(value == 0.0 for value in science["training"]["augmentation"].values()))

    def test_complete_comparison_payload_against_r160(self):
        control_path = Path(self.config["control"]["summary"])
        control = json.loads(control_path.read_text(encoding="utf-8"))
        comparison = compare_to_r160(
            self.config, "Y8-UAV-A06-BALANCED-R160", control
        )
        self.assertEqual(comparison["equal_source_macro_f1"]["delta"], 0.0)
        self.assertEqual(comparison["pooled_weighted_f1"]["delta"], 0.0)
        self.assertEqual(comparison["pooled_balanced_accuracy"]["delta"], 0.0)
        self.assertEqual(comparison["segmentation"]["ignore_aware_dice"]["delta"], 0.0)
        self.assertEqual(comparison["calibration"]["expected_calibration_error"]["delta"], 0.0)
        self.assertEqual(len(comparison["class_metrics"]), 4)
        self.assertEqual(len(comparison["source_macro_f1"]), 5)
        self.assertEqual(len(comparison["confusion_matrix"]["candidate"]), 4)

    def test_full_evaluation_schema_is_sanitized_before_comparison(self):
        sanitized = json.loads(
            Path(self.config["control"]["summary"]).read_text(encoding="utf-8")
        )
        full_schema = {"metrics": {"pooled": "internal"}}
        self.assertIs(
            summary_for_comparison(full_schema, lambda _: sanitized), sanitized
        )
        self.assertIs(
            summary_for_comparison(sanitized, lambda _: self.fail("unexpected sanitizer")),
            sanitized,
        )

    def test_paste_ready_summary_contains_all_candidates(self):
        result = {
            "status": "PASS_OVERNIGHT_SEQUENCE_COMPLETE",
            "results": [],
        }
        comparison = {
            "scientific_decision": "NEEDS FULL DATA — INCONCLUSIVE",
            "selected_checkpoint": {"epoch": 3, "confidence_threshold": 0.5},
            "equal_source_macro_f1": {"candidate": 0.5, "control": 0.4, "delta": 0.1},
            "pooled_macro_f1": {"candidate": 0.5, "control": 0.4},
            "pooled_weighted_f1": {"candidate": 0.5, "control": 0.4, "delta": 0.1},
            "pooled_balanced_accuracy": {"candidate": 0.5, "control": 0.4, "delta": 0.1},
            "major_recall": {"candidate": 0.5, "control": 0.4, "drop": -0.1},
            "destroyed_recall": {"candidate": 0.5, "control": 0.4, "drop": -0.1},
            "dangerous_false_negative_count": {"candidate": 10, "control": 12},
            "class_metrics": {
                label: {
                    metric: {"candidate": 0.5, "control": 0.4, "delta": 0.1}
                    for metric in ("precision", "recall", "f1")
                }
                for label in ("no damage", "minor damage", "major damage", "destroyed")
            },
            "source_macro_f1": {
                "source.tif": {"candidate": 0.5, "control": 0.4, "delta": 0.1}
            },
            "segmentation": {
                metric: {"candidate": 0.5, "control": 0.4, "delta": 0.1}
                for metric in (
                    "ignore_aware_dice",
                    "ignore_aware_foreground_mean_iou",
                    "ignore_aware_mask_map50_95",
                    "building_coverage",
                    "missed_building_rate",
                )
            },
            "calibration": {
                "expected_calibration_error": {
                    "candidate": 0.2,
                    "control": 0.3,
                    "delta": -0.1,
                }
            },
            "confusion_matrix": {
                "columns": ["no damage", "minor damage", "major damage", "destroyed", "missed"],
                "rows": ["no damage", "minor damage", "major damage", "destroyed"],
                "candidate": [[1, 0, 0, 0, 0]] * 4,
            },
            "severe_class_guardrail_failed": False,
        }
        for candidate_id in self.config["run_order"]:
            result["results"].append(
                {
                    "candidate_id": candidate_id,
                    "timing": {"projected_30_epoch_minutes": 300.0},
                    "comparison": comparison,
                }
            )
        text = paste_ready_text(result)
        for candidate_id in self.config["run_order"]:
            self.assertIn(candidate_id, text)
        self.assertIn("300.00 min", text)


if __name__ == "__main__":
    unittest.main()
