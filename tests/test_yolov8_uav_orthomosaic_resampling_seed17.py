from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from uavdamage.experiments.yolo.orthomosaic.run_yolov8_uav_orthomosaic_resampling_seed17 import load_config
from uavdamage.experiments.yolo.orthomosaic.validate_yolov8_uav_orthomosaic_resampling_seed17_results import (
    independently_compute_metrics,
)
from uavdamage.experiments.yolo.yolov8_uav_class_only_sampling import (
    expected_exposure,
    realized_schedule,
    sampling_records,
    validate_profile,
)


CLASS_COUNTS = {
    "no damage": 16,
    "minor damage": 9,
    "major damage": 4,
    "destroyed": 1,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root: Path) -> dict:
    path = root / "manifest.csv"
    rows = []
    index = 0
    for label, count in CLASS_COUNTS.items():
        for _ in range(count):
            rows.append(
                {
                    "sample_id": f"sample_{index:03d}",
                    "future_split": "TRAIN",
                    "source_file": "training_source.geo.tif",
                    "label": label,
                }
            )
            index += 1
    rows.append(
        {
            "sample_id": "held_out",
            "future_split": "VALIDATION",
            "source_file": "held_out_source.geo.tif",
            "label": "destroyed",
        }
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {
        "variant_id": "TEST",
        "protocol_version": "Y8-UAV-ORTHO-CLASS-RESAMPLE-v1",
        "family": "class_only_tempered_sampling_orthomosaic_looo",
        "application_scope": "train_only",
        "train_only": True,
        "validation_augmentation": "none",
        "weight_formula": "1/sqrt(training_fold_class_count)",
        "replacement": True,
        "samples_per_epoch": sum(CLASS_COUNTS.values()),
        "sampler_seed": 17,
        "scientific_seed": 17,
        "held_out_source": "held_out_source.geo.tif",
        "expected_class_counts": CLASS_COUNTS,
        "materialized_manifest": str(path),
        "materialized_manifest_sha256": sha256(path),
    }


class OrthomosaicResamplingSeed17Tests(unittest.TestCase):
    def test_authorization_is_exactly_ten_seed17_runs(self):
        config = load_config()
        self.assertEqual(len(config["run_order"]), 10)
        self.assertEqual(config["authorization"]["controls"], 5)
        self.assertEqual(config["authorization"]["class_only_resampling_candidates"], 5)
        self.assertEqual(config["authorization"]["seed"], 17)
        self.assertFalse(config["authorization"]["later_seeds_authorized"])
        self.assertFalse(config["authorization"]["statistical_bootstrap_authorized"])
        self.assertFalse(config["authorization"]["final_event_access"])

    def test_frozen_training_and_evaluation_settings(self):
        config = load_config()
        self.assertEqual(config["training"]["imgsz"], 160)
        self.assertEqual(config["training"]["epochs"], 30)
        self.assertEqual(config["training"]["seed"], 17)
        self.assertTrue(all(value == 0.0 for value in config["training"]["augmentation"].values()))
        self.assertEqual(config["evaluation"]["checkpoint_epoch"], 30)
        self.assertEqual(config["evaluation"]["confidence_threshold"], 0.5)

    def test_class_only_weights_do_not_use_source_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile = validate_profile(fixture(Path(temporary)))
            rows, weights = sampling_records(profile)
            by_class: dict[str, set[float]] = {}
            for row, weight in zip(rows, weights, strict=True):
                by_class.setdefault(row["label"], set()).add(weight)
            self.assertEqual({key: len(value) for key, value in by_class.items()}, {key: 1 for key in CLASS_COUNTS})
            self.assertAlmostEqual(next(iter(by_class["no damage"])), 1 / 4)
            self.assertAlmostEqual(next(iter(by_class["destroyed"])), 1.0)

    def test_tempered_exposure_increases_both_priority_classes(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile = fixture(Path(temporary))
            exposure = expected_exposure(profile)
            total = sum(CLASS_COUNTS.values())
            self.assertGreater(exposure["major damage"], CLASS_COUNTS["major damage"] / total)
            self.assertGreater(exposure["destroyed"], CLASS_COUNTS["destroyed"] / total)
            self.assertLess(exposure["no damage"], CLASS_COUNTS["no damage"] / total)

    def test_realized_schedule_is_deterministic_and_keeps_epoch_length(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile = fixture(Path(temporary))
            first = realized_schedule(profile, 3)
            second = realized_schedule(profile, 3)
            self.assertEqual(first, second)
            self.assertEqual(first["total_draws"], 3 * sum(CLASS_COUNTS.values()))
            self.assertEqual(sum(first["class_counts"].values()), first["total_draws"])

    def test_held_out_source_cannot_enter_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = fixture(root)
            manifest = Path(profile["materialized_manifest"])
            with manifest.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            rows[-1]["future_split"] = "TRAIN"
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            profile["materialized_manifest_sha256"] = sha256(manifest)
            profile["expected_class_counts"] = dict(CLASS_COUNTS)
            profile["expected_class_counts"]["destroyed"] += 1
            profile["samples_per_epoch"] += 1
            with self.assertRaisesRegex(RuntimeError, "Held-out orthomosaic entered TRAIN"):
                sampling_records(profile)

    def test_independent_metrics_count_dangerous_misses_and_safe_predictions(self):
        samples = [
            {
                "true_class_id": 2,
                "predictions": [
                    {"class_id": 2, "confidence": 0.9, "mask_iou_ignore": 0.8},
                    {"class_id": 0, "confidence": 0.2, "mask_iou_ignore": 0.9},
                ],
            },
            {
                "true_class_id": 3,
                "predictions": [
                    {"class_id": 1, "confidence": 0.8, "mask_iou_ignore": 0.8},
                ],
            },
            {
                "true_class_id": 3,
                "predictions": [
                    {"class_id": 3, "confidence": 0.9, "mask_iou_ignore": 0.2},
                ],
            },
        ]
        metrics = independently_compute_metrics(samples)
        self.assertEqual(metrics["confusion_matrix"][2][2], 1)
        self.assertEqual(metrics["confusion_matrix"][3][1], 1)
        self.assertEqual(metrics["confusion_matrix"][3][4], 1)
        self.assertEqual(metrics["dangerous_false_negative_count"], 2)
        self.assertAlmostEqual(metrics["combined_major_destroyed_recall"], 1 / 3)

    def test_completed_result_has_independent_validation(self):
        path = Path("reports/yolov8_uav/Y8-UAV-ORTHO-RESAMPLE-S17/validation.json")
        validation = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(validation["status"], "PASS")
        self.assertEqual(validation["decision"], "REJECT_AT_SEED17_GUARDRAIL_FAILURE")
        self.assertTrue(validation["checks"]["independent_fold_metrics_match"])
        self.assertTrue(validation["checks"]["independent_pooled_metrics_match"])
        self.assertTrue(validation["checks"]["strict_orthomosaic_and_group_isolation"])
        self.assertFalse(validation["checks"]["primary_recall_improved"])
        self.assertFalse(validation["checks"]["dangerous_false_negatives_not_increased"])
        self.assertTrue(validation["checks"]["decision_robust_to_metric_wording_conflict"])


if __name__ == "__main__":
    unittest.main()
