import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib
import numpy as np

from uavdamage.experiments.yolo.run_yolov8_uav_phase9_baseline import (
    load_config,
    mask_statistics,
    prepare_evaluation_targets,
    sanitized_summary,
    select_authoritative_candidate,
    validate_inputs,
)
from uavdamage.reporting.yolov8_uav_phase9_metrics import (
    average_precision_metrics,
    threshold_metrics,
)


def sample(sample_id, true_class_id, predictions):
    return {
        "sample_id": sample_id,
        "source_file": "source-a.tif",
        "event": "Hurricane Ian",
        "imagery_modality": "UAS",
        "true_class_id": true_class_id,
        "true_label": ["no damage", "minor damage", "major damage", "destroyed"][true_class_id],
        "empty_background_iou_ignore": 0.75,
        "predictions": predictions,
    }


def prediction(class_id, confidence=0.9, iou=0.8):
    return {
        "rank": 1,
        "class_id": class_id,
        "label": ["no damage", "minor damage", "major damage", "destroyed"][class_id],
        "confidence": confidence,
        "box_iou": iou,
        "mask_iou_raw": iou,
        "mask_iou_ignore": iou,
        "background_iou_ignore": 0.9,
        "dice_ignore": 0.88,
        "predicted_valid_pixels": 10,
        "target_valid_pixels": 10,
    }


class Yolov8UavPhase9BaselineTests(unittest.TestCase):
    def test_registered_reference_targets_are_reused_only_after_hash_audit(self):
        with TemporaryDirectory() as temporary:
            reference_root = Path(temporary) / "targets"
            reference_root.mkdir()
            mask_path = reference_root / "sample.png"
            mask_path.write_bytes(b"exact-mask")
            import hashlib
            import json

            mask_sha256 = hashlib.sha256(mask_path.read_bytes()).hexdigest()
            combined = hashlib.sha256()
            combined.update(b"sample")
            combined.update(mask_sha256.encode("ascii"))
            (reference_root / "summary.json").write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "pillow": "9.0.1",
                        "mask_count": 1,
                        "exact_manifest_pixel_counts": True,
                        "combined_mask_sha256": combined.hexdigest(),
                        "records": [
                            {
                                "sample_id": "sample",
                                "mask_sha256": mask_sha256,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            config = {
                "evaluation": {
                    "target_rasterization": {
                        "reference_root": "registered-targets",
                        "required_combined_mask_sha256": combined.hexdigest(),
                        "required_pillow_version": "9.0.1",
                        "expected_validation_masks": 1,
                    }
                }
            }
            with patch(
                "uavdamage.experiments.yolo.run_yolov8_uav_phase9_baseline.project_path",
                return_value=reference_root,
            ):
                target_root, summary = prepare_evaluation_targets(config, Path(temporary))
            self.assertEqual(target_root, reference_root)
            self.assertTrue(summary["reference_reuse_audited"])

    def test_report_figures_use_the_headless_backend(self):
        self.assertEqual(matplotlib.get_backend().lower(), "agg")

    def test_config_fixes_full_cpu_no_augmentation_baseline(self):
        config = load_config()
        self.assertEqual(config["phase"], 9)
        self.assertEqual(config["status"], "COMPLETE")
        self.assertEqual(config["experiment_id"], "Y8-UAV-B00")
        self.assertEqual(config["training"]["epochs"], 30)
        self.assertEqual(config["training"]["seed"], 17)
        self.assertEqual(config["environment"]["device"], "cpu")
        self.assertFalse(config["training"]["amp"])
        self.assertTrue(all(value == 0.0 for value in config["training"]["augmentation"].values()))
        self.assertEqual(len(config["evaluation"]["confidence_thresholds"]), 19)
        self.assertEqual(config["completion"]["selected_epoch"], 24)
        self.assertEqual(config["completion"]["selected_confidence_threshold"], 0.60)

    def test_frozen_full_manifest_passes_pretraining_checks(self):
        rows, audit = validate_inputs(load_config())
        self.assertEqual(len(rows), 3242)
        self.assertEqual(audit["counts"], {"TRAIN": 2270, "VALIDATION": 972})
        self.assertEqual(audit["validation_source_class_cells"], 20)
        self.assertTrue(audit["zero_augmentation"])
        self.assertEqual(audit["final_event_audit"]["sealed_references"], 0)

    def test_invalid_pixels_are_excluded_from_project_mask_metrics(self):
        target = np.array([[True, True], [False, False]])
        predicted = np.array([[True, False], [True, False]])
        validity = np.array([[True, False], [True, True]])
        metrics = mask_statistics(predicted, target, validity)
        self.assertAlmostEqual(metrics["mask_iou_raw"], 1 / 3)
        self.assertAlmostEqual(metrics["mask_iou_ignore"], 0.5)
        self.assertAlmostEqual(metrics["dice_ignore"], 2 / 3)

    def test_dangerous_false_negatives_include_safe_predictions_and_misses(self):
        samples = [
            sample("major-as-safe", 2, [prediction(1)]),
            sample("destroyed-missed", 3, []),
        ]
        metrics = threshold_metrics(samples, confidence_threshold=0.5)
        self.assertEqual(metrics["dangerous_false_negative_count"], 2)
        self.assertEqual(metrics["combined_major_destroyed_recall"], 0.0)
        self.assertEqual(metrics["confusion_matrix"][2][1], 1)
        self.assertEqual(metrics["confusion_matrix"][3][4], 1)

    def test_class_aware_ap_rewards_only_the_correct_damage_class(self):
        samples = [sample("one", 0, [prediction(0, iou=1.0)])]
        metrics = average_precision_metrics(samples, "mask_iou_ignore", [0.5, 0.75, 0.95])
        self.assertEqual(metrics["per_class"]["no damage"]["map50_95"], 1.0)
        self.assertEqual(metrics["map50_95"], 0.25)

    def test_registered_tie_break_can_choose_a_candidate_within_primary_band(self):
        base = {
            "equal_source_macro_f1": 0.8,
            "combined_major_destroyed_recall": 0.5,
            "minimum_major_destroyed_recall": 0.4,
            "ignore_aware_mask_map50_95": 0.3,
            "epoch": 10,
            "confidence_threshold": 0.25,
        }
        safer = {
            **base,
            "equal_source_macro_f1": 0.797,
            "combined_major_destroyed_recall": 0.7,
            "epoch": 12,
        }
        selected, rule = select_authoritative_candidate([base, safer], 0.005)
        self.assertIs(selected, safer)
        self.assertEqual(rule["shortlist_size"], 2)
        self.assertFalse(rule["ultralytics_best_pt_authoritative"])

    def test_sanitized_summary_excludes_local_checkpoint_and_prediction_paths(self):
        full = {
            "experiment_id": "Y8-UAV-B00",
            "run_id": "run",
            "status": "COMPLETE",
            "protocol_id": "protocol",
            "dataset_id": "dataset",
            "claim_boundary": "development only",
            "selected_checkpoint": {
                "epoch": 24,
                "confidence_threshold": 0.6,
                "path": "/private/local/weights/epoch23.pt",
                "prediction_record": "/private/local/predictions/epoch24.jsonl.gz",
                "sha256": "abc",
                "ultralytics_best_pt_used_for_selection": False,
            },
            "selection_rule": {},
            "training": {},
            "metrics": {
                "pooled": {
                    "damage_and_ignore_aware_segmentation": {
                        "macro_f1": 0.1,
                        "weighted_f1": 0.1,
                        "balanced_accuracy": 0.1,
                        "combined_major_destroyed_recall": 0.1,
                        "building_coverage": 0.1,
                        "missed_building_rate": 0.1,
                        "dangerous_false_negative_count": 1,
                        "ignore_aware_mean_iou": 0.1,
                        "ignore_aware_foreground_mean_iou": 0.1,
                        "ignore_aware_dice": 0.1,
                        "class_metrics": {},
                        "confusion_matrix": [],
                        "confusion_matrix_columns": [],
                    },
                    "box_detection": {"precision": 0.1, "recall": 0.1, "map50": 0.1, "map50_95": 0.1},
                    "standard_mask_detection": {"precision": 0.1, "recall": 0.1, "map50": 0.1, "map50_95": 0.1},
                    "ignore_aware_mask_detection": {"map50": 0.1, "map50_95": 0.1},
                },
                "by_source": {},
                "by_event": {},
            },
            "calibration": {},
            "ultralytics_selected_epoch_metrics": {},
            "checks": {},
            "limitations": [],
        }
        sanitized = sanitized_summary(full)
        serialized = str(sanitized)
        self.assertNotIn("/private/local", serialized)
        self.assertNotIn("prediction_record", serialized)
        self.assertEqual(sanitized["selected_checkpoint"]["checkpoint_filename"], "epoch23.pt")


if __name__ == "__main__":
    unittest.main()
