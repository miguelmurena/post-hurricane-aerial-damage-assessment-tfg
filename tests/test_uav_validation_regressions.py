"""Protect manifest isolation and detection scoring with small synthetic examples."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from uavdamage.reporting.yolov8_uav_phase9_metrics import threshold_metrics
from uavdamage.validity import validate_uav_development_manifest as manifest


class ManifestReportTests(unittest.TestCase):
    def test_incomplete_schema_stops_before_reading_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "manifest.csv"
            path.write_text("event\nexample\n", encoding="utf-8")
            report = manifest.validate(root, path)

        self.assertEqual(report["status"], "needs_revision")
        self.assertEqual(report["source_files"], {})
        self.assertEqual([check["check_id"] for check in report["checks"]], ["manifest_schema"])

    def test_distinct_images_do_not_hide_a_building_shared_between_splits(self):
        import rasterio
        from rasterio.transform import from_origin

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "manifest.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted(manifest.REQUIRED_COLUMNS))
                writer.writeheader()
                for split in ("train", "val"):
                    image = f"{split}.tif"
                    annotations = f"{split}.json"
                    with rasterio.open(
                        root / image, "w", driver="GTiff", width=8, height=8,
                        count=1, dtype="uint8", transform=from_origin(10, 20, 1, 1),
                    ):
                        pass
                    record = {
                        "id": split, "building_id": "shared", "view_id": split,
                        "label": "major damage", "source": "synthetic",
                        "pixels": [{"x": 1, "y": 1}, {"x": 2, "y": 1}, {"x": 2, "y": 2}],
                    }
                    (root / annotations).write_text(json.dumps([record]), encoding="utf-8")
                    writer.writerow({
                        **manifest.annotation_projection("Example", image, 0, record),
                        "imagery_source": "synthetic",
                        "imagery_path": f"{manifest.DATASET_NAME}/{image}",
                        "annotation_path": f"{manifest.DATASET_NAME}/{annotations}",
                        "split": split,
                        "in_train_10pct": False, "in_train_20pct": False, "in_train_30pct": False,
                    })
            report = manifest.validate(root, path, hash_source_files=True)

        checks = {check["check_id"]: check for check in report["checks"]}
        self.assertTrue(checks["manifest_matches_annotations"]["passed"])
        self.assertTrue(checks["orthomosaic_split_isolation"]["passed"])
        self.assertFalse(checks["building_split_isolation"]["passed"])
        self.assertEqual(checks["building_split_isolation"]["evidence"]["overlapping_building_count"], 1)
        self.assertEqual(report["status"], "needs_revision")


class DetectionScoringTests(unittest.TestCase):
    def test_duplicate_detection_and_missed_severe_target(self):
        prediction = {
            "class_id": 2, "confidence": 0.5, "mask_iou_ignore": 0.5,
            "background_iou_ignore": 0.75, "dice_ignore": 0.6,
        }
        source = {"event": "Example", "source_file": "synthetic", "empty_background_iou_ignore": 0.9}
        samples = [
            {**source, "sample_id": "a", "true_class_id": 2, "predictions": [prediction, prediction.copy()]},
            {**source, "sample_id": "b", "true_class_id": 3, "predictions": []},
        ]
        scores = threshold_metrics(samples, confidence_threshold=0.5)
        self.assertEqual(scores["matched_targets"], 1)
        self.assertEqual(scores["unmatched_predictions"], 1)
        self.assertEqual(scores["dangerous_false_negatives"][0]["sample_id"], "b")
        self.assertEqual(scores["combined_major_destroyed_recall"], 0.5)
        self.assertAlmostEqual(scores["macro_f1"], 1 / 6)
        self.assertAlmostEqual(scores["weighted_f1"], 1 / 3)
