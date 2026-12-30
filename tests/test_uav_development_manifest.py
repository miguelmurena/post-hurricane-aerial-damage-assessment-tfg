import unittest
from pathlib import Path

from uavdamage.validity.validate_uav_development_manifest import (
    ALLOWED_LABELS,
    annotation_projection,
    bool_value,
    duplicate_values,
    resolve_source_path,
    split_membership,
)


class UavDevelopmentManifestValidationTests(unittest.TestCase):
    def test_annotation_projection_matches_manifest_geometry_convention(self):
        record = {
            "id": "view-1",
            "building_id": "building-1",
            "view_id": "view-1",
            "label": "major damage",
            "source": "Microsoft",
            "pixels": [
                {"x": 10, "y": 20},
                {"x": 14, "y": 20},
                {"x": 14, "y": 26},
                {"x": 10, "y": 20},
            ],
        }

        projected = annotation_projection(
            event="Hurricane Example",
            orthomosaic="example.geo.tif",
            record_index=7,
            record=record,
        )

        self.assertEqual(projected["class_id"], ALLOWED_LABELS["major damage"])
        self.assertEqual(projected["polygon_point_count"], 4)
        self.assertEqual(projected["polygon_bbox_width"], 5)
        self.assertEqual(projected["polygon_bbox_height"], 7)
        self.assertEqual(
            projected["stratum"],
            "Hurricane Example||major damage",
        )

    def test_annotation_projection_clips_bounds_to_raster(self):
        record = {
            "id": "view-1",
            "building_id": "building-1",
            "view_id": "view-1",
            "label": "minor damage",
            "source": "Microsoft",
            "pixels": [
                {"x": 8, "y": 8},
                {"x": 12, "y": 8},
                {"x": 12, "y": 12},
            ],
        }

        projected = annotation_projection(
            event="Hurricane Example",
            orthomosaic="example.geo.tif",
            record_index=3,
            record=record,
            raster_dimensions=(10, 10),
        )

        self.assertEqual(projected["polygon_max_x"], 9)
        self.assertEqual(projected["polygon_max_y"], 9)
        self.assertEqual(projected["polygon_bbox_width"], 2)
        self.assertEqual(projected["polygon_bbox_height"], 2)

    def test_split_membership_exposes_source_overlap(self):
        rows = [
            {
                "orthomosaic": "same.geo.tif",
                "building_id": "building-1",
                "split": "train",
            },
            {
                "orthomosaic": "same.geo.tif",
                "building_id": "building-2",
                "split": "val",
            },
        ]

        membership = split_membership(rows, "orthomosaic")

        self.assertEqual(membership["same.geo.tif"], ["train", "val"])

    def test_duplicate_values_finds_repeated_building_identity(self):
        rows = [
            {"building_id": "building-1"},
            {"building_id": "building-1"},
            {"building_id": "building-2"},
        ]

        self.assertEqual(
            duplicate_values(rows, "building_id"),
            ["building-1"],
        )

    def test_bool_value_rejects_ambiguous_values(self):
        self.assertTrue(bool_value("True"))
        self.assertFalse(bool_value("false"))
        with self.assertRaises(ValueError):
            bool_value("yes")

    def test_resolve_source_path_uses_dataset_root(self):
        data_root = Path("/tmp/example")
        manifest_path = (
            "data/raw/crasar_uas_preprocessing_dev_v1/"
            "train/annotations/UAS/example.json"
        )

        resolved = resolve_source_path(data_root, manifest_path)

        self.assertEqual(
            resolved,
            data_root / "train/annotations/UAS/example.json",
        )


if __name__ == "__main__":
    unittest.main()
