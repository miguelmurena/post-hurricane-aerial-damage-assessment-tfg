import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from rasterio.enums import ColorInterp
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from uavdamage.data.build_yolov8_uav_dataset import (
    Bounds,
    DatasetBuildError,
    clip_polygon_to_bounds,
    connected_component_masks,
    load_config,
    materialization_exclusion,
    materialize_sample,
    normalized_polygon,
    output_geometry,
    overlay_sample,
    parse_yolo_label,
    render_validity,
    validate_input_row,
    validate_polygon,
    write_dataset_yaml,
    write_visual_review,
)
from uavdamage.data.build_yolov8_uav_master_manifest import render_crop


class YoloUavDatasetTests(unittest.TestCase):
    def test_config_preserves_the_frozen_phase_7_policy(self):
        config = load_config()

        self.assertEqual(config["phase"], 7)
        self.assertEqual(config["materialization"]["input_size"], 96)
        self.assertEqual(config["materialization"]["context_margin_fraction"], 0.0)
        self.assertEqual(config["alpha_policy"]["valid_when"], "alpha > 0")
        self.assertEqual(config["alpha_policy"]["rejection_operator"], ">")
        self.assertEqual(config["alpha_policy"]["rejection_threshold"], 0.5)
        self.assertEqual(config["visual_review"]["expected_examples"], 20)
        self.assertEqual(
            config["multipart_visible_target_policy"]["current_action"],
            "exclude deterministically",
        )
        self.assertEqual(config["expected_counts"]["materialized_total"], 3242)
        self.assertEqual(
            config["expected_counts"]["nonempty_role_source_class_cells"], 39
        )

    def test_polygon_clipping_keeps_coordinates_inside_the_visible_crop(self):
        bounds = Bounds(0, 0, 4, 4)
        points = [(-2, 1), (3, 1), (3, 4), (-2, 4), (-2, 1)]

        clipped = clip_polygon_to_bounds(points, bounds)
        normalized = normalized_polygon(points, bounds, 96)

        self.assertTrue(all(0 <= x <= 4 and 0 <= y <= 4 for x, y in clipped))
        self.assertTrue(
            all(0.0 <= value <= 1.0 for point in normalized for value in point)
        )

    def test_self_intersecting_polygon_is_rejected(self):
        with self.assertRaises(DatasetBuildError):
            validate_polygon([(0, 0), (1, 1), (0, 1), (1, 0)], "bow tie")

    def test_label_parser_requires_one_valid_normalized_instance(self):
        class_id, points = parse_yolo_label(
            "2 0.1000000000 0.1000000000 0.9000000000 0.1000000000 "
            "0.9000000000 0.9000000000 0.1000000000 0.9000000000\n"
        )

        self.assertEqual(class_id, 2)
        self.assertEqual(len(points), 4)
        with self.assertRaises(DatasetBuildError):
            parse_yolo_label("2 0.1 0.1 1.1 0.1 0.5 0.9\n")
        with self.assertRaises(DatasetBuildError):
            parse_yolo_label(
                "0 0.1 0.1 0.9 0.1 0.5 0.9\n1 0.1 0.1 0.9 0.1 0.5 0.9\n"
            )

    def test_strict_alpha_boundary_retains_exactly_half(self):
        row = self._row_template()
        row["polygon_alpha_invalid_fraction"] = "0.5"
        validate_input_row(row, "TRAIN")

        row["polygon_alpha_invalid_fraction"] = "0.500001"
        with self.assertRaises(DatasetBuildError):
            validate_input_row(row, "TRAIN")

    def test_materialization_writes_rgb_label_and_binary_validity_sidecar(self):
        width, height = 6, 4
        rgb = np.full((3, height, width), 120, dtype=np.uint8)
        rgb[:, :2, :2] = 0  # Dark but alpha-valid evidence must remain supervised.
        rgb[:, 2, 4] = 200
        alpha = np.full((height, width), 255, dtype=np.uint8)
        alpha[2, 4] = 0
        bands = np.concatenate((rgb, alpha[None, :, :]), axis=0)

        with MemoryFile() as memory_file:
            with memory_file.open(
                driver="GTiff",
                width=width,
                height=height,
                count=4,
                dtype="uint8",
                transform=from_origin(0, height, 1, 1),
            ) as writer:
                writer.write(bands)
                writer.colorinterp = (
                    ColorInterp.red,
                    ColorInterp.green,
                    ColorInterp.blue,
                    ColorInterp.alpha,
                )
            with memory_file.open() as source:
                row = self._row_template(width=width, height=height)
                row["exact_hash_sha256"] = __import__("hashlib").sha256(
                    render_crop(source, Bounds(0, 0, width - 1, height - 1), 8).tobytes()
                ).hexdigest()
                with tempfile.TemporaryDirectory() as temporary:
                    output_root = Path(temporary)
                    result = materialize_sample(
                        source,
                        row,
                        "TRAIN",
                        "train",
                        output_root,
                        8,
                        ".valid.png",
                    )

                    image_path = output_root / result["image_path"]
                    label_path = output_root / result["label_path"]
                    validity_path = output_root / result["validity_path"]
                    self.assertTrue(image_path.is_file())
                    self.assertTrue(label_path.is_file())
                    self.assertTrue(validity_path.is_file())
                    with Image.open(image_path) as image:
                        self.assertEqual(image.mode, "RGB")
                        self.assertEqual(image.size, (8, 8))
                        image_array = np.asarray(image)
                    with Image.open(validity_path) as validity_image:
                        self.assertEqual(validity_image.mode, "L")
                        validity = np.asarray(validity_image)
                    self.assertTrue(set(np.unique(validity)).issubset({0, 255}))
                    self.assertTrue(np.all(image_array[validity == 0] == 0))
                    self.assertTrue(
                        np.any(np.logical_and(validity == 255, np.all(image_array == 0, axis=2)))
                    )
                    parsed_class, parsed_points = parse_yolo_label(
                        label_path.read_text(encoding="utf-8")
                    )
                    self.assertEqual(parsed_class, 2)
                    self.assertGreaterEqual(len(parsed_points), 3)
                    self.assertEqual(result["image_raw_sha256"], row["exact_hash_sha256"])

    def test_validity_padding_is_invalid_and_symmetric(self):
        width, height = 6, 2
        bands = np.full((4, height, width), 255, dtype=np.uint8)
        with MemoryFile() as memory_file:
            with memory_file.open(
                driver="GTiff",
                width=width,
                height=height,
                count=4,
                dtype="uint8",
                transform=from_origin(0, height, 1, 1),
            ) as writer:
                writer.write(bands)
                writer.colorinterp = (
                    ColorInterp.red,
                    ColorInterp.green,
                    ColorInterp.blue,
                    ColorInterp.alpha,
                )
            with memory_file.open() as source:
                bounds = Bounds(0, 0, width - 1, height - 1)
                valid = render_validity(source, bounds, 8)
                output_width, output_height, offset_x, offset_y = output_geometry(
                    bounds, 8
                )

        self.assertEqual(output_width, 8)
        self.assertEqual(output_height, 3)
        self.assertEqual(offset_x, 0)
        self.assertEqual(offset_y, 2)
        self.assertTrue(valid[offset_y : offset_y + output_height].all())
        self.assertFalse(valid[:offset_y].any())
        self.assertFalse(valid[offset_y + output_height :].any())

    def test_connected_components_use_eight_pixel_neighborhoods(self):
        mask = np.zeros((4, 4), dtype=bool)
        mask[0, 0] = True
        mask[1, 1] = True
        mask[3, 3] = True

        components = connected_component_masks(mask)

        self.assertEqual([int(component.sum()) for component in components], [2, 1])

    def test_approved_rule_excludes_a_polygon_connected_only_outside_raster(self):
        width, height = 6, 5
        bands = np.full((4, height, width), 255, dtype=np.uint8)
        with MemoryFile() as memory_file:
            with memory_file.open(
                driver="GTiff",
                width=width,
                height=height,
                count=4,
                dtype="uint8",
                transform=from_origin(0, height, 1, 1),
            ) as writer:
                writer.write(bands)
                writer.colorinterp = (
                    ColorInterp.red,
                    ColorInterp.green,
                    ColorInterp.blue,
                    ColorInterp.alpha,
                )
            with memory_file.open() as source:
                row = self._row_template(width=width, height=height)
                row["crop_clipped_to_raster"] = "True"
                disconnected = np.zeros((96, 96), dtype=bool)
                disconnected[10:30, 10:30] = True
                disconnected[70:75, 70:75] = True
                with patch(
                    "uavdamage.build_yolov8_uav_dataset.visible_polygon_mask",
                    return_value=disconnected,
                ):
                    exclusion = materialization_exclusion(
                        source,
                        row,
                        96,
                        load_config()["multipart_visible_target_policy"],
                    )

        self.assertIsNotNone(exclusion)
        self.assertEqual(exclusion["visible_component_count"], 2)
        self.assertEqual(
            exclusion["exclusion_reason"],
            "visible_polygon_disconnected_after_raster_edge_clipping",
        )

    def test_dataset_yaml_declares_the_final_not_temporary_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            final_root = root / "final" / "dataset"
            path = write_dataset_yaml(
                root,
                load_config()["classes"],
                final_root,
            )
            text = path.read_text(encoding="utf-8")

        self.assertIn(f"path: {final_root.resolve().as_posix()}", text)
        self.assertIn("train: images/train", text)
        self.assertIn("val: images/val", text)

    def test_overlay_supports_the_workspace_pillow_version(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "image.png"
            label_path = root / "label.txt"
            validity_path = root / "valid.png"
            Image.new("RGB", (8, 8), "black").save(image_path)
            Image.new("L", (8, 8), 255).save(validity_path)
            label_path.write_text(
                "0 0.125 0.125 0.875 0.125 0.875 0.875 0.125 0.875\n",
                encoding="utf-8",
            )

            overlay = overlay_sample(
                root,
                {
                    "image_path": "image.png",
                    "label_path": "label.txt",
                    "validity_path": "valid.png",
                    "class_id": 0,
                },
                {0: (0, 255, 0)},
                scale=3,
            )

        self.assertEqual(overlay.size, (24, 24))

    def test_visual_review_sheet_supports_the_workspace_pillow_version(self):
        classes = load_config()["classes"]
        sources = [f"source-{index}.geo.tif" for index in range(5)]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selected = []
            for source_index, source_name in enumerate(sources):
                for class_spec in classes:
                    stem = f"{source_index}-{class_spec['id']}"
                    image_path = root / f"{stem}.png"
                    label_path = root / f"{stem}.txt"
                    validity_path = root / f"{stem}.valid.png"
                    Image.new("RGB", (8, 8), "black").save(image_path)
                    Image.new("L", (8, 8), 255).save(validity_path)
                    label_path.write_text(
                        f"{class_spec['id']} 0.125 0.125 0.875 0.125 "
                        "0.875 0.875 0.125 0.875\n",
                        encoding="utf-8",
                    )
                    selected.append(
                        {
                            "source_file": source_name,
                            "event": "Synthetic",
                            "label": class_spec["name"],
                            "class_id": class_spec["id"],
                            "sample_id": stem,
                            "future_split": "VALIDATION",
                            "source_crop_width": 8,
                            "source_crop_height": 8,
                            "rendered_polygon_invalid_fraction": 0.0,
                            "image_path": image_path.relative_to(root).as_posix(),
                            "label_path": label_path.relative_to(root).as_posix(),
                            "validity_path": validity_path.relative_to(root).as_posix(),
                        }
                    )
            sheet_path, manifest_path = write_visual_review(
                root,
                selected,
                {
                    "classes": classes,
                    "materialization": {"input_size": 8},
                    "visual_review": {"selection_rule": "synthetic test"},
                },
                sources,
            )

            self.assertTrue(sheet_path.is_file())
            self.assertTrue(manifest_path.is_file())

    @staticmethod
    def _row_template(width=6, height=4):
        points = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1], [0, 0]]
        return {
            "sample_id": "a" * 64,
            "eligibility_status": "ELIGIBLE",
            "future_split": "TRAIN",
            "class_id": "2",
            "label": "major damage",
            "source_file": "synthetic.geo.tif",
            "event": "Synthetic",
            "building_id": "building-1",
            "building_group_id": "building::1",
            "split_group_id": "split::1",
            "polygon_json": json.dumps(points),
            "crop_min_x": "0",
            "crop_min_y": "0",
            "crop_max_x": str(width - 1),
            "crop_max_y": str(height - 1),
            "crop_width": str(width),
            "crop_height": str(height),
            "crop_clipped_to_raster": "False",
            "raster_width": str(width),
            "raster_height": str(height),
            "alpha_valid_definition": "alpha > 0",
            "alpha_rejection_operator": ">",
            "alpha_rejection_threshold": "0.5",
            "polygon_alpha_invalid_fraction": "0.0",
            "augmentation_applied": "False",
            "dark_rgb_validity_used": "False",
            "global_auto_contrast_applied": "False",
            "median_3x3_applied": "False",
            "exact_hash_sha256": "",
        }


if __name__ == "__main__":
    unittest.main()
