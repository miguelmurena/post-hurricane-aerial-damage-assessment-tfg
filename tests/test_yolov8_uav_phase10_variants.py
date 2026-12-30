import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from rasterio.enums import ColorInterp
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from uavdamage.data.build_yolov8_uav_master_manifest import render_crop
from uavdamage.data.build_yolov8_uav_phase10_variants import (
    Bounds,
    expanded_bounds,
    load_config,
    materialize_one,
    validate_frozen_inputs,
    variant_geometry,
    write_visual_comparison,
)
from uavdamage.experiments.preprocessing.run_uav_p05_polygon_alignment_experiment import Adjustment


class Yolov8UavPhase10VariantTests(unittest.TestCase):
    def test_config_registers_one_variable_at_a_time(self):
        config = load_config()
        self.assertEqual(config["phase"], 10)
        self.assertEqual(config["status"], "COMPLETE")
        self.assertEqual(config["phase10_closure"]["status"], "COMPLETE")
        self.assertEqual(config["resolution_audit"]["candidate_input_sizes"], [128, 160, 192, 256])
        self.assertEqual(config["variants"]["margin_10"]["input_size"], 96)
        self.assertEqual(config["variants"]["margin_10"]["context_margin_fraction"], 0.1)
        self.assertIn("diagnostic only", config["variants"]["oracle_partial"]["role"])
        self.assertEqual(len(config["variants"]["oracle_partial"]["covered_sources"]), 3)
        self.assertEqual(len(config["variants"]["oracle_partial"]["uncovered_sources"]), 2)
        self.assertEqual(
            config["resolution_audit"]["recommended_full_run_candidate"],
            "resolution_160",
        )
        self.assertTrue(config["resolution_audit"]["cost_metrics_selection_prohibited"])
        self.assertTrue(config["pretraining_audit"]["full_training_started"])
        self.assertEqual(
            config["pretraining_audit"]["oracle_uniform_five_source_decision"],
            "BLOCKED",
        )
        self.assertEqual(config["approved_screen"]["initial_seed"], 17)
        self.assertEqual(
            config["approved_screen"]["initial_run_order"],
            ["resolution_160", "margin_10"],
        )
        self.assertEqual(
            config["approved_screen"]["initial_result_label"],
            "NEEDS FULL DATA",
        )

    def test_frozen_effective_population_is_unchanged(self):
        rows, master, summary = validate_frozen_inputs(load_config())
        self.assertEqual(len(rows), 3242)
        self.assertEqual(sum(row["future_split"] == "TRAIN" for row in rows), 2270)
        self.assertEqual(sum(row["future_split"] == "VALIDATION" for row in rows), 972)
        self.assertTrue({row["sample_id"] for row in rows} <= master.keys())
        self.assertEqual(
            summary["effective_assignment_fingerprint_sha256"],
            load_config()["expected_effective_assignment_sha256"],
        )

    def test_margin_adds_ten_percent_on_each_side_before_clipping(self):
        bounds, clipped = expanded_bounds(Bounds(100, 200, 199, 299), 0.1, 1000, 1000)
        self.assertEqual(bounds, Bounds(90, 190, 209, 309))
        self.assertFalse(clipped)

        edge, clipped = expanded_bounds(Bounds(0, 0, 99, 99), 0.1, 1000, 1000)
        self.assertEqual(edge, Bounds(0, 0, 109, 109))
        self.assertTrue(clipped)

    def test_partial_oracle_leaves_uncovered_sources_unchanged(self):
        variant = load_config()["variants"]["oracle_partial"]
        row = self._master_row(source="1001-Kennedy-Green-Mobile-Homes.geo.tif")
        points, bounds, metadata = variant_geometry(
            variant, SimpleNamespace(width=20, height=20), row, {}
        )
        self.assertEqual(points, ((2.0, 2.0), (8.0, 2.0), (8.0, 8.0), (2.0, 8.0)))
        self.assertEqual(bounds, Bounds(2, 2, 8, 8))
        self.assertFalse(metadata["oracle_treatment_applied"])

    def test_partial_oracle_translates_covered_polygon_and_crop(self):
        variant = load_config()["variants"]["oracle_partial"]
        source_name = "1001-San-Carlos-Island.geo.tif"
        row = self._master_row(source=source_name)
        adjustment = Adjustment(0, 3.0, 3.0, 5.0, 4.0)
        points, bounds, metadata = variant_geometry(
            variant,
            SimpleNamespace(width=20, height=20),
            row,
            {source_name: (adjustment,)},
        )
        self.assertEqual(points, ((4.0, 3.0), (10.0, 3.0), (10.0, 9.0), (4.0, 9.0)))
        self.assertEqual(bounds, Bounds(4, 3, 10, 9))
        self.assertTrue(metadata["oracle_treatment_applied"])
        self.assertEqual(metadata["oracle_adjustment_dx_pixels"], 2.0)
        self.assertEqual(metadata["oracle_adjustment_dy_pixels"], 1.0)

    def test_materialization_preserves_alpha_and_writes_one_target(self):
        width = height = 12
        rgb = np.full((3, height, width), 90, dtype=np.uint8)
        alpha = np.full((height, width), 255, dtype=np.uint8)
        alpha[5, 5] = 0
        bands = np.concatenate((rgb, alpha[None]), axis=0)
        variant = {
            "variant_id": "TEST-R128",
            "geometry": "original_polygon_0pct",
            "input_size": 128,
            "context_margin_fraction": 0.0,
        }
        master = self._master_row()
        baseline = self._baseline_row()
        with MemoryFile() as memory:
            with memory.open(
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
            with memory.open() as source, tempfile.TemporaryDirectory() as temporary:
                result = materialize_one(
                    variant,
                    source,
                    master,
                    baseline,
                    Path(temporary),
                    {},
                )
                self.assertEqual(result["sample_id"], baseline["sample_id"])
                self.assertEqual(result["width"], 128)
                self.assertGreater(result["polygon_mask_pixel_count"], 0)
                self.assertGreater(result["supervised_polygon_pixel_count"], 0)
                self.assertFalse(result["augmentation_applied"])
                self.assertTrue((Path(temporary) / result["image_path"]).is_file())
                self.assertTrue((Path(temporary) / result["label_path"]).is_file())
                self.assertTrue((Path(temporary) / result["validity_path"]).is_file())

    def test_visual_comparison_uses_the_same_twenty_sample_ids(self):
        visual = [
            {
                "sample_id": f"{index:064d}",
                "source_file": "source.tif",
                "label": "no damage",
            }
            for index in range(20)
        ]
        baseline = [
            {"sample_id": row["sample_id"], "class_id": "0"} for row in visual
        ]
        candidate = [
            {
                "sample_id": row["sample_id"],
                "class_id": 0,
                "oracle_treatment_applied": False,
            }
            for row in visual
        ]
        config = {
            "baseline_visual_manifest": "visual.csv",
            "baseline_materialized_manifest": "baseline.csv",
        }
        variant = {
            "variant_id": "TEST",
            "geometry": "original_polygon_0pct",
        }
        with tempfile.TemporaryDirectory() as temporary, patch(
            "uavdamage.data.build_yolov8_uav_phase10_variants.read_csv",
            side_effect=[visual, baseline],
        ), patch(
            "uavdamage.data.build_yolov8_uav_phase10_variants.overlay_sample",
            return_value=Image.new("RGBA", (16, 16), "black"),
        ):
            path = write_visual_comparison(
                config, variant, Path(temporary), candidate
            )
            self.assertTrue(path.is_file())
            with Image.open(path) as image:
                self.assertEqual(image.width, 620)
                self.assertEqual(image.height, 3678)

    @staticmethod
    def _master_row(source="source.tif"):
        return {
            "sample_id": "a" * 64,
            "source_file": source,
            "polygon_json": "[[2,2],[8,2],[8,8],[2,8]]",
            "crop_min_x": "2",
            "crop_min_y": "2",
            "crop_max_x": "8",
            "crop_max_y": "8",
            "crop_clipped_to_raster": "False",
        }

    @staticmethod
    def _baseline_row():
        return {
            "sample_id": "a" * 64,
            "future_split": "TRAIN",
            "dataset_role": "train",
            "source_file": "source.tif",
            "event": "Hurricane Ian",
            "label": "major damage",
            "class_id": "2",
            "building_id": "building-a",
            "building_group_id": "building::a",
            "split_group_id": "split::a",
            "image_raw_sha256": hashlib.sha256(b"unused").hexdigest(),
        }


if __name__ == "__main__":
    unittest.main()
