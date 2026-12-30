import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import (
    APPROVED_VARIANTS,
    PROTOCOL_VERSION,
    FrozenA03CachedRenderer,
    FrozenTransformError,
    a05_parameters,
    apply_shadow,
    attenuated_exterior,
    blurred_exterior,
    polygon_is_convex,
    shadow_field,
    validate_profile,
    write_a03_cache_item,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_phase11_frozen_implementation.json"
AUDIT = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/frozen_implementation_audit.json"
LOADER_AUDIT = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/frozen_loader_integration_audit.json"


class Phase11FrozenImplementationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.audit = json.loads(AUDIT.read_text(encoding="utf-8"))
        cls.loader_audit = json.loads(LOADER_AUDIT.read_text(encoding="utf-8"))

    def test_six_profiles_are_frozen_and_training_remains_unauthorized(self):
        self.assertEqual(self.config["transform_protocol_version"], PROTOCOL_VERSION)
        self.assertEqual(set(self.config["profiles"]), APPROVED_VARIANTS)
        self.assertFalse(self.config["timing_epoch_authorized"])
        self.assertFalse(self.config["scientific_training_authorized"])
        self.assertFalse(self.config["candidate_results_may_be_viewed"])
        self.assertFalse(self.config["blocked_variant"]["implemented"])
        for profile in self.config["profiles"].values():
            self.assertEqual(validate_profile(profile)["seed"], 17)

    def test_a03_safety_amendment_is_approved_and_exact(self):
        amendment = self.config["methodology_amendment"]
        self.assertEqual(amendment["approved_by"], "Miguel")
        self.assertEqual(amendment["approval_date"], "2026-08-11")
        self.assertIn("largest integer prefix", amendment["rule"])
        self.assertEqual(
            amendment["diagnostic_scope"]["crop90_affected_direction_cells"], 1
        )
        self.assertEqual(
            amendment["diagnostic_scope"]["crop80_affected_direction_cells"], 5
        )
        for variant_id in ("Y8-UAV-A03-CROP90", "Y8-UAV-A03-CROP80"):
            self.assertIn(
                "largest integer prefix",
                self.config["profiles"][variant_id]["geometry_safety"],
            )

    def test_no_training_implementation_audit_passed(self):
        self.assertEqual(
            self.audit["status"], "PASS_READY_FOR_VISUAL_REVIEW_AND_TIMING_APPROVAL"
        )
        self.assertEqual(self.audit["scope"]["train_samples"], 2270)
        self.assertEqual(self.audit["scope"]["validation_samples"], 972)
        self.assertEqual(self.audit["scope"]["final_event_references"], 0)
        self.assertEqual(self.audit["scope"]["final_event_source_reads"], 0)
        self.assertTrue(all(value == "PASS" for value in self.audit["checks"].values()))
        self.assertEqual(self.audit["training"]["models_loaded"], 0)
        self.assertEqual(self.audit["training"]["timing_epochs_run"], 0)
        self.assertEqual(self.audit["training"]["scientific_epochs_run"], 0)
        self.assertEqual(self.audit["training"]["candidate_metrics_computed"], 0)

    def test_a03_full_direction_audit_preserves_targets(self):
        crop90 = self.audit["variants"]["Y8-UAV-A03-CROP90"]
        crop80 = self.audit["variants"]["Y8-UAV-A03-CROP80"]
        self.assertEqual(crop90["direction_cells_exhaustively_audited"], 18160)
        self.assertEqual(crop80["direction_cells_exhaustively_audited"], 18160)
        self.assertEqual(crop90["topology_limited_direction_cells"], 1)
        self.assertEqual(crop80["topology_limited_direction_cells"], 5)
        self.assertGreaterEqual(crop90["minimum_selected_retention"], 0.9 - 1e-9)
        self.assertGreaterEqual(crop80["minimum_selected_retention"], 0.8 - 1e-9)
        self.assertEqual(crop90["validation_samples_augmented"], 0)
        self.assertEqual(crop80["validation_samples_augmented"], 0)

    def test_p09_and_a05_full_audits_cover_roles_and_minorities(self):
        for variant_id in ("Y8-UAV-P09-BLUR", "Y8-UAV-P09-ATTENUATED"):
            result = self.audit["variants"][variant_id]
            self.assertEqual(result["samples_audited"], 3242)
            self.assertEqual(result["building_pixel_maximum_absolute_difference"], 0)
            self.assertEqual(result["invalid_rgb_nonblack_pixels"], 0)
            self.assertEqual(set(result["by_class"]), {
                "no damage",
                "minor damage",
                "major damage",
                "destroyed",
            })
        for variant_id in (
            "Y8-UAV-A05-SHADOW10-25",
            "Y8-UAV-A05-SHADOW25-50",
        ):
            result = self.audit["variants"][variant_id]
            self.assertEqual(result["train_parameter_draws_audited"], 6810)
            self.assertEqual(result["validation_samples_augmented"], 0)
            self.assertEqual(set(result["epoch_0_by_class"]), {
                "no damage",
                "minor damage",
                "major damage",
                "destroyed",
            })

    def test_real_yolo_loader_integration_passed_without_model(self):
        self.assertEqual(self.loader_audit["status"], "PASS")
        self.assertEqual(set(self.loader_audit["train_profiles"]), APPROVED_VARIANTS)
        self.assertTrue(
            all(
                value["status"] == "PASS"
                for value in self.loader_audit["train_profiles"].values()
            )
        )
        self.assertEqual(
            self.loader_audit["checks"]["candidate_metrics_computed"], 0
        )
        self.assertEqual(self.loader_audit["checks"]["no_model_loaded"], "PASS")

    def test_p09_preserves_building_and_invalid_pixels(self):
        image = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
        valid = np.ones((16, 16), dtype=bool)
        valid[:2] = False
        image[~valid] = 0
        building = np.zeros((16, 16), dtype=bool)
        building[4:12, 4:12] = True
        for result in (
            blurred_exterior(image, valid, building, 3.0),
            attenuated_exterior(image, valid, building, 0.5),
        ):
            self.assertTrue(np.array_equal(result[valid & building], image[valid & building]))
            self.assertTrue(np.all(result[~valid] == 0))

    def test_a05_draws_are_order_independent_and_within_ranges(self):
        profile = self.config["profiles"]["Y8-UAV-A05-SHADOW10-25"]
        sample_id = "0" * 64
        first = a05_parameters(profile, sample_id, 0)
        second = a05_parameters(profile, sample_id, 0)
        self.assertEqual(first, second)
        self.assertTrue(first["applied"])
        self.assertTrue(0.1 <= first["building_coverage"] <= 0.25)
        self.assertTrue(0.7 <= first["transmission"] <= 0.85)
        self.assertTrue(2.0 <= first["gaussian_radius_px"] <= 4.0)
        image = np.full((16, 16, 3), 180, dtype=np.uint8)
        valid = np.ones((16, 16), dtype=bool)
        valid[:2] = False
        image[~valid] = 0
        building = np.zeros((16, 16), dtype=bool)
        building[4:12, 4:12] = True
        field, _ = shadow_field(
            building & valid,
            first["building_coverage"],
            first["direction_degrees"],
            first["gaussian_radius_px"],
        )
        result = apply_shadow(image, valid, field, first["transmission"])
        self.assertTrue(np.all(result[~valid] == 0))

    def test_profiles_fail_closed_and_convexity_helper_is_correct(self):
        changed = dict(self.config["profiles"]["Y8-UAV-P09-BLUR"])
        changed["gaussian_radius_px"] = 4.0
        with self.assertRaises(FrozenTransformError):
            validate_profile(changed)
        self.assertTrue(polygon_is_convex([(0, 0), (1, 0), (1, 1), (0, 1)]))
        self.assertFalse(
            polygon_is_convex([(0, 0), (2, 0), (1, 0.5), (2, 1), (0, 1)])
        )

    def test_a03_lossless_cache_round_trip(self):
        profile = dict(self.config["profiles"]["Y8-UAV-A03-CROP90"])
        sample_id = "1" * 64
        rendered = {
            "image": np.full((96, 96, 3), 120, dtype=np.uint8),
            "valid": np.ones((96, 96), dtype=bool),
            "normalized_polygon": np.asarray(
                [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
                dtype=np.float32,
            ),
            "parameters": {
                "sample_id": sample_id,
                "epoch": 0,
                "direction": [1, 0],
                "step_source_px": 2,
                "maximum_step_source_px": 4,
                "retention_only_maximum_step_source_px": 5,
                "topology_reduction_source_px": 1,
                "selected_retention": 0.95,
                "retention_at_direction_maximum": 0.9,
                "target_retention": 0.9,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            write_a03_cache_item(directory, profile["variant_id"], rendered)
            profile["source_window_cache_root"] = directory
            loaded = FrozenA03CachedRenderer(profile).render(sample_id, 0)
        self.assertTrue(np.array_equal(loaded["image"], rendered["image"]))
        self.assertTrue(np.array_equal(loaded["valid"], rendered["valid"]))
        self.assertTrue(
            np.array_equal(
                loaded["normalized_polygon"], rendered["normalized_polygon"]
            )
        )
        self.assertEqual(loaded["parameters"], rendered["parameters"])


if __name__ == "__main__":
    unittest.main()
