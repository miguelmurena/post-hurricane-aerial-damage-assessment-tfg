import csv
import json
import unittest
from pathlib import Path

import numpy as np

from uavdamage.experiments.yolo.phase11.prepare_yolov8_uav_phase11_parameter_proposals import (
    apply_shadow,
    attenuated_exterior,
    blurred_exterior,
    shadow_field,
)


ROOT = Path(__file__).resolve().parents[1]
REGISTRY_CONFIG = ROOT / "configs/yolov8_uav_phase11_registry_repeat.json"
PROPOSAL_CONFIG = ROOT / "configs/yolov8_uav_phase11_parameter_proposals.json"
REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/parameter_proposals.json"
GROUPS = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/parameter_proposal_group_summary.csv"


class Phase11ParameterProposalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(PROPOSAL_CONFIG.read_text(encoding="utf-8"))
        cls.report = json.loads(REPORT.read_text(encoding="utf-8"))
        with GROUPS.open("r", encoding="utf-8", newline="") as handle:
            cls.groups = list(csv.DictReader(handle))

    def test_audit_uses_train_only_and_no_candidate_results(self):
        self.assertEqual(self.config["status"], "APPROVED_FROZEN")
        self.assertEqual(
            self.report["status"],
            "APPROVED_FROZEN_IMPLEMENTATION_AUDIT_PASS_REQUIRES_TIMING_APPROVAL",
        )
        self.assertEqual(len(self.config["approval"]["approved_variants"]), 6)
        self.assertEqual(
            self.report["approval"]["approved_variants"],
            self.config["approval"]["approved_variants"],
        )
        self.assertEqual(self.report["scope"]["role"], "TRAIN only")
        self.assertEqual(self.report["scope"]["samples"], 2270)
        self.assertEqual(self.report["scope"]["validation_samples_read"], 0)
        self.assertEqual(self.report["scope"]["final_event_references"], 0)
        self.assertEqual(self.report["scope"]["final_event_source_reads"], 0)
        self.assertFalse(self.report["candidate_results_viewed"])
        self.assertFalse(self.report["scientific_training_authorized"])
        self.assertFalse(self.report["timing_epoch_authorized"])

    def test_p09_smallest_passing_blur_and_half_attenuation_are_proposed(self):
        p09 = self.report["proposals"]["UAV-P09"]
        blur = p09["blur"]
        self.assertFalse(blur["candidates"]["1.5"]["passes_predeclared_rule"])
        self.assertTrue(blur["candidates"]["3.0"]["passes_predeclared_rule"])
        self.assertTrue(blur["candidates"]["5.0"]["passes_predeclared_rule"])
        self.assertEqual(blur["recommended_gaussian_radius_px"], 3.0)
        self.assertEqual(blur["recommendation_status"], "APPROVED_FROZEN")
        self.assertEqual(self.config["UAV-P09"]["blur"]["approved_gaussian_radius_px"], 3.0)
        self.assertEqual(blur["metric_eligible_samples"], 2268)
        self.assertEqual(blur["building_pixel_maximum_absolute_difference"], 0)
        attenuation = p09["attenuation"]
        self.assertEqual(attenuation["recommended_exterior_multiplier"], 0.5)
        self.assertEqual(attenuation["recommendation_status"], "APPROVED_FROZEN")
        self.assertAlmostEqual(
            attenuation["candidates"]["0.5"]["overall_median_exterior_luminance_ratio"],
            0.5,
            places=4,
        )
        self.assertEqual(attenuation["building_pixel_maximum_absolute_difference"], 0)

    def test_a03_is_adaptive_and_guarantees_b00_visible_retention(self):
        a03 = self.report["proposals"]["UAV-A03"]
        self.assertIn("B00-visible", a03["proposal"]["maximum_step"])
        self.assertEqual(a03["proposal"]["validation_augmentation"], "none")
        self.assertEqual(a03["review_status"], "APPROVED_FROZEN")
        self.assertGreaterEqual(
            a03["audit"]["crop90"]["minimum_observed_retention_at_direction_specific_maximum"],
            0.9 - 1e-9,
        )
        self.assertGreaterEqual(
            a03["audit"]["crop80"]["minimum_observed_retention_at_direction_specific_maximum"],
            0.8 - 1e-9,
        )
        self.assertGreater(
            a03["audit"]["crop80"]["median_of_sample_median_direction_max_step_fraction"],
            a03["audit"]["crop90"]["median_of_sample_median_direction_max_step_fraction"],
        )

    def test_a05_proxy_is_not_mislabeled_as_observed_shadow(self):
        a05 = self.report["proposals"]["UAV-A05"]
        self.assertEqual(
            a05["variants"]["Y8-UAV-A05-SHADOW-OBSERVED"]["review_status"],
            "BLOCKED_PROXY_CANNOT_IDENTIFY_REAL_SHADOWS",
        )
        self.assertEqual(
            a05["audit"]["observed_condition_status"],
            "BLOCKED_PROXY_CANNOT_IDENTIFY_REAL_SHADOWS",
        )
        self.assertEqual(
            a05["variants"]["Y8-UAV-A05-SHADOW10-25"]["review_status"],
            "APPROVED_FROZEN",
        )
        self.assertEqual(
            a05["variants"]["Y8-UAV-A05-SHADOW25-50"]["review_status"],
            "APPROVED_FROZEN",
        )
        label_groups = {row["label"] for row in self.groups if row["source_file"] == "ALL"}
        self.assertEqual(
            label_groups,
            {"ALL", "no damage", "minor damage", "major damage", "destroyed"},
        )

    def test_no_training_download_or_install_was_used(self):
        self.assertEqual(self.report["training"]["scientific_runs_started"], 0)
        self.assertEqual(self.report["training"]["timing_epochs_run"], 0)
        self.assertEqual(self.report["external_actions"]["downloads"], 0)
        self.assertEqual(self.report["external_actions"]["dependency_installs"], 0)
        self.assertEqual(self.report["external_actions"]["external_services_accessed"], 0)


class Phase11ParameterUnitTests(unittest.TestCase):
    def test_user_approved_preparation_decisions_are_recorded(self):
        registry = json.loads(REGISTRY_CONFIG.read_text(encoding="utf-8"))
        decisions = registry["approved_pretraining_decisions"]
        self.assertEqual(decisions["approval_date"], "2026-08-11")
        self.assertTrue(decisions["UAV-P00"]["filter_train_and_validation"])
        self.assertIn("972", decisions["UAV-P00"]["validation_action"])
        self.assertEqual(
            decisions["UAV-P07"]["registered_train_gsd_augmentation_cm_per_pixel"],
            [2.0, 6.0],
        )
        self.assertFalse(decisions["UAV-P07"]["extend_to_13_cm_per_pixel_in_this_repetition"])
        self.assertEqual(decisions["UAV-M01"]["state"], "BLOCKED_NO_LOCAL_MATCHED_DSM")
        self.assertFalse(decisions["UAV-M01"]["download_authorized"])

    def test_transforms_preserve_building_and_invalid_pixels_as_declared(self):
        image = np.full((16, 16, 3), 160, dtype=np.uint8)
        valid = np.ones((16, 16), dtype=bool)
        valid[:2, :] = False
        image[~valid] = 0
        building = np.zeros((16, 16), dtype=bool)
        building[4:12, 4:12] = True
        blurred = blurred_exterior(image, valid, building, 3.0)
        attenuated = attenuated_exterior(image, valid, building, 0.5)
        self.assertTrue(np.array_equal(blurred[building], image[building]))
        self.assertTrue(np.array_equal(attenuated[building], image[building]))
        self.assertTrue(np.all(blurred[~valid] == 0))
        self.assertTrue(np.all(attenuated[~valid] == 0))
        field, achieved = shadow_field(building, 0.25, 45.0, 2.0)
        shadowed = apply_shadow(image, valid, field, 0.7)
        self.assertTrue(0.20 <= achieved <= 0.30)
        self.assertTrue(np.all(shadowed[~valid] == 0))



if __name__ == "__main__":
    unittest.main()
