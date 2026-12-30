import csv
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p09_attenuated import (
    FAMILY,
    PROTOCOL_VERSION,
    P09AttenuatedError,
    VARIANT_ID,
    validate_profile,
)
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import attenuated_exterior
from uavdamage.experiments.yolo.phase11 import run_yolov8_uav_phase11_p09_attenuated_timing as timing
from uavdamage.experiments.yolo.phase11 import run_yolov8_uav_phase11_p09_attenuated_scientific as scientific


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/yolov8_uav_phase11_p09_attenuated.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
STATIC_PATH = ROOT / "reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/no_training_audit.json"
LOADER_PATH = ROOT / "reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/loader_integration_audit.json"
TIMING_PATH = ROOT / "reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/timing_epoch.json"
SUMMARY_PATH = ROOT / "reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/summary.json"
COMPARISON_PATH = ROOT / "reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/comparison_to_b00_seed17.json"
REGISTRY_CONFIG = ROOT / "configs/yolov8_uav_phase11_registry_repeat.json"
MATRIX_PATH = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/candidate_matrix.csv"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class P09AttenuatedNoTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_json(CONFIG_PATH)
        cls.state = load_json(STATE_PATH)
        cls.static = load_json(STATIC_PATH)
        cls.loader = load_json(LOADER_PATH)
        cls.timing = load_json(TIMING_PATH)
        cls.summary = load_json(SUMMARY_PATH)
        cls.comparison = load_json(COMPARISON_PATH)
        cls.registry = load_json(REGISTRY_CONFIG)
        with MATRIX_PATH.open(newline="", encoding="utf-8") as stream:
            cls.matrix = list(csv.DictReader(stream))

    def test_current_candidate_records_owner_closure_and_consumed_runs(self):
        current = self.state["current_candidate"]
        self.assertEqual(current["logical_id"], VARIANT_ID)
        self.assertFalse(current["timing_epoch_authorized"])
        self.assertTrue(current["timing_epoch_completed"])
        self.assertTrue(current["timing_authorization_consumed"])
        self.assertEqual(current["allowed_timing_epochs"], 0)
        self.assertIsNone(current["allowed_timing_seed"])
        self.assertTrue(current["timing_metrics_prohibited"])
        self.assertFalse(current["scientific_training_authorized"])
        self.assertTrue(current["scientific_training_completed"])
        self.assertTrue(current["scientific_authorization_consumed"])
        self.assertTrue(current["scientific_candidate_metrics_may_be_viewed"])
        self.assertEqual(current["allowed_scientific_epochs"], 0)
        self.assertIsNone(current["allowed_scientific_seed"])
        self.assertFalse(current["later_seed_authorized"])
        self.assertFalse(current["repeat_authorized"])
        self.assertFalse(current["final_event_access_authorized"])
        self.assertFalse(current["next_candidate_preparation_authorized"])
        self.assertTrue(current["review_closed"])
        self.assertEqual(current["review_closed_by"], "Miguel")
        self.assertEqual(current["review_closure_date"], "2026-08-18")
        self.assertEqual(current["pipeline_decision"], "REJECT")
        self.assertEqual(current["retained_pipeline_control"], "Y8-UAV-B00")
        self.assertFalse(self.state["next_candidate_locked_until_current_closure"])
        self.assertFalse(self.state["next_candidate_locked_until_miguel_review"])
        closed = next(
            row
            for row in self.state["closed_candidates"]
            if row["logical_id"] == VARIANT_ID
        )
        self.assertEqual(closed["scientific_decision"], "NEEDS FULL DATA — INCONCLUSIVE")
        self.assertEqual(closed["pipeline_decision"], "REJECT")
        self.assertTrue(closed["precision_reviewed_before_closure"])

    def test_timing_runner_is_metric_blind_and_exactly_authorized_scope(self):
        candidate = self.config
        run = timing.build_timing_config(candidate)
        self.assertEqual(run["training"]["epochs"], 1)
        self.assertEqual(run["training"]["seed"], 17)
        self.assertEqual(run["training"]["imgsz"], 96)
        self.assertEqual(run["training"]["batch"], 16)
        self.assertEqual(run["training"]["workers"], 0)
        self.assertFalse(run["training"]["amp"])
        self.assertTrue(run["training"]["deterministic"])
        self.assertTrue(
            all(float(value) == 0.0 for value in run["training"]["augmentation"].values())
        )
        self.assertEqual(run["phase11_augmentation"], candidate["profile"])
        self.assertTrue(run["phase11_candidate"]["model_metrics_prohibited"])
        self.assertFalse(run["phase11_candidate"]["scientific_training_authorized"])
        self.assertFalse(run["phase11_candidate"]["other_seed_authorized"])
        self.assertFalse(run["phase11_candidate"]["other_candidate_authorized"])
        self.assertFalse(run["phase11_candidate"]["final_event_access_authorized"])
        with self.assertRaisesRegex(RuntimeError, "timing status changed"):
            timing.load_candidate()

    def test_timing_result_is_cost_only_and_all_safety_checks_pass(self):
        self.assertEqual(self.timing["status"], "PASS")
        self.assertEqual(self.timing["complete_timing_epochs"], 1)
        self.assertEqual(self.timing["seed"], 17)
        self.assertEqual(self.timing["train_samples"], 2270)
        self.assertEqual(self.timing["validation_samples"], 972)
        self.assertEqual(self.timing["measured_epoch_seconds_including_validation_and_checkpoint"], 103.723)
        self.assertEqual(self.timing["projected_30_epoch_minutes"], 51.8615)
        self.assertEqual(self.timing["time_band"], "WITHIN_TARGET")
        self.assertFalse(self.timing["metrics_extracted_to_timing_report"])
        self.assertFalse(self.timing["metrics_interpreted"])
        self.assertFalse(self.timing["metrics_used_for_scientific_selection"])
        self.assertTrue(all(self.timing["checks"].values()))

    def test_scientific_runner_is_exactly_one_seed17_30_epoch_run(self):
        candidate = self.config
        run = scientific.build_run_config(candidate)
        self.assertEqual(run["experiment_id"], VARIANT_ID)
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["seed"], 17)
        self.assertEqual(run["training"]["imgsz"], 96)
        self.assertEqual(run["training"]["batch"], 16)
        self.assertEqual(run["training"]["workers"], 0)
        self.assertFalse(run["training"]["amp"])
        self.assertTrue(run["training"]["deterministic"])
        self.assertTrue(
            all(float(value) == 0.0 for value in run["training"]["augmentation"].values())
        )
        self.assertEqual(run["phase11_augmentation"], candidate["profile"])
        self.assertFalse(run["phase11_screen"]["keep_allowed"])
        self.assertFalse(run["phase11_screen"]["other_seed_authorized"])
        self.assertFalse(run["phase11_screen"]["repeat_authorized"])
        self.assertFalse(run["phase11_screen"]["next_candidate_preparation_authorized"])
        self.assertTrue(candidate["scientific_candidate_metrics_may_be_viewed"])
        self.assertFalse(candidate["scientific_authorization"]["other_seed_authorized"])
        self.assertFalse(candidate["scientific_authorization"]["repeat_authorized"])
        self.assertFalse(candidate["scientific_authorization"]["other_candidate_authorized"])
        self.assertFalse(candidate["scientific_authorization"]["final_event_access_authorized"])
        self.assertFalse(candidate["scientific_authorization"]["one_seed_keep_allowed"])
        with self.assertRaisesRegex(RuntimeError, "scientific status changed"):
            scientific.load_candidate()

    def test_scientific_control_is_the_complete_b00_seed17_report(self):
        control = scientific.baseline_seed17_metrics()
        self.assertAlmostEqual(control["equal_source_macro_f1"], 0.5040771902157655)
        self.assertAlmostEqual(control["major_recall"], 0.4855072463768116)
        self.assertAlmostEqual(control["destroyed_recall"], 0.7666666666666667)
        self.assertEqual(control["dangerous_false_negative_count"], 77)
        self.assertEqual(len(control["source_macro_f1"]), 5)
        self.assertEqual(len(control["class_metrics"]), 4)

    def test_scientific_result_is_complete_and_reporting_recovery_did_not_rerun(self):
        self.assertEqual(self.summary["status"], "COMPLETE")
        self.assertTrue(all(self.summary["checks"].values()))
        self.assertEqual(self.summary["training"]["epochs"], 30)
        self.assertEqual(self.comparison["status"], "PASS")
        self.assertEqual(self.comparison["decision"], "NEEDS FULL DATA — INCONCLUSIVE")
        self.assertFalse(self.comparison["keep_allowed"])
        candidate_classes = self.comparison["candidate_metrics"]["class_metrics"]
        baseline_classes = self.comparison["baseline_seed17_metrics"]["class_metrics"]
        self.assertGreater(
            candidate_classes["major damage"]["precision"],
            baseline_classes["major damage"]["precision"],
        )
        self.assertLess(
            candidate_classes["major damage"]["recall"],
            baseline_classes["major damage"]["recall"],
        )
        self.assertLess(
            candidate_classes["major damage"]["f1"],
            baseline_classes["major damage"]["f1"],
        )
        self.assertEqual(self.comparison["candidate_minus_b00"]["dangerous_false_negative_count"], 5)
        self.assertLess(self.comparison["candidate_minus_b00"]["major_recall"], -0.05)
        self.assertGreater(self.comparison["candidate_minus_b00"]["destroyed_recall"], 0.05)
        recovery = self.config["scientific_reporting_recovery"]
        self.assertEqual(recovery["status"], "PASS")
        self.assertFalse(recovery["training_repeated"])
        self.assertFalse(recovery["checkpoint_inference_repeated"])
        self.assertFalse(recovery["model_loaded"])
        self.assertEqual(recovery["epochs_run"], 0)
        with self.assertRaisesRegex(
            RuntimeError, "not in the registered reporting-failure state"
        ):
            scientific.load_reporting_recovery(scientific.DEFAULT_CONFIG)

    def test_profile_is_exact_and_fails_closed(self):
        profile = validate_profile(self.config["profile"])
        self.assertEqual(profile["variant_id"], VARIANT_ID)
        self.assertEqual(profile["family"], FAMILY)
        self.assertEqual(profile["protocol_version"], PROTOCOL_VERSION)
        self.assertEqual(profile["exterior_multiplier"], 0.5)
        self.assertEqual(profile["building_geometry_source"], "hash_frozen_yolo_label")
        changed = dict(profile)
        changed["exterior_multiplier"] = 0.6
        with self.assertRaises(P09AttenuatedError):
            validate_profile(changed)

    def test_transform_preserves_building_and_invalid_pixels(self):
        image = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
        valid = np.ones((16, 16), dtype=bool)
        valid[:2] = False
        image[~valid] = 0
        building = np.zeros((16, 16), dtype=bool)
        building[4:12, 4:12] = True
        result = attenuated_exterior(image, valid, building, 0.5)
        self.assertTrue(np.array_equal(result[valid & building], image[valid & building]))
        self.assertTrue(np.all(result[~valid] == 0))
        exterior = valid & ~building
        expected = np.rint(image[exterior].astype(np.float64) * 0.5).astype(np.uint8)
        self.assertTrue(np.array_equal(result[exterior], expected))

    def test_static_audit_covers_population_roles_and_minorities(self):
        self.assertEqual(
            self.static["status"],
            "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        )
        self.assertEqual(self.static["scope"]["samples"], 3242)
        self.assertEqual(self.static["scope"]["train"], 2270)
        self.assertEqual(self.static["scope"]["validation"], 972)
        self.assertEqual(self.static["scope"]["final_event_references"], 0)
        effect = self.static["effect"]
        self.assertEqual(effect["changed_samples"], 3173)
        self.assertEqual(effect["changed_severe_samples"], 741)
        self.assertEqual(effect["severe_samples"], 757)
        self.assertEqual(effect["building_rgb_maximum_absolute_difference"], 0)
        self.assertEqual(effect["invalid_rgb_nonblack_pixels"], 0)
        self.assertAlmostEqual(effect["exterior_luminance_ratio"]["median"], 0.5, places=4)
        self.assertEqual(effect["by_class"]["major damage"]["samples"], 460)
        self.assertEqual(effect["by_class"]["destroyed"]["samples"], 297)
        self.assertEqual(self.static["execution"]["models_loaded"], 0)
        self.assertEqual(self.static["execution"]["timing_epochs_run"], 0)
        self.assertEqual(self.static["execution"]["scientific_epochs_run"], 0)

    def test_real_loader_uses_exact_label_and_preserves_targets(self):
        self.assertEqual(self.loader["status"], "PASS")
        for role in ("TRAIN", "VALIDATION"):
            result = self.loader["roles"][role]
            self.assertEqual(result["samples"], 20)
            self.assertEqual(result["changed_samples"], 20)
            self.assertTrue(result["targets_bit_exact_to_b00"])
            self.assertTrue(result["candidate_rgb_bit_exact_to_direct_exact_label_transform"])
            self.assertEqual(result["building_rgb_maximum_absolute_difference"], 0)
            self.assertEqual(result["invalid_rgb_nonblack_pixels"], 0)
        self.assertEqual(
            self.loader["roles"]["TRAIN"]["legacy_float32_resampled_geometry_mismatch_samples"],
            20,
        )
        self.assertEqual(
            self.loader["roles"]["VALIDATION"]["legacy_float32_resampled_geometry_mismatch_samples"],
            19,
        )
        self.assertEqual(self.loader["checks"]["no_model_loaded"], "PASS")
        self.assertEqual(self.loader["checks"]["no_epoch_started"], "PASS")
        self.assertEqual(self.loader["checks"]["candidate_metrics_computed"], 0)

    def test_shared_inputs_and_reports_retain_hashes(self):
        dataset = self.config["dataset"]
        self.assertEqual(
            sha256_file(ROOT / dataset["materialized_manifest"]),
            dataset["expected_materialized_manifest_sha256"],
        )
        for path_key, hash_key in (
            ("visual_manifest", "expected_visual_manifest_sha256"),
            ("parameter_proposals", "expected_parameter_proposals_sha256"),
            ("final_event_seal", "expected_final_event_seal_sha256"),
        ):
            self.assertEqual(
                sha256_file(ROOT / self.config["shared_evidence"][path_key]),
                self.config["shared_evidence"][hash_key],
            )

    def test_registry_records_candidate_specific_v2_gate(self):
        row = next(
            row
            for row in self.registry["families"]["UAV-P09"]["variants"]
            if row["logical_id"] == VARIANT_ID
        )
        self.assertEqual(
            row["preparation_state"],
            "CLOSED_NO_LATER_SEEDS_RETAIN_B00_REJECT_ATTENUATION",
        )
        matrix_row = next(row for row in self.matrix if row["logical_id"] == VARIANT_ID)
        self.assertEqual(
            matrix_row["audited_preparation_state"],
            "CLOSED_NO_LATER_SEEDS_RETAIN_B00_REJECT_ATTENUATION",
        )
        self.assertEqual(matrix_row["cost_gate"], "SCIENTIFIC_SEED17_COMPLETE_CLOSED")
        self.assertEqual(matrix_row["scientific_training_authorized"], "False")
        self.assertEqual(matrix_row["result_decision"], "NEEDS FULL DATA — INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
