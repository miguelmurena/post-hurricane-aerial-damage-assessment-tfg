import json
import unittest
from pathlib import Path

import numpy as np

from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import (
    PROTOCOL_VERSION,
    REGISTERED_SEEDS,
    AdvisorAugmentationError,
    apply_gaussian_noise,
    deterministic_rng,
    flip_parameters,
    noise_parameters,
    rotation_matrix,
    rotation_parameters,
    safe_rotation_scale,
    transform_points,
    validate_profile,
)
from uavdamage.experiments.yolo.run_yolov8_uav_phase9_baseline import augmentation_profile
from uavdamage.experiments.yolo.confirmation.run_yolov8_uav_advisor_flips_scientific import (
    build_run_config,
    load_candidate,
)
from uavdamage.experiments.yolo.confirmation.run_yolov8_uav_advisor_rot3_timing import (
    build_timing_config as build_rot3_timing_config,
    load_candidate as load_rot3_timing_candidate,
)
from uavdamage.experiments.yolo.confirmation.run_yolov8_uav_advisor_rot3_scientific import (
    build_run_config as build_rot3_scientific_run_config,
    load_candidate as load_rot3_scientific_candidate,
)
from uavdamage.experiments.yolo.confirmation.run_yolov8_uav_advisor_rot3_later_seeds import (
    load_candidate as load_rot3_later_seed_candidate,
    runtime_candidate as build_rot3_later_seed_runtime_candidate,
)
from uavdamage.experiments.yolo.confirmation.run_yolov8_uav_advisor_gaussian_timing import (
    build_timing_config as build_gaussian_timing_config,
)
from uavdamage.experiments.yolo.confirmation.run_yolov8_uav_advisor_gaussian_scientific import (
    build_run_config as build_gaussian_scientific_config,
    load_candidate as load_gaussian_scientific_candidate,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_advisor_augmentations.json"
AUDIT = ROOT / "reports/yolov8_uav/Y8-UAV-ADVISOR-AUGMENTATIONS-v1/no_training_audit.json"
LOADER_AUDIT = ROOT / "reports/yolov8_uav/Y8-UAV-ADVISOR-AUGMENTATIONS-v1/loader_integration_audit.json"
FLIPS_TIMING_CONFIG = ROOT / "configs/yolov8_uav_advisor_flips_timing.json"
FLIPS_TIMING_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/timing_epoch.json"
FLIPS_SCIENTIFIC_CONFIG = ROOT / "configs/yolov8_uav_advisor_flips_scientific.json"
FLIPS_SEED29_CONFIG = ROOT / "configs/yolov8_uav_advisor_flips_seed29_scientific.json"
FLIPS_SEED43_CONFIG = ROOT / "configs/yolov8_uav_advisor_flips_seed43_scientific.json"
FLIPS_TWO_SEED_REPORT = (
    ROOT
    / "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/two_seed_interim_comparison.json"
)
FLIPS_THREE_SEED_REPORT = (
    ROOT
    / "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/three_seed_comparison.json"
)
ROT3_TIMING_CONFIG = ROOT / "configs/yolov8_uav_advisor_rot3_timing.json"
ROT3_TIMING_REPORT = (
    ROOT / "reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/timing_epoch.json"
)
ROT3_SCIENTIFIC_CONFIG = ROOT / "configs/yolov8_uav_advisor_rot3_scientific.json"
ROT3_SCIENTIFIC_SUMMARY = ROOT / "reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/summary.json"
ROT3_SCIENTIFIC_COMPARISON = (
    ROOT / "reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/comparison_to_r160_seed17.json"
)
ROT3_LATER_SEEDS_CONFIG = ROOT / "configs/yolov8_uav_advisor_rot3_later_seeds.json"
ROT3_THREE_SEED_REPORT = (
    ROOT / "reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/three_seed_comparison.json"
)
GAUSSIAN_TIMING_CONFIG = ROOT / "configs/yolov8_uav_advisor_gaussian_timing.json"
GAUSSIAN_TIMING_REPORT = (
    ROOT / "reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/timing_epoch.json"
)
GAUSSIAN_SCIENTIFIC_CONFIG = (
    ROOT / "configs/yolov8_uav_advisor_gaussian_scientific.json"
)
GAUSSIAN_SCIENTIFIC_SUMMARY = (
    ROOT / "reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/summary.json"
)
GAUSSIAN_SCIENTIFIC_COMPARISON = (
    ROOT
    / "reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/comparison_to_r160_seed17.json"
)
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"


class AdvisorAugmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.audit = json.loads(AUDIT.read_text(encoding="utf-8"))
        cls.loader_audit = json.loads(LOADER_AUDIT.read_text(encoding="utf-8"))

    def test_exactly_three_candidates_are_frozen_without_execution(self):
        self.assertEqual(self.config["protocol_version"], PROTOCOL_VERSION)
        self.assertEqual(
            set(self.config["profiles"]),
            {
                "Y8-UAV-A01-FLIPS-HV-R160",
                "Y8-UAV-A01-ROT3-R160",
                "Y8-UAV-A07-GAUSSIAN-R160",
            },
        )
        self.assertFalse(self.config["external_search_authorized"])
        self.assertFalse(self.config["timing_epoch_authorized"])
        self.assertFalse(self.config["scientific_training_authorized"])
        self.assertFalse(self.config["final_event_access_authorized"])
        for profile in self.config["profiles"].values():
            self.assertEqual(validate_profile(profile)["application_scope"], "train_only")

    def test_transform_seed_ladder_includes_registered_phase12_confirmation(self):
        self.assertEqual(REGISTERED_SEEDS, (17, 29, 43, 59, 71))
        profile = dict(self.config["profiles"]["Y8-UAV-A01-FLIPS-HV-R160"])
        for seed in REGISTERED_SEEDS:
            profile["seed"] = seed
            self.assertEqual(validate_profile(profile)["seed"], seed)

    def test_noise_level_is_single_mild_and_train_selected(self):
        profile = self.config["profiles"]["Y8-UAV-A07-GAUSSIAN-R160"]
        selection = self.audit["noise_train_only_selection"]
        self.assertEqual(profile["sigma_uint8"], 2)
        self.assertEqual(selection["selected_sigma_uint8"], 2)
        self.assertEqual(selection["train_images_with_estimate"], 2270)
        self.assertEqual(selection["validation_images_read_for_selection"], 0)
        self.assertEqual(selection["final_event_images_read_for_selection"], 0)
        self.assertEqual(self.audit["parameter_distribution"]["noise"]["sigma_values"], [2])

    def test_safe_rotation_keeps_the_full_square_inside(self):
        self.assertGreaterEqual(safe_rotation_scale(3.0), 0.95)
        corners = np.asarray([[0.0, 0.0], [160.0, 0.0], [160.0, 160.0], [0.0, 160.0]])
        for angle in (-3.0, 3.0):
            matrix, scale = rotation_matrix(160, angle)
            transformed = transform_points(corners, matrix)
            self.assertGreaterEqual(float(transformed.min()), -1e-9)
            self.assertLessEqual(float(transformed.max()), 160.0 + 1e-9)
            self.assertGreaterEqual(scale, 0.95)
        geometry = self.audit["geometry_and_alpha"]
        self.assertEqual(geometry["rotation_clipped_polygon_count"], 0)
        self.assertEqual(geometry["by_class"]["major damage"]["rotation_clipped"], 0)
        self.assertEqual(geometry["by_class"]["destroyed"]["rotation_clipped"], 0)

    def test_random_parameters_are_order_independent(self):
        sample_id = "a" * 64
        profiles = self.config["profiles"]
        self.assertEqual(
            flip_parameters(profiles["Y8-UAV-A01-FLIPS-HV-R160"], sample_id, 4),
            flip_parameters(profiles["Y8-UAV-A01-FLIPS-HV-R160"], sample_id, 4),
        )
        first_rotation = rotation_parameters(
            profiles["Y8-UAV-A01-ROT3-R160"], sample_id, 4
        )
        second_rotation = rotation_parameters(
            profiles["Y8-UAV-A01-ROT3-R160"], sample_id, 4
        )
        self.assertEqual(first_rotation["angle_degrees"], second_rotation["angle_degrees"])
        self.assertTrue(np.array_equal(first_rotation["matrix"], second_rotation["matrix"]))
        self.assertEqual(
            noise_parameters(profiles["Y8-UAV-A07-GAUSSIAN-R160"], sample_id, 4),
            noise_parameters(profiles["Y8-UAV-A07-GAUSSIAN-R160"], sample_id, 4),
        )

    def test_gaussian_noise_preserves_invalid_black_pixels(self):
        profile = self.config["profiles"]["Y8-UAV-A07-GAUSSIAN-R160"]
        image = np.full((16, 16, 3), 120, dtype=np.uint8)
        valid = np.ones((16, 16), dtype=bool)
        valid[:3] = False
        image[~valid] = 0
        first = apply_gaussian_noise(
            image,
            valid,
            2,
            deterministic_rng(profile, "b" * 64, 0, "test"),
        )
        second = apply_gaussian_noise(
            image,
            valid,
            2,
            deterministic_rng(profile, "b" * 64, 0, "test"),
        )
        self.assertTrue(np.array_equal(first, second))
        self.assertTrue(np.all(first[~valid] == 0))
        self.assertTrue(np.any(first[valid] != image[valid]))

    def test_static_and_real_loader_audits_pass_without_model(self):
        self.assertEqual(self.audit["status"], "PASS_VISUAL_APPROVED_NO_TRAINING")
        self.assertTrue(all(self.audit["checks"].values()))
        self.assertEqual(
            self.audit["visual"]["owner_visual_review"]["status"], "APPROVED"
        )
        self.assertEqual(
            self.audit["split_protocol_decision"]["status"],
            "RESOLVED_BY_MIGUEL_RETAIN_FROZEN_WITHIN_SOURCE_SPLIT",
        )
        self.assertEqual(self.audit["scope"]["train"], 2270)
        self.assertEqual(self.audit["scope"]["validation"], 972)
        self.assertEqual(self.audit["scope"]["models_loaded"], 0)
        self.assertEqual(self.audit["scope"]["timing_epochs_run"], 0)
        self.assertEqual(self.audit["scope"]["scientific_epochs_run"], 0)
        self.assertEqual(self.loader_audit["status"], "PASS")
        self.assertTrue(self.loader_audit["checks"]["validation_bit_exact_to_r160"])
        self.assertEqual(self.loader_audit["checks"]["candidate_metrics_computed"], 0)

    def test_shared_runner_registers_each_advisor_profile(self):
        for profile in self.config["profiles"].values():
            run = {"phase": 11, "phase11_augmentation": profile}
            self.assertEqual(augmentation_profile(run), profile)

    def test_profiles_fail_closed_if_a_frozen_parameter_changes(self):
        changed = dict(self.config["profiles"]["Y8-UAV-A01-ROT3-R160"])
        changed["maximum_absolute_degrees"] = 5.0
        with self.assertRaises(AdvisorAugmentationError):
            validate_profile(changed)
        changed = dict(self.config["profiles"]["Y8-UAV-A01-FLIPS-HV-R160"])
        changed["seed"] = 5
        with self.assertRaises(AdvisorAugmentationError):
            validate_profile(changed)

    def test_flips_timing_is_complete_and_does_not_unlock_science(self):
        config = json.loads(FLIPS_TIMING_CONFIG.read_text(encoding="utf-8"))
        report = json.loads(FLIPS_TIMING_REPORT.read_text(encoding="utf-8"))
        self.assertEqual(config["status"], "TIMING_EPOCH_COMPLETE_WAITING_MIGUEL_TIME_REVIEW")
        self.assertTrue(config["timing_authorization_consumed"])
        self.assertFalse(config["timing_epoch_authorized"])
        self.assertTrue(config["timing_epoch_completed"])
        self.assertFalse(config["scientific_training_authorized"])
        self.assertFalse(config["repeat_authorized"])
        self.assertEqual(report["complete_timing_epochs"], 1)
        self.assertTrue(all(report["checks"].values()))
        self.assertFalse(report["metrics_extracted_to_timing_report"])
        self.assertFalse(report["metrics_interpreted"])
        self.assertFalse(report["scientific_training_completed"])

    def test_flips_scientific_runner_preserves_the_authorized_scope(self):
        config = json.loads(FLIPS_SCIENTIFIC_CONFIG.read_text(encoding="utf-8"))
        run = build_run_config(config)
        authorization = config["scientific_authorization"]
        self.assertEqual(run["experiment_id"], "Y8-UAV-A01-FLIPS-HV-R160")
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["imgsz"], 160)
        self.assertEqual(run["training"]["seed"], 17)
        self.assertEqual(run["phase11_augmentation"], config["profile"])
        self.assertFalse(run["phase11_candidate"]["model_metrics_prohibited"])
        self.assertFalse(authorization["retry_authorized"])
        self.assertFalse(authorization["other_seed_authorized"])
        self.assertFalse(authorization["other_candidate_authorized"])
        self.assertFalse(authorization["rotation_candidate_authorized"])
        self.assertFalse(authorization["gaussian_candidate_authorized"])
        self.assertFalse(authorization["final_event_access_authorized"])

        interim = json.loads(FLIPS_TWO_SEED_REPORT.read_text(encoding="utf-8"))
        self.assertEqual(interim["seeds_completed"], [17, 29])
        self.assertEqual(interim["paired_seed_wins"], 2)
        self.assertFalse(interim["three_seed_screen_complete"])
        self.assertFalse(interim["keep_allowed"])
        self.assertEqual(interim["two_seed_interim_decision"], "NEEDS FULL DATA — INCONCLUSIVE")
        self.assertGreater(
            interim["mean_candidate_minus_control"]["source_balanced_macro_f1"],
            interim["registered_strong_boundary"],
        )
        self.assertFalse(authorization["one_seed_keep_allowed"])

    def test_flips_seed29_completed_without_unlocking_another_follow_up(self):
        config = json.loads(FLIPS_SEED29_CONFIG.read_text(encoding="utf-8"))
        run = build_run_config(config)
        authorization = config["scientific_authorization"]
        self.assertEqual(run["experiment_id"], "Y8-UAV-A01-FLIPS-HV-R160")
        self.assertEqual(run["run_id"], "Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed29")
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["imgsz"], 160)
        self.assertEqual(run["training"]["seed"], 29)
        self.assertEqual(run["phase11_augmentation"]["seed"], 29)
        self.assertEqual(
            config["control"]["summary"],
            "reports/yolov8_uav/Y8-UAV-R160/seed29/summary.json",
        )
        self.assertTrue(config["later_seed_authorized"])
        self.assertEqual(config["status"], "SCIENTIFIC_SEED29_COMPLETE_WAITING_MIGUEL_REVIEW")
        self.assertTrue(config["scientific_authorization_consumed"])
        self.assertTrue(config["scientific_training_completed"])
        self.assertFalse(config["scientific_training_authorized"])
        self.assertEqual(config["completed_scientific_seeds"], [17, 29])
        with self.assertRaisesRegex(RuntimeError, "status changed"):
            load_candidate(FLIPS_SEED29_CONFIG)
        self.assertFalse(authorization["seed_43_authorized"])
        self.assertFalse(authorization["retry_authorized"])
        self.assertFalse(authorization["other_candidate_authorized"])
        self.assertFalse(authorization["rotation_candidate_authorized"])
        self.assertFalse(authorization["gaussian_candidate_authorized"])
        self.assertFalse(authorization["final_event_access_authorized"])

    def test_flips_seed43_completed_without_unlocking_another_follow_up(self):
        config = json.loads(FLIPS_SEED43_CONFIG.read_text(encoding="utf-8"))
        run = build_run_config(config)
        authorization = config["scientific_authorization"]
        self.assertEqual(run["experiment_id"], "Y8-UAV-A01-FLIPS-HV-R160")
        self.assertEqual(run["run_id"], "Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed43")
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["imgsz"], 160)
        self.assertEqual(run["training"]["seed"], 43)
        self.assertEqual(run["phase11_augmentation"]["seed"], 43)
        self.assertEqual(
            config["control"]["summary"],
            "reports/yolov8_uav/Y8-UAV-R160/seed43/summary.json",
        )
        self.assertEqual(config["completed_scientific_seeds"], [17, 29, 43])
        self.assertTrue(config["later_seed_authorized"])
        self.assertFalse(config["scientific_training_authorized"])
        self.assertTrue(config["scientific_authorization_consumed"])
        self.assertTrue(config["scientific_training_completed"])
        self.assertEqual(
            config["status"],
            "SCIENTIFIC_SEED43_COMPLETE_THREE_SEED_SCREEN_AGGREGATED_WAITING_MIGUEL_REVIEW",
        )
        with self.assertRaisesRegex(RuntimeError, "status changed"):
            load_candidate(FLIPS_SEED43_CONFIG)
        self.assertTrue(authorization["seed_43_authorized"])
        self.assertFalse(authorization["seed_59_and_71_authorized"])
        self.assertFalse(authorization["retry_authorized"])
        self.assertFalse(authorization["other_seed_authorized"])
        self.assertFalse(authorization["other_candidate_authorized"])
        self.assertFalse(authorization["rotation_candidate_authorized"])
        self.assertFalse(authorization["gaussian_candidate_authorized"])
        self.assertFalse(authorization["final_event_access_authorized"])

    def test_flips_three_seed_screen_is_strong_but_cannot_keep(self):
        report = json.loads(FLIPS_THREE_SEED_REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["all_scientific_checks_pass"])
        self.assertEqual(report["seeds"], [17, 29, 43])
        self.assertTrue(report["three_seed_screen_complete"])
        self.assertEqual(report["paired_seed_wins"], 3)
        self.assertEqual(report["source_heterogeneity"]["mean_nonnegative_source_count"], 4)
        self.assertGreater(
            report["mean_candidate_minus_control"]["classification"][
                "equal_source_macro_f1"
            ]["delta"],
            report["registered_strong_boundary"],
        )
        self.assertGreater(
            report["mean_candidate_minus_control"]["class_metrics"]["major damage"][
                "recall"
            ]["delta"],
            0.0,
        )
        self.assertGreater(
            report["mean_candidate_minus_control"]["class_metrics"]["destroyed"][
                "recall"
            ]["delta"],
            0.0,
        )
        self.assertLess(
            report["mean_candidate_minus_control"]["segmentation"][
                "building_coverage"
            ]["delta"],
            0.0,
        )
        self.assertEqual(
            report["scientific_decision"],
            "NEEDS FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION",
        )
        self.assertFalse(report["keep_allowed"])
        self.assertFalse(report["five_seed_confirmation_completed"])
        self.assertFalse(report["seeds_59_and_71_authorized"])

    def test_rot3_three_seed_screen_is_preserved_after_gaussian_activation(self):
        config = json.loads(ROT3_TIMING_CONFIG.read_text(encoding="utf-8"))
        report = json.loads(ROT3_TIMING_REPORT.read_text(encoding="utf-8"))
        state = json.loads(STATE.read_text(encoding="utf-8"))
        self.assertEqual(config["candidate_id"], "Y8-UAV-A01-ROT3-R160")
        self.assertEqual(
            config["status"],
            "TIMING_EPOCH_COMPLETE_WAITING_MIGUEL_TIME_REVIEW",
        )
        self.assertFalse(config["timing_epoch_authorized"])
        self.assertTrue(config["timing_authorization_consumed"])
        self.assertTrue(config["timing_epoch_completed"])
        self.assertEqual(config["timing_authorization"]["approved_by"], "Miguel")
        self.assertEqual(config["timing_authorization"]["epochs"], 1)
        self.assertTrue(config["timing_authorization"]["metrics_prohibited"])
        self.assertFalse(config["timing_authorization"]["retry_authorized"])
        self.assertFalse(config["scientific_training_authorized"])
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["complete_timing_epochs"], 1)
        self.assertFalse(report["metrics_extracted_to_timing_report"])
        self.assertFalse(report["metrics_interpreted"])
        self.assertFalse(report["scientific_training_completed"])
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(
            state["current_candidate_previous_rot3"]["logical_id"],
            config["candidate_id"],
        )
        self.assertEqual(
            state["status"],
            "B00_SEED71_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW",
        )
        previous = state["current_candidate_previous_rot3"]
        self.assertFalse(previous["scientific_training_authorized"])
        self.assertTrue(previous["scientific_authorization_consumed"])
        self.assertTrue(previous["scientific_training_completed"])
        self.assertEqual(
            previous["completed_scientific_seeds"],
            [17, 29, 43],
        )
        self.assertEqual(
            previous["config"],
            "configs/yolov8_uav_advisor_rot3_later_seeds.json",
        )
        self.assertEqual(
            state["current_candidate_previous_flips"]["scientific_decision"],
            "NEEDS FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION",
        )
        self.assertFalse(
            previous["flips_disposition"][
                "five_seed_confirmation_authorized"
            ]
        )

    def test_gaussian_timing_evidence_remains_frozen_after_scientific_authorization(self):
        config = json.loads(GAUSSIAN_TIMING_CONFIG.read_text(encoding="utf-8"))
        report = json.loads(GAUSSIAN_TIMING_REPORT.read_text(encoding="utf-8"))
        state = json.loads(STATE.read_text(encoding="utf-8"))
        gaussian = state["current_candidate_previous_gaussian"]
        run = build_gaussian_timing_config(config)
        profile = run["phase11_augmentation"]
        self.assertEqual(config["candidate_id"], "Y8-UAV-A07-GAUSSIAN-R160")
        self.assertEqual(
            config["status"],
            "TIMING_EPOCH_COMPLETE_WAITING_MIGUEL_TIME_REVIEW",
        )
        self.assertFalse(config["timing_epoch_authorized"])
        self.assertTrue(config["timing_authorization_consumed"])
        self.assertTrue(config["timing_epoch_completed"])
        self.assertEqual(config["timing_authorization"]["approved_by"], "Miguel")
        self.assertFalse(config["scientific_training_authorized"])
        self.assertEqual(gaussian["logical_id"], config["candidate_id"])
        self.assertEqual(
            gaussian["config"],
            GAUSSIAN_SCIENTIFIC_CONFIG.relative_to(ROOT).as_posix(),
        )
        self.assertTrue(gaussian["timing_authorization_consumed"])
        self.assertTrue(gaussian["timing_epoch_completed"])
        self.assertFalse(gaussian["scientific_training_authorized"])
        self.assertTrue(gaussian["scientific_authorization_consumed"])
        self.assertTrue(gaussian["scientific_training_completed"])
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["complete_timing_epochs"], 1)
        self.assertEqual(report["time_band"], "WITHIN_TARGET")
        self.assertFalse(report["metrics_extracted_to_timing_report"])
        self.assertFalse(report["metrics_interpreted"])
        self.assertEqual(report["checks"]["zero_final_event_references"], True)
        self.assertEqual(report["checks"]["zero_final_event_source_reads"], True)
        self.assertEqual(run["experiment_id"], config["candidate_id"])
        self.assertEqual(run["run_id"], "Y8-UAV-A07-GAUSSIAN-R160__timing__seed17")
        self.assertEqual(run["training"]["epochs"], 1)
        self.assertEqual(run["training"]["imgsz"], 160)
        self.assertEqual(run["training"]["seed"], 17)
        self.assertEqual(profile["sigma_uint8"], 2)
        self.assertEqual(profile["application_probability"], 0.5)
        self.assertEqual(profile["pixel_scope"], "alpha_valid_rgb")
        self.assertEqual(profile["validation_augmentation"], "none")
        self.assertTrue(run["phase11_candidate"]["model_metrics_prohibited"])
        self.assertFalse(run["phase11_candidate"]["scientific_training_authorized"])

    def test_gaussian_scientific_seed17_completed_with_large_deterioration(self):
        config = json.loads(GAUSSIAN_SCIENTIFIC_CONFIG.read_text(encoding="utf-8"))
        summary = json.loads(GAUSSIAN_SCIENTIFIC_SUMMARY.read_text(encoding="utf-8"))
        comparison = json.loads(
            GAUSSIAN_SCIENTIFIC_COMPARISON.read_text(encoding="utf-8")
        )
        state = json.loads(STATE.read_text(encoding="utf-8"))
        gaussian = state["current_candidate_previous_gaussian"]
        run = build_gaussian_scientific_config(config)
        authorization = config["scientific_authorization"]
        self.assertEqual(config["candidate_id"], "Y8-UAV-A07-GAUSSIAN-R160")
        self.assertEqual(
            config["status"],
            "SCIENTIFIC_SEED17_COMPLETE_WAITING_MIGUEL_REVIEW",
        )
        self.assertFalse(config["scientific_training_authorized"])
        self.assertTrue(config["scientific_authorization_consumed"])
        self.assertTrue(config["scientific_training_completed"])
        self.assertEqual(config["completed_scientific_seeds"], [17])
        self.assertEqual(authorization["approved_by"], "Miguel")
        self.assertEqual(authorization["epochs"], 30)
        self.assertEqual(authorization["seed"], 17)
        self.assertEqual(authorization["batch"], 16)
        self.assertEqual(authorization["device"], "cpu")
        self.assertTrue(authorization["gaussian_candidate_authorized"])
        self.assertFalse(authorization["other_seed_authorized"])
        self.assertFalse(authorization["retry_authorized"])
        self.assertFalse(authorization["final_event_access_authorized"])
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["imgsz"], 160)
        self.assertEqual(run["training"]["seed"], 17)
        self.assertEqual(run["phase11_augmentation"]["sigma_uint8"], 2)
        self.assertEqual(run["phase11_augmentation"]["application_probability"], 0.5)
        self.assertTrue(run["phase11_candidate"]["scientific_training_authorized"])
        self.assertFalse(run["phase11_candidate"]["model_metrics_prohibited"])
        self.assertFalse(run["phase11_screen"]["keep_allowed"])
        self.assertEqual(summary["status"], "COMPLETE")
        self.assertTrue(all(summary["checks"].values()))
        self.assertEqual(comparison["status"], "PASS")
        self.assertEqual(
            comparison["scientific_decision"],
            "NEEDS FULL DATA — LARGE DETERIORATION",
        )
        self.assertLess(
            comparison["equal_source_macro_f1"]["delta"],
            config["decision_gates"]["large_deterioration_delta_strictly_less_than"],
        )
        self.assertEqual(
            sum(
                values["delta"] < 0
                for values in comparison["source_macro_f1"].values()
            ),
            4,
        )
        self.assertFalse(comparison["severe_class_guardrail_failed"])
        self.assertFalse(comparison["one_seed_keep_allowed"])
        self.assertGreater(comparison["segmentation"]["ignore_aware_dice"]["delta"], 0)
        self.assertEqual(comparison["final_event"]["references"], 0)
        self.assertEqual(comparison["final_event"]["source_reads"], 0)
        self.assertEqual(
            state["status"],
            "B00_SEED71_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW",
        )
        self.assertEqual(
            gaussian["config"],
            GAUSSIAN_SCIENTIFIC_CONFIG.relative_to(ROOT).as_posix(),
        )
        self.assertEqual(
            gaussian["status"],
            "CLOSED_OPERATIONAL_REJECT_NO_LATER_SEEDS",
        )
        self.assertEqual(
            gaussian["pipeline_decision"],
            "REJECT_RETAIN_R160_WITHOUT_GAUSSIAN_NO_LATER_SEEDS",
        )
        self.assertFalse(gaussian["scientific_training_authorized"])
        self.assertTrue(gaussian["scientific_authorization_consumed"])
        self.assertTrue(gaussian["scientific_training_completed"])
        self.assertFalse(state["current_candidate"]["scientific_training_authorized"])
        self.assertTrue(state["current_candidate"]["scientific_training_completed"])
        self.assertEqual(
            state["current_candidate"]["authorized_scientific_runs"],
            ["Y8-UAV-B00__baseline_no_augmentation__seed71"],
        )
        self.assertEqual(
            state["current_candidate"]["status"],
            "B00_SEED71_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW",
        )
        with self.assertRaisesRegex(RuntimeError, "Gaussian scientific status changed"):
            load_gaussian_scientific_candidate(GAUSSIAN_SCIENTIFIC_CONFIG)

    def test_rot3_later_seeds_completed_without_authorizing_a_rerun(self):
        config = json.loads(ROT3_LATER_SEEDS_CONFIG.read_text(encoding="utf-8"))
        runtime = build_rot3_later_seed_runtime_candidate(config, 29)
        run = build_rot3_scientific_run_config(runtime)
        self.assertEqual(config["authorization"]["required_order"], [29, 43])
        self.assertEqual(config["completed_scientific_seeds"], [17, 29, 43])
        self.assertTrue(config["seeds"]["29"]["authorized"])
        self.assertTrue(config["seeds"]["29"]["authorization_consumed"])
        self.assertTrue(config["seeds"]["29"]["completed"])
        self.assertFalse(config["seeds"]["29"]["blocked_until_prior_seed_pass"])
        self.assertTrue(config["seeds"]["43"]["authorized"])
        self.assertTrue(config["seeds"]["43"]["authorization_consumed"])
        self.assertTrue(config["seeds"]["43"]["completed"])
        self.assertFalse(config["seeds"]["43"]["blocked_until_prior_seed_pass"])
        self.assertEqual(run["training"]["seed"], 29)
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["batch"], 16)
        self.assertEqual(runtime["profile"]["seed"], 29)
        self.assertEqual(
            runtime["control"]["summary"],
            "reports/yolov8_uav/Y8-UAV-R160/seed29/summary.json",
        )
        self.assertFalse(config["authorization"]["repeat_authorized"])
        self.assertFalse(config["authorization"]["five_seed_confirmation_authorized"])
        self.assertFalse(
            config["seed_43_result"]["postprocessing_recovery"]["training_rerun"]
        )
        with self.assertRaisesRegex(RuntimeError, "later-seed gate changed"):
            load_rot3_later_seed_candidate(ROT3_LATER_SEEDS_CONFIG, 29)
        with self.assertRaisesRegex(RuntimeError, "later-seed gate changed"):
            load_rot3_later_seed_candidate(ROT3_LATER_SEEDS_CONFIG, 43)

    def test_rot3_three_seed_screen_is_inconclusive_and_cannot_keep(self):
        report = json.loads(ROT3_THREE_SEED_REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["all_scientific_checks_pass"])
        self.assertEqual(report["seeds"], [17, 29, 43])
        self.assertTrue(report["three_seed_screen_complete"])
        self.assertEqual(report["paired_seed_wins"], 2)
        self.assertEqual(report["paired_seed_losses"], 1)
        self.assertEqual(report["mean_nonnegative_source_count"], 1)
        self.assertAlmostEqual(
            report["mean_candidate_minus_control"]["classification"][
                "equal_source_macro_f1"
            ]["delta"],
            -0.0007025626420462672,
        )
        self.assertEqual(report["scientific_decision"], "NEEDS FULL DATA — INCONCLUSIVE")
        self.assertFalse(report["keep_allowed"])
        self.assertFalse(report["five_seed_confirmation_completed"])
        self.assertFalse(report["seeds_59_and_71_authorized"])

    def test_rot3_timing_run_is_frozen_to_the_exact_owner_gate(self):
        config = json.loads(ROT3_TIMING_CONFIG.read_text(encoding="utf-8"))
        run = build_rot3_timing_config(config)
        profile = run["phase11_augmentation"]
        self.assertEqual(run["experiment_id"], "Y8-UAV-A01-ROT3-R160")
        self.assertEqual(run["run_id"], "Y8-UAV-A01-ROT3-R160__timing__seed17")
        self.assertEqual(run["training"]["epochs"], 1)
        self.assertEqual(run["training"]["imgsz"], 160)
        self.assertEqual(run["training"]["seed"], 17)
        self.assertEqual(profile["maximum_absolute_degrees"], 3.0)
        self.assertEqual(profile["application_probability"], 0.5)
        self.assertEqual(profile["fit_mode"], "full_source_canvas_inside_output")
        self.assertEqual(profile["validation_augmentation"], "none")
        self.assertTrue(run["phase11_candidate"]["model_metrics_prohibited"])
        self.assertFalse(run["phase11_candidate"]["scientific_training_authorized"])
        with self.assertRaisesRegex(RuntimeError, "ROT3 timing status changed"):
            load_rot3_timing_candidate(
                ROT3_TIMING_CONFIG, require_timing_authorization=False
            )

    def test_rot3_scientific_seed17_result_is_complete_and_frozen(self):
        config = json.loads(ROT3_SCIENTIFIC_CONFIG.read_text(encoding="utf-8"))
        summary = json.loads(ROT3_SCIENTIFIC_SUMMARY.read_text(encoding="utf-8"))
        comparison = json.loads(ROT3_SCIENTIFIC_COMPARISON.read_text(encoding="utf-8"))
        run = build_rot3_scientific_run_config(config)
        authorization = config["scientific_authorization"]
        profile = run["phase11_augmentation"]
        self.assertEqual(config["status"], "SCIENTIFIC_SEED17_COMPLETE_WAITING_MIGUEL_REVIEW")
        self.assertFalse(config["scientific_training_authorized"])
        self.assertTrue(config["scientific_authorization_consumed"])
        self.assertTrue(config["scientific_training_completed"])
        self.assertEqual(config["completed_scientific_seeds"], [17])
        self.assertEqual(run["experiment_id"], "Y8-UAV-A01-ROT3-R160")
        self.assertEqual(run["run_id"], "Y8-UAV-A01-ROT3-R160__rot3__seed17")
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["imgsz"], 160)
        self.assertEqual(run["training"]["batch"], 16)
        self.assertEqual(run["training"]["seed"], 17)
        self.assertEqual(profile["maximum_absolute_degrees"], 3.0)
        self.assertEqual(profile["application_probability"], 0.5)
        self.assertEqual(profile["fit_mode"], "full_source_canvas_inside_output")
        self.assertEqual(profile["validation_augmentation"], "none")
        self.assertTrue(authorization["all_30_checkpoints_evaluated"])
        self.assertEqual(authorization["checkpoint_threshold_pairs"], 570)
        self.assertFalse(authorization["one_seed_keep_allowed"])
        self.assertFalse(authorization["retry_authorized"])
        self.assertFalse(authorization["other_seed_authorized"])
        self.assertFalse(authorization["other_candidate_authorized"])
        self.assertFalse(authorization["final_event_access_authorized"])
        self.assertEqual(summary["status"], "COMPLETE")
        self.assertEqual(summary["training"]["epoch_checkpoint_count"], 30)
        self.assertTrue(all(summary["checks"].values()))
        self.assertEqual(comparison["scientific_decision"], "NEEDS FULL DATA — INCONCLUSIVE")
        self.assertFalse(comparison["one_seed_keep_allowed"])
        self.assertFalse(comparison["severe_class_guardrail_failed"])
        self.assertEqual(comparison["dangerous_false_negative_count"]["candidate"], 68)
        self.assertEqual(comparison["dangerous_false_negative_count"]["control"], 88)
        source_delta = sum(
            row["delta"] for row in comparison["source_macro_f1"].values()
        ) / len(comparison["source_macro_f1"])
        self.assertAlmostEqual(source_delta, comparison["equal_source_macro_f1"]["delta"])
        self.assertGreater(comparison["major_recall"]["candidate"], comparison["major_recall"]["control"])
        self.assertGreater(
            comparison["segmentation"]["ignore_aware_mask_map50_95"]["candidate"],
            comparison["segmentation"]["ignore_aware_mask_map50_95"]["control"],
        )
        with self.assertRaisesRegex(RuntimeError, "ROT3 scientific status changed"):
            load_rot3_scientific_candidate(ROT3_SCIENTIFIC_CONFIG)


if __name__ == "__main__":
    unittest.main()
