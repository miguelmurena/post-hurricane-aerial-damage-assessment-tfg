import unittest

from uavdamage.experiments.yolo.run_yolov8_uav_phase10_screen import (
    APPROVED_VARIANTS,
    build_run_config,
    load_screen_config,
    require_execution_approval,
    timing_band,
    validate_variant,
)


class Yolov8UavPhase10ScreenTests(unittest.TestCase):
    def test_staged_screen_is_complete_and_still_non_final(self):
        screen = load_screen_config()
        self.assertEqual(screen["status"], "COMPLETE")
        self.assertEqual(screen["phase10_closure"]["status"], "COMPLETE")
        self.assertEqual(screen["approved_screen"]["initial_seed"], 17)
        self.assertEqual(
            screen["approved_screen"]["initial_run_order"],
            list(APPROVED_VARIANTS),
        )
        self.assertEqual(
            screen["approved_screen"]["initial_result_label"],
            "NEEDS FULL DATA",
        )
        self.assertIn("KEEP", screen["approved_screen"]["initial_seed_cannot_produce"])

    def test_resolution_run_changes_only_the_registered_dataset_and_input_size(self):
        screen = load_screen_config()
        config = build_run_config(screen, "resolution_160")
        self.assertEqual(config["phase"], 10)
        self.assertEqual(config["experiment_id"], "Y8-UAV-R160")
        self.assertEqual(config["training"]["imgsz"], 160)
        self.assertEqual(config["training"]["seed"], 17)
        self.assertEqual(config["training"]["epochs"], 30)
        self.assertFalse(config["training"]["amp"])
        self.assertTrue(
            all(value == 0.0 for value in config["training"]["augmentation"].values())
        )

    def test_margin_run_keeps_baseline_input_size(self):
        screen = load_screen_config()
        config = build_run_config(screen, "margin_10")
        self.assertEqual(config["experiment_id"], "Y8-UAV-M10")
        self.assertEqual(config["training"]["imgsz"], 96)
        self.assertEqual(config["phase10_screen"]["decision_label"], "NEEDS FULL DATA")
        self.assertFalse(config["phase10_screen"]["keep_or_definitive_reject_allowed"])

    def test_both_materialized_variants_pass_fail_closed_input_checks(self):
        screen = load_screen_config()
        for name in APPROVED_VARIANTS:
            _config, rows, audit, _environment = validate_variant(screen, name)
            self.assertEqual(len(rows), 3242)
            self.assertEqual(audit["counts"], {"TRAIN": 2270, "VALIDATION": 972})
            self.assertEqual(audit["final_event_audit"]["sealed_references"], 0)
            self.assertTrue(audit["zero_augmentation"])

    def test_validation_result_identifies_the_non_final_screen(self):
        screen = load_screen_config()
        config = build_run_config(screen, "resolution_160")
        self.assertEqual(config["phase10_screen"]["decision_label"], "NEEDS FULL DATA")
        self.assertEqual(config["phase10_screen"]["seed"], 17)

    def test_completed_phase_blocks_new_full_execution(self):
        screen = load_screen_config()
        self.assertEqual(screen["execution_gate"]["status"], "APPROVED")
        self.assertEqual(
            screen["execution_gate"]["approved_variants"],
            ["resolution_160", "margin_10"],
        )
        with self.assertRaisesRegex(RuntimeError, "Phase 10 is complete"):
            require_execution_approval(screen, "resolution_160")
        with self.assertRaisesRegex(RuntimeError, "Phase 10 is complete"):
            require_execution_approval(screen, "margin_10")

    def test_timing_band_uses_the_registered_approval_boundaries(self):
        screen = load_screen_config()
        self.assertEqual(timing_band(59.99, screen), "WITHIN_TARGET")
        self.assertEqual(
            timing_band(60.0, screen),
            "REQUIRES_MIGUEL_APPROVAL_BEFORE_FULL_RUN",
        )
        self.assertEqual(
            timing_band(240.01, screen), "HARD_STOP_ABOVE_FOUR_HOURS"
        )


if __name__ == "__main__":
    unittest.main()
