import json
import unittest
from pathlib import Path

from uavdamage.experiments.yolo.run_yolov8_uav_r160_confirmation_timing import (
    CONDITION,
    RUN_ID,
    SEED,
    build_timing_run,
    load_authorization,
    validate_only,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_r160_confirmation_timing.json"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"


class R160ConfirmationTimingTests(unittest.TestCase):
    def test_one_shot_authorization_is_consumed_and_metric_blind(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(config["condition"], CONDITION)
        self.assertEqual(config["seed"], SEED)
        self.assertEqual(config["epochs"], 1)
        self.assertTrue(config["metrics_prohibited"])
        self.assertFalse(config["timing_epoch_authorized"])
        self.assertFalse(config["model_loading_authorized_for_timing_only"])
        self.assertTrue(config["timing_authorization_consumed"])
        self.assertTrue(config["timing_epoch_completed"])
        self.assertFalse(config["scientific_training_authorized"])
        self.assertFalse(config["repeat_authorized"])
        self.assertFalse(config["other_condition_authorized"])
        self.assertFalse(config["other_seed_authorized"])
        self.assertFalse(config["final_event_access_authorized"])
        with self.assertRaisesRegex(RuntimeError, "Timing status changed"):
            load_authorization(CONFIG)

    def test_resolved_run_has_one_epoch_and_no_augmentation(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        run = build_timing_run(config)
        self.assertEqual(run["run_id"], RUN_ID)
        self.assertEqual(run["training"]["epochs"], 1)
        self.assertEqual(run["training"]["seed"], 59)
        self.assertEqual(run["training"]["imgsz"], 160)
        self.assertNotIn("phase11_augmentation", run)
        self.assertTrue(run["phase11_candidate"]["model_metrics_prohibited"])
        self.assertFalse(
            run["phase12_confirmation"]["scientific_training_authorized"]
        )

    def test_zero_epoch_preflight_preserves_population_and_final_event_seal(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        validated = validate_only(config)
        audit = validated["input_audit"]
        self.assertEqual(audit["total"], 3242)
        self.assertEqual(audit["counts"], {"TRAIN": 2270, "VALIDATION": 972})
        self.assertEqual(audit["final_event_audit"]["sealed_references"], 0)
        self.assertEqual(audit["source_data_reads_from_final_event"], 0)

    def test_operational_state_preserves_timing_after_confirmation_completion(self):
        state = json.loads(STATE.read_text(encoding="utf-8"))
        current = state["current_candidate"]
        gate = state["current_phase12_confirmation_gate"]
        self.assertEqual(
            state["status"],
            "STRICT_ORTHOMOSAIC_FOLDS_PREPARED_AWAITING_RESAMPLING_TRAINING_DECISION",
        )
        self.assertFalse(current["timing_epoch_authorized"])
        self.assertTrue(current["timing_authorization_consumed"])
        self.assertTrue(current["timing_epoch_completed"])
        self.assertFalse(current["model_loading_authorized"])
        self.assertFalse(current["scientific_training_authorized"])
        self.assertTrue(current["scientific_training_completed"])
        self.assertEqual(
            current["authorized_scientific_runs"],
            ["Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed71"],
        )
        self.assertFalse(gate["timing_epoch_authorized"])
        self.assertFalse(gate["scientific_training_authorized"])
        self.assertEqual(gate["future_runs_completed"], 6)

    def test_sanitized_result_contains_timing_but_no_quality_metrics(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        report = ROOT / config["artifacts"]["sanitized_report"]
        result = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["complete_timing_epochs"], 1)
        self.assertAlmostEqual(
            result["projected_r160_30_epoch_training_minutes"],
            47.927,
        )
        self.assertFalse(result["metrics_extracted_to_timing_report"])
        self.assertFalse(result["metrics_interpreted"])
        self.assertFalse(result["scientific_training_completed"])
        self.assertTrue(all(result["checks"].values()))


if __name__ == "__main__":
    unittest.main()
