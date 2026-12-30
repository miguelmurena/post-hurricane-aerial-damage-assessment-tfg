import json
import unittest
from pathlib import Path

from uavdamage.experiments.yolo.confirmation.run_yolov8_uav_r160_seed59_scientific import (
    COMPLETE,
    CONDITION,
    EPOCHS,
    RUN_ID,
    SEED,
    build_run_config,
    load_authorization,
)
from uavdamage.experiments.yolo.prepare_yolov8_uav_r160_flips_five_seed_confirmation import (
    load_preparation_config,
)
from uavdamage.experiments.yolo.run_yolov8_uav_r160_flips_five_seed_scientific import (
    load_authorization as load_broad_authorization,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_r160_seed59_scientific.json"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
BROAD = ROOT / "configs/yolov8_uav_r160_flips_five_seed_scientific.json"
B00_CONFIG = ROOT / "configs/yolov8_uav_b00_seed59_scientific.json"
B00_SUMMARY = ROOT / "reports/yolov8_uav/Y8-UAV-B00/seed59/summary.json"
HANDOFF = ROOT / "reports/yolov8_uav/Y8-UAV-R160/seed59/handoff.json"
SUMMARY = ROOT / "reports/yolov8_uav/Y8-UAV-R160/seed59/summary.json"
COMPARISON = ROOT / (
    "reports/yolov8_uav/Y8-UAV-R160/seed59/comparison_to_b00_seed59.json"
)
INPUT_AUDIT = ROOT / (
    "outputs/yolov8_uav/Y8-UAV-R160/"
    "Y8-UAV-R160__resolution_160__seed59/input_audit.json"
)


class R160Seed59ScientificTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.parent = load_preparation_config(
            ROOT / cls.config["parent_preparation_config"]
        )

    def test_exactly_one_r160_seed59_run_completed_and_is_closed(self):
        self.assertEqual(self.config["status"], COMPLETE)
        self.assertEqual(self.config["condition"], CONDITION)
        self.assertEqual(self.config["seed"], SEED)
        self.assertEqual(self.config["run_id"], RUN_ID)
        self.assertEqual(self.config["scientific_design"]["epochs"], EPOCHS)
        self.assertEqual(self.config["scientific_design"]["input_size"], 160)
        self.assertAlmostEqual(
            self.config["scientific_design"][
                "projected_total_minutes_including_fresh_checkpoint_evaluation"
            ],
            65.65806436840826,
        )
        self.assertFalse(self.config["scientific_training_authorized"])
        self.assertTrue(self.config["scientific_metrics_authorized"])
        self.assertTrue(self.config["authorization_consumed"])
        self.assertTrue(self.config["scientific_training_completed"])
        self.assertFalse(self.config["repeat_authorized"])
        self.assertFalse(self.config["flips_seed59_authorized"])
        self.assertFalse(self.config["seed71_authorized"])
        self.assertFalse(self.config["final_event_access_authorized"])

    def test_completed_b00_seed59_is_the_frozen_paired_control(self):
        b00_config = json.loads(B00_CONFIG.read_text(encoding="utf-8"))
        b00_summary = json.loads(B00_SUMMARY.read_text(encoding="utf-8"))
        self.assertEqual(
            b00_config["status"],
            "B00_SEED59_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW",
        )
        self.assertTrue(b00_config["authorization_consumed"])
        self.assertTrue(b00_config["scientific_training_completed"])
        self.assertEqual(b00_summary["training"]["seed"], 59)
        self.assertTrue(all(b00_summary["checks"].values()))

    def test_runtime_is_frozen_r160_without_augmentation(self):
        run = build_run_config(self.parent)
        self.assertEqual(run["experiment_id"], CONDITION)
        self.assertEqual(run["run_id"], RUN_ID)
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["imgsz"], 160)
        self.assertEqual(run["training"]["seed"], 59)
        self.assertEqual(run["training"]["batch"], 16)
        self.assertFalse(run["training"]["amp"])
        self.assertTrue(run["training"]["deterministic"])
        self.assertEqual(run["training"]["patience"], 0)
        self.assertTrue(
            all(value == 0.0 for value in run["training"]["augmentation"].values())
        )
        self.assertNotIn("phase11_augmentation", run)
        self.assertEqual(run["phase11_candidate"]["control"], "Y8-UAV-B00")
        self.assertEqual(
            run["phase12_confirmation"]["authorized_scientific_runs"],
            [RUN_ID],
        )

    def test_completed_summary_preserves_population_and_final_event_seal(self):
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
        audit = json.loads(INPUT_AUDIT.read_text(encoding="utf-8"))
        self.assertEqual(audit["total"], 3242)
        self.assertEqual(audit["counts"], {"TRAIN": 2270, "VALIDATION": 972})
        self.assertTrue(audit["zero_augmentation"])
        self.assertEqual(audit["final_event_audit"]["sealed_references"], 0)
        self.assertEqual(audit["source_data_reads_from_final_event"], 0)
        self.assertEqual(summary["selected_checkpoint"]["epoch"], 26)
        self.assertEqual(summary["selected_checkpoint"]["confidence_threshold"], 0.6)
        self.assertTrue(all(summary["checks"].values()))

    def test_handoff_and_paired_comparison_record_the_complete_result(self):
        handoff = json.loads(HANDOFF.read_text(encoding="utf-8"))
        comparison = json.loads(COMPARISON.read_text(encoding="utf-8"))
        self.assertEqual(handoff["status"], "PASS")
        self.assertEqual(handoff["scientific_epochs_completed"], 30)
        self.assertEqual(handoff["epoch_checkpoints"], 30)
        self.assertEqual(handoff["checkpoint_threshold_pairs_evaluated"], 570)
        self.assertTrue(handoff["all_scientific_checks_pass"])
        self.assertEqual(
            handoff["five_seed_r160_decision"],
            "PENDING_SEED71_AND_REQUIRED_SEQUENCE",
        )
        self.assertFalse(handoff["flips_seed59_run"])
        self.assertFalse(handoff["seed71_run"])
        self.assertGreater(
            comparison["metrics"]["equal_source_macro_f1"]["delta"],
            0,
        )
        self.assertTrue(
            all(
                value > 0
                for value in comparison["source_macro_f1_delta"].values()
            )
        )

    def test_one_shot_runner_refuses_a_repeat(self):
        with self.assertRaisesRegex(RuntimeError, "scientific status changed"):
            load_authorization(CONFIG)

    def test_operational_state_preserves_r160_result_after_confirmation(self):
        state = json.loads(STATE.read_text(encoding="utf-8"))
        current = state["current_candidate"]
        gate = state["current_phase12_confirmation_gate"]
        flips_seed71 = "Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed71"
        self.assertEqual(state["status"], "STRICT_ORTHOMOSAIC_FOLDS_PREPARED_AWAITING_RESAMPLING_TRAINING_DECISION")
        self.assertEqual(current["authorized_scientific_runs"], [flips_seed71])
        self.assertEqual(current["scientific_config"], "configs/yolov8_uav_flips_seed71_scientific.json")
        self.assertFalse(current["scientific_training_authorized"])
        self.assertTrue(current["scientific_authorization_consumed"])
        self.assertTrue(current["scientific_training_completed"])
        self.assertFalse(current["model_loading_authorized"])
        self.assertIsNone(current["current_run"])
        self.assertEqual(current["future_runs_completed"], 6)
        self.assertEqual(current["r160_seed59_result"]["status"], "PASS")
        self.assertFalse(gate["scientific_training_authorized"])
        self.assertTrue(gate["scientific_authorization_consumed"])
        self.assertTrue(gate["scientific_training_completed"])
        self.assertEqual(gate["future_runs_completed"], 6)
        self.assertTrue(state["confirmation_execution_locked_until_separate_authorization"])
        self.assertTrue(state["next_candidate_locked_until_miguel_review"])

    def test_broad_sequence_runner_remains_blocked(self):
        with self.assertRaisesRegex(RuntimeError, "Scientific sequence status changed"):
            load_broad_authorization(BROAD)


if __name__ == "__main__":
    unittest.main()
