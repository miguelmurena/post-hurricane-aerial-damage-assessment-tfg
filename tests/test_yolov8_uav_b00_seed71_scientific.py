import json
import unittest
from pathlib import Path

from uavdamage.experiments.yolo.confirmation.run_yolov8_uav_b00_seed71_scientific import (
    COMPLETE,
    CONDITION,
    EPOCHS,
    RUN_ID,
    SEED,
    build_run_config,
    load_authorization,
    validate_completed_seed59_sequence,
)
from uavdamage.experiments.yolo.prepare_yolov8_uav_r160_flips_five_seed_confirmation import (
    load_preparation_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_b00_seed71_scientific.json"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
OUTPUT = ROOT / (
    "outputs/yolov8_uav/Y8-UAV-B00/"
    "Y8-UAV-B00__baseline_no_augmentation__seed71"
)
REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-B00/seed71"
SUMMARY = REPORT / "summary.json"
HANDOFF = REPORT / "handoff.json"
INPUT_AUDIT = OUTPUT / "input_audit.json"
R160_OUTPUT = ROOT / (
    "outputs/yolov8_uav/Y8-UAV-R160/"
    "Y8-UAV-R160__resolution_160__seed71"
)
FLIPS_OUTPUT = ROOT / (
    "outputs/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/"
    "Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed71"
)


class B00Seed71ScientificTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.parent = load_preparation_config(
            ROOT / cls.config["parent_preparation_config"]
        )

    def test_exactly_one_b00_seed71_run_completed_and_is_closed(self):
        self.assertEqual(self.config["status"], COMPLETE)
        self.assertEqual(self.config["condition"], CONDITION)
        self.assertEqual(self.config["seed"], SEED)
        self.assertEqual(self.config["run_id"], RUN_ID)
        self.assertEqual(self.config["scientific_design"]["epochs"], EPOCHS)
        self.assertTrue(self.config["b00_seed71_authorized"])
        self.assertTrue(self.config["seed71_authorized"])
        self.assertFalse(self.config["scientific_training_authorized"])
        self.assertTrue(self.config["scientific_metrics_authorized"])
        self.assertFalse(self.config["model_loading_authorized"])
        self.assertTrue(self.config["authorization_consumed"])
        self.assertTrue(self.config["scientific_training_completed"])
        self.assertFalse(self.config["repeat_authorized"])
        self.assertFalse(self.config["r160_seed71_authorized"])
        self.assertFalse(self.config["flips_seed71_authorized"])
        self.assertFalse(self.config["final_event_access_authorized"])

    def test_completed_seed59_sequence_is_frozen_by_hash(self):
        validate_completed_seed59_sequence(self.config)
        self.assertEqual(len(self.config["required_completed_seed59_artifacts"]), 9)

    def test_runtime_is_frozen_b00_without_augmentation(self):
        run = build_run_config(self.parent)
        self.assertEqual(run["experiment_id"], CONDITION)
        self.assertEqual(run["run_id"], RUN_ID)
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["imgsz"], 96)
        self.assertEqual(run["training"]["seed"], 71)
        self.assertEqual(run["training"]["batch"], 16)
        self.assertFalse(run["training"]["amp"])
        self.assertTrue(run["training"]["deterministic"])
        self.assertEqual(run["training"]["patience"], 0)
        self.assertTrue(
            all(value == 0.0 for value in run["training"]["augmentation"].values())
        )
        self.assertNotIn("phase11_augmentation", run)

    def test_completed_run_preserves_population_and_final_event_seal(self):
        audit = json.loads(INPUT_AUDIT.read_text(encoding="utf-8"))
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
        self.assertEqual(audit["total"], 3242)
        self.assertEqual(audit["counts"], {"TRAIN": 2270, "VALIDATION": 972})
        self.assertTrue(audit["zero_augmentation"])
        self.assertEqual(audit["final_event_audit"]["sealed_references"], 0)
        self.assertEqual(audit["source_data_reads_from_final_event"], 0)
        self.assertEqual(summary["selected_checkpoint"]["epoch"], 28)
        self.assertEqual(summary["selected_checkpoint"]["confidence_threshold"], 0.65)
        self.assertTrue(all(summary["checks"].values()))

    def test_b00_and_following_r160_seed71_are_complete(self):
        self.assertTrue(OUTPUT.is_dir())
        self.assertTrue(REPORT.is_dir())
        self.assertTrue(SUMMARY.is_file())
        self.assertTrue(HANDOFF.is_file())
        self.assertTrue(R160_OUTPUT.exists())
        self.assertTrue(FLIPS_OUTPUT.exists())

    def test_operational_state_closes_b00_seed71(self):
        state = json.loads(STATE.read_text(encoding="utf-8"))
        current = state["current_candidate"]
        gate = state["current_phase12_confirmation_gate"]
        flips_seed71 = "Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed71"
        self.assertEqual(state["status"], "STRICT_ORTHOMOSAIC_FOLDS_PREPARED_AWAITING_RESAMPLING_TRAINING_DECISION")
        self.assertTrue(state["confirmation_execution_locked_until_separate_authorization"])
        self.assertEqual(current["authorized_scientific_runs"], [flips_seed71])
        self.assertEqual(current["scientific_config"], "configs/yolov8_uav_flips_seed71_scientific.json")
        self.assertFalse(current["scientific_training_authorized"])
        self.assertTrue(current["scientific_authorization_consumed"])
        self.assertTrue(current["scientific_training_completed"])
        self.assertFalse(current["model_loading_authorized"])
        self.assertIsNone(current["current_run"])
        self.assertEqual(current["b00_seed71_result"]["status"], "PASS")
        self.assertEqual(gate["future_runs_completed"], 6)
        self.assertFalse(gate["scientific_training_authorized"])
        self.assertFalse(gate["repeat_authorized"])

    def test_next_run_remains_separately_gated(self):
        state = json.loads(STATE.read_text(encoding="utf-8"))
        self.assertIn(
            "NO FURTHER CONFIRMATION RUN",
            state["next_family_after_current_if_separately_authorized"],
        )
        self.assertFalse(self.config["r160_seed71_authorized"])
        self.assertFalse(self.config["flips_seed71_authorized"])

    def test_one_shot_runner_refuses_a_repeat(self):
        with self.assertRaisesRegex(RuntimeError, "scientific status changed"):
            load_authorization(CONFIG)


if __name__ == "__main__":
    unittest.main()
