import json
import unittest
from pathlib import Path

from uavdamage.experiments.yolo.prepare_yolov8_uav_r160_flips_five_seed_confirmation import (
    load_preparation_config,
)
from uavdamage.experiments.yolo.confirmation.run_yolov8_uav_flips_seed71_scientific import (
    COMPLETE,
    CONDITION,
    CONTROL,
    EPOCHS,
    RUN_ID,
    SEED,
    build_run_config,
    load_authorization,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_flips_seed71_scientific.json"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
R160_CONFIG = ROOT / "configs/yolov8_uav_r160_seed71_scientific.json"
R160_SUMMARY = ROOT / "reports/yolov8_uav/Y8-UAV-R160/seed71/summary.json"
R160_HANDOFF = ROOT / "reports/yolov8_uav/Y8-UAV-R160/seed71/handoff.json"
R160_FIVE_SEED = ROOT / "reports/yolov8_uav/Y8-UAV-R160/five_seed_confirmation.json"
FLIPS_OUTPUT = ROOT / (
    "outputs/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/"
    "Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed71"
)
FLIPS_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed71"
FLIPS_FIVE_SEED = ROOT / (
    "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/five_seed_confirmation.json"
)
SUMMARY = FLIPS_REPORT / "summary.json"
COMPARISON = FLIPS_REPORT / "comparison_to_r160_seed71.json"
HANDOFF = FLIPS_REPORT / "handoff.json"
INPUT_AUDIT = FLIPS_OUTPUT / "input_audit.json"


class FlipsSeed71ScientificTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.parent = load_preparation_config(
            ROOT / cls.config["parent_preparation_config"]
        )

    def test_exactly_one_flips_seed71_run_completed_and_is_closed(self):
        self.assertEqual(self.config["status"], COMPLETE)
        self.assertEqual(self.config["condition"], CONDITION)
        self.assertEqual(self.config["seed"], SEED)
        self.assertEqual(self.config["run_id"], RUN_ID)
        self.assertEqual(self.config["scientific_design"]["epochs"], EPOCHS)
        self.assertFalse(self.config["scientific_training_authorized"])
        self.assertTrue(self.config["scientific_metrics_authorized"])
        self.assertFalse(self.config["model_loading_authorized"])
        self.assertTrue(self.config["authorization_consumed"])
        self.assertTrue(self.config["scientific_training_completed"])
        self.assertTrue(self.config["flips_seed71_authorized"])
        self.assertTrue(self.config["seed71_authorized"])
        self.assertFalse(self.config["repeat_authorized"])
        self.assertFalse(self.config["final_event_access_authorized"])

    def test_completed_r160_seed71_and_keep_are_hash_frozen(self):
        authorization = json.loads(R160_CONFIG.read_text(encoding="utf-8"))
        summary = json.loads(R160_SUMMARY.read_text(encoding="utf-8"))
        confirmation = json.loads(R160_FIVE_SEED.read_text(encoding="utf-8"))
        self.assertEqual(
            authorization["status"],
            "R160_SEED71_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW",
        )
        self.assertEqual(summary["experiment_id"], CONTROL)
        self.assertEqual(summary["training"]["seed"], 71)
        self.assertTrue(all(summary["checks"].values()))
        self.assertEqual(confirmation["decision"], "KEEP")
        self.assertEqual(
            sha256_file(R160_CONFIG),
            self.config["expected_r160_seed71_authorization_config_sha256"],
        )
        self.assertEqual(
            sha256_file(R160_SUMMARY),
            self.config["expected_r160_seed71_summary_sha256"],
        )
        self.assertEqual(
            sha256_file(R160_HANDOFF),
            self.config["expected_r160_seed71_handoff_sha256"],
        )
        self.assertEqual(
            sha256_file(R160_FIVE_SEED),
            self.config["expected_r160_five_seed_report_sha256"],
        )

    def test_runtime_uses_only_registered_train_flips(self):
        run = build_run_config(self.parent)
        profile = run["phase11_augmentation"]
        self.assertEqual(run["experiment_id"], CONDITION)
        self.assertEqual(run["run_id"], RUN_ID)
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["imgsz"], 160)
        self.assertEqual(run["training"]["seed"], 71)
        self.assertEqual(run["training"]["batch"], 16)
        self.assertFalse(run["training"]["amp"])
        self.assertTrue(run["training"]["deterministic"])
        self.assertEqual(run["training"]["patience"], 0)
        self.assertTrue(
            all(value == 0.0 for value in run["training"]["augmentation"].values())
        )
        self.assertTrue(profile["train_only"])
        self.assertEqual(profile["validation_augmentation"], "none")
        self.assertEqual(profile["horizontal_probability"], 0.5)
        self.assertEqual(profile["vertical_probability"], 0.5)
        self.assertEqual(profile["interpolation"], "none")

    def test_completed_run_preserves_population_and_seal(self):
        audit = json.loads(INPUT_AUDIT.read_text(encoding="utf-8"))
        self.assertEqual(audit["total"], 3242)
        self.assertEqual(audit["counts"], {"TRAIN": 2270, "VALIDATION": 972})
        self.assertTrue(audit["zero_augmentation"])
        self.assertEqual(audit["final_event_audit"]["sealed_references"], 0)
        self.assertEqual(audit["source_data_reads_from_final_event"], 0)

    def test_handoff_and_five_seed_confirmation_record_reject(self):
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
        comparison = json.loads(COMPARISON.read_text(encoding="utf-8"))
        handoff = json.loads(HANDOFF.read_text(encoding="utf-8"))
        confirmation = json.loads(FLIPS_FIVE_SEED.read_text(encoding="utf-8"))
        self.assertEqual(summary["selected_checkpoint"]["epoch"], 25)
        self.assertEqual(summary["selected_checkpoint"]["confidence_threshold"], 0.5)
        self.assertTrue(all(summary["checks"].values()))
        self.assertGreater(
            comparison["metrics"]["equal_source_macro_f1"]["delta"], 0
        )
        self.assertEqual(handoff["five_seed_flips_decision"], "REJECT")
        self.assertEqual(confirmation["decision"], "REJECT")
        self.assertFalse(
            confirmation["confirmation_checks"][
                "paired_95_percent_interval_above_zero"
            ]
        )
        self.assertLessEqual(confirmation["primary_delta_interval"]["ci95_low"], 0)
        self.assertEqual(
            handoff["flips_five_seed_report_sha256"], sha256_file(FLIPS_FIVE_SEED)
        )

    def test_operational_state_closes_only_the_sixth_run(self):
        state = json.loads(STATE.read_text(encoding="utf-8"))
        current = state["current_candidate"]
        gate = state["current_phase12_confirmation_gate"]
        self.assertEqual(
            state["status"],
            "STRICT_ORTHOMOSAIC_FOLDS_PREPARED_AWAITING_RESAMPLING_TRAINING_DECISION",
        )
        self.assertEqual(current["status"], COMPLETE)
        self.assertTrue(state["confirmation_execution_locked_until_separate_authorization"])
        self.assertEqual(current["authorized_scientific_runs"], [RUN_ID])
        self.assertEqual(current["scientific_config"], CONFIG.relative_to(ROOT).as_posix())
        self.assertFalse(current["scientific_training_authorized"])
        self.assertTrue(current["scientific_authorization_consumed"])
        self.assertTrue(current["scientific_training_completed"])
        self.assertTrue(current["scientific_sequence_completed"])
        self.assertFalse(current["model_loading_authorized"])
        self.assertIsNone(current["current_run"])
        self.assertEqual(current["future_runs_completed"], 6)
        self.assertEqual(current["flips_seed71_preflight"]["epochs_started"], 0)
        self.assertEqual(current["flips_seed71_preflight"]["models_loaded"], 0)
        self.assertEqual(gate["authorized_scientific_runs"], [RUN_ID])
        self.assertEqual(gate["future_runs_completed"], 6)
        review = state["current_review_gate_previous_r160_flips_confirmation"]
        self.assertFalse(review["additional_seed_authorized"])
        self.assertTrue(review["keep_allowed"])
        self.assertFalse(review["flips_keep_allowed"])

    def test_flips_seed71_destinations_are_complete(self):
        self.assertTrue(FLIPS_OUTPUT.is_dir())
        self.assertTrue(FLIPS_REPORT.is_dir())
        self.assertTrue(FLIPS_FIVE_SEED.is_file())

    def test_one_shot_runner_refuses_a_repeat(self):
        with self.assertRaisesRegex(RuntimeError, "scientific status changed"):
            load_authorization(CONFIG)


if __name__ == "__main__":
    unittest.main()
