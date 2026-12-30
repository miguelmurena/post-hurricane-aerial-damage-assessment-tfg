import json
import statistics
import unittest
from pathlib import Path

from uavdamage.experiments.yolo.prepare_yolov8_uav_r160_flips_five_seed_confirmation import (
    load_preparation_config,
)
from uavdamage.experiments.yolo.confirmation.run_yolov8_uav_flips_seed59_scientific import (
    COMPLETE,
    CONDITION,
    CONTROL,
    EPOCHS,
    RUN_ID,
    SEED,
    build_run_config,
    load_authorization,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_flips_seed59_scientific.json"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
R160_CONFIG = ROOT / "configs/yolov8_uav_r160_seed59_scientific.json"
R160_SUMMARY = ROOT / "reports/yolov8_uav/Y8-UAV-R160/seed59/summary.json"
SUMMARY = ROOT / "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed59/summary.json"
COMPARISON = ROOT / "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed59/comparison_to_r160_seed59.json"
HANDOFF = ROOT / "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed59/handoff.json"
INTERIM = ROOT / "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/four_seed_interim.json"


class FlipsSeed59ScientificTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.parent = load_preparation_config(
            ROOT / cls.config["parent_preparation_config"]
        )

    def test_exactly_one_flips_seed59_run_completed_and_is_closed(self):
        self.assertEqual(self.config["status"], COMPLETE)
        self.assertEqual(self.config["condition"], CONDITION)
        self.assertEqual(self.config["seed"], SEED)
        self.assertEqual(self.config["run_id"], RUN_ID)
        self.assertEqual(self.config["scientific_design"]["epochs"], EPOCHS)
        self.assertEqual(self.config["scientific_design"]["input_size"], 160)
        self.assertFalse(self.config["scientific_training_authorized"])
        self.assertTrue(self.config["scientific_metrics_authorized"])
        self.assertTrue(self.config["authorization_consumed"])
        self.assertTrue(self.config["scientific_training_completed"])
        self.assertFalse(self.config["model_loading_authorized"])
        self.assertFalse(self.config["repeat_authorized"])
        self.assertFalse(self.config["seed71_authorized"])
        self.assertFalse(self.config["final_event_access_authorized"])

    def test_completed_r160_seed59_is_the_frozen_paired_control(self):
        authorization = json.loads(R160_CONFIG.read_text(encoding="utf-8"))
        summary = json.loads(R160_SUMMARY.read_text(encoding="utf-8"))
        self.assertEqual(
            authorization["status"],
            "R160_SEED59_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW",
        )
        self.assertTrue(authorization["authorization_consumed"])
        self.assertTrue(authorization["scientific_training_completed"])
        self.assertEqual(summary["experiment_id"], CONTROL)
        self.assertEqual(summary["training"]["seed"], 59)
        self.assertTrue(all(summary["checks"].values()))

    def test_runtime_uses_only_the_registered_train_flips(self):
        run = build_run_config(self.parent)
        profile = run["phase11_augmentation"]
        self.assertEqual(run["experiment_id"], CONDITION)
        self.assertEqual(run["run_id"], RUN_ID)
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["imgsz"], 160)
        self.assertEqual(run["training"]["seed"], 59)
        self.assertTrue(
            all(value == 0.0 for value in run["training"]["augmentation"].values())
        )
        self.assertTrue(profile["train_only"])
        self.assertEqual(profile["validation_augmentation"], "none")
        self.assertEqual(profile["horizontal_probability"], 0.5)
        self.assertEqual(profile["vertical_probability"], 0.5)
        self.assertEqual(profile["interpolation"], "none")
        self.assertEqual(run["phase11_candidate"]["control"], CONTROL)
        self.assertEqual(
            run["phase12_confirmation"]["authorized_scientific_runs"],
            [RUN_ID],
        )

    def test_completed_reports_and_four_seed_interim_are_preserved(self):
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
        comparison = json.loads(COMPARISON.read_text(encoding="utf-8"))
        handoff = json.loads(HANDOFF.read_text(encoding="utf-8"))
        interim = json.loads(INTERIM.read_text(encoding="utf-8"))
        self.assertEqual(summary["selected_checkpoint"]["epoch"], 30)
        self.assertEqual(summary["selected_checkpoint"]["confidence_threshold"], 0.5)
        self.assertTrue(all(summary["checks"].values()))
        self.assertAlmostEqual(comparison["metrics"]["equal_source_macro_f1"]["delta"], 0.007411957707558758)
        self.assertAlmostEqual(comparison["metrics"]["major_recall"]["delta"], -0.09420289855072461)
        self.assertEqual(comparison["metrics"]["dangerous_false_negative_count"]["delta"], 18.0)
        self.assertEqual(handoff["status"], "PASS")
        self.assertEqual(interim["status"], "PASS_INTERIM_ONLY")
        self.assertEqual(interim["primary_wins"], 4)
        self.assertAlmostEqual(interim["mean_deltas_vs_r160"]["equal_source_macro_f1"], 0.01894021127262127)
        self.assertFalse(interim["final_confirmation_rule_evaluated"])

    def test_four_seed_primary_interim_recomputes_from_frozen_comparisons(self):
        paths = [
            ROOT / "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/comparison_to_r160_seed17.json",
            ROOT / "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed29/comparison_to_r160_seed29.json",
            ROOT / "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed43/comparison_to_r160_seed43.json",
            COMPARISON,
        ]
        rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        deltas = [
            row["equal_source_macro_f1"]["delta"]
            if "equal_source_macro_f1" in row
            else row["metrics"]["equal_source_macro_f1"]["delta"]
            for row in rows
        ]
        interim = json.loads(INTERIM.read_text(encoding="utf-8"))
        self.assertEqual(sum(value > 0 for value in deltas), 4)
        self.assertAlmostEqual(
            statistics.fmean(deltas),
            interim["mean_deltas_vs_r160"]["equal_source_macro_f1"],
        )

    def test_one_shot_runner_refuses_a_repeat(self):
        with self.assertRaisesRegex(RuntimeError, "scientific status changed"):
            load_authorization(CONFIG)

    def test_operational_state_matches_completed_flips_seed59(self):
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
        self.assertEqual(current["flips_seed59_result"]["authorization_id"], self.config["authorization_id"])
        self.assertEqual(current["flips_seed59_result"]["status"], "PASS")
        self.assertEqual(current["flips_four_seed_interim"]["primary_wins"], 4)
        self.assertFalse(gate["scientific_training_authorized"])
        self.assertTrue(gate["scientific_authorization_consumed"])
        self.assertTrue(gate["scientific_training_completed"])
        self.assertEqual(gate["future_runs_completed"], 6)
        self.assertTrue(state["confirmation_execution_locked_until_separate_authorization"])
        self.assertTrue(state["final_event_must_remain_sealed"])


if __name__ == "__main__":
    unittest.main()
