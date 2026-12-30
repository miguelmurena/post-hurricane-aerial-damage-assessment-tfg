import json
import unittest
from pathlib import Path

from uavdamage.experiments.yolo.run_yolov8_uav_r160_flips_five_seed_scientific import (
    SEQUENCE,
    expected_run_id,
    leave_one_out_means,
    load_authorization,
    paired_comparison,
    runtime_run,
)
from uavdamage.experiments.yolo.prepare_yolov8_uav_r160_flips_five_seed_confirmation import (
    load_preparation_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_r160_flips_five_seed_scientific.json"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"


class R160FlipsFiveSeedScientificTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.parent = load_preparation_config(
            ROOT / cls.config["parent_preparation_config"]
        )

    def test_broad_six_run_scope_is_superseded_before_execution(self):
        self.assertEqual(
            self.config["status"],
            "SUPERSEDED_BY_B00_SEED59_ONLY_AUTHORIZATION",
        )
        self.assertFalse(self.config["scientific_training_authorized"])
        self.assertFalse(self.config["scientific_metrics_authorized"])
        self.assertFalse(self.config["authorization_consumed"])
        self.assertFalse(self.config["repeat_authorized"])
        self.assertFalse(self.config["other_seed_authorized"])
        self.assertFalse(self.config["other_candidate_authorized"])
        self.assertFalse(self.config["final_event_access_authorized"])
        self.assertEqual(len(SEQUENCE), 6)
        self.assertEqual(
            self.config["execution_order"],
            [expected_run_id(condition, seed) for seed, condition in SEQUENCE],
        )

    def test_runtime_configs_preserve_pairing_and_only_flips_augment(self):
        for seed, condition in SEQUENCE:
            run = runtime_run(self.parent, condition, seed)
            self.assertEqual(run["training"]["seed"], seed)
            self.assertEqual(run["training"]["epochs"], 30)
            self.assertEqual(run["training"]["imgsz"], 96 if condition == "Y8-UAV-B00" else 160)
            self.assertTrue(run["phase12_confirmation"]["scientific_training_authorized"])
            self.assertTrue(run["phase12_confirmation"]["metrics_authorized"])
            if condition == "Y8-UAV-A01-FLIPS-HV-R160":
                self.assertEqual(run["phase11_augmentation"]["seed"], seed)
                self.assertTrue(run["phase11_augmentation"]["train_only"])
                self.assertEqual(run["phase11_augmentation"]["validation_augmentation"], "none")
            else:
                self.assertNotIn("phase11_augmentation", run)

    def test_broad_runner_refuses_the_superseded_authorization(self):
        with self.assertRaisesRegex(RuntimeError, "Scientific sequence status changed"):
            load_authorization(CONFIG)

    def test_operational_state_keeps_broad_runner_blocked_after_confirmation(self):
        state = json.loads(STATE.read_text(encoding="utf-8"))
        self.assertEqual(
            state["status"],
            "STRICT_ORTHOMOSAIC_FOLDS_PREPARED_AWAITING_RESAMPLING_TRAINING_DECISION",
        )
        self.assertFalse(state["current_candidate"]["scientific_training_authorized"])
        self.assertFalse(state["current_candidate"]["model_loading_authorized"])
        self.assertTrue(state["current_candidate"]["scientific_training_completed"])
        self.assertEqual(
            state["current_candidate"]["authorized_scientific_runs"],
            ["Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed71"],
        )
        self.assertTrue(state["confirmation_execution_locked_until_separate_authorization"])
        self.assertTrue(state["final_event_must_remain_sealed"])

    def test_paired_comparison_and_leave_one_out_are_deterministic(self):
        source_values = {f"source-{index}": 0.5 for index in range(5)}
        base = {
            "experiment_id": "control",
            "seed": 59,
            "selected_epoch": 1,
            "selected_confidence_threshold": 0.5,
            "equal_source_macro_f1": 0.5,
            "source_macro_f1": source_values,
            "pooled_macro_f1": 0.5,
            "pooled_weighted_f1": 0.5,
            "balanced_accuracy": 0.5,
            "major_recall": 0.5,
            "destroyed_recall": 0.5,
            "dangerous_false_negative_count": 10,
            "building_coverage": 0.9,
            "ignore_aware_dice": 0.8,
            "ignore_aware_foreground_mean_iou": 0.7,
            "ignore_aware_mask_map50_95": 0.4,
            "all_scientific_checks_pass": True,
        }
        candidate = dict(base)
        candidate["experiment_id"] = "candidate"
        candidate["equal_source_macro_f1"] = 0.52
        candidate["source_macro_f1"] = {key: value + 0.02 for key, value in source_values.items()}
        result = paired_comparison(candidate, base)
        self.assertAlmostEqual(result["metrics"]["equal_source_macro_f1"]["delta"], 0.02)
        self.assertEqual(leave_one_out_means([1, 2, 3, 4, 5]), [3.5, 3.25, 3.0, 2.75, 2.5])


if __name__ == "__main__":
    unittest.main()
