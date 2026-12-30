import copy
import json
import unittest
from pathlib import Path

from uavdamage.experiments.yolo.prepare_yolov8_uav_r160_flips_five_seed_confirmation import (
    CONDITIONS,
    NEW_SEEDS,
    build_run_config,
    load_preparation_config,
    paired_t_interval_95,
    validate_confirmation_flips_profile,
)


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"


class R160FlipsFiveSeedPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_preparation_config()

    def test_preparation_has_six_paired_runs_and_no_training_authorization(self):
        self.assertEqual(NEW_SEEDS, (59, 71))
        self.assertEqual(
            CONDITIONS,
            ("Y8-UAV-B00", "Y8-UAV-R160", "Y8-UAV-A01-FLIPS-HV-R160"),
        )
        self.assertFalse(self.config["scientific_training_authorized"])
        self.assertFalse(self.config["model_loading_authorized"])
        self.assertFalse(self.config["final_event_access_authorized"])
        self.assertEqual(
            self.config["training_if_separately_authorized"]["total_future_runs"],
            6,
        )
        self.assertEqual(
            self.config["execution_order_if_separately_authorized"],
            [
                "Y8-UAV-B00__baseline_no_augmentation__seed59",
                "Y8-UAV-R160__resolution_160__seed59",
                "Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed59",
                "Y8-UAV-B00__baseline_no_augmentation__seed71",
                "Y8-UAV-R160__resolution_160__seed71",
                "Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed71",
            ],
        )

    def test_operational_state_closes_flips_seed71_after_confirmation(self):
        state = json.loads(STATE.read_text(encoding="utf-8"))
        candidate = state["current_candidate"]
        gate = state["current_phase12_confirmation_gate"]
        self.assertEqual(
            state["status"],
            "STRICT_ORTHOMOSAIC_FOLDS_PREPARED_AWAITING_RESAMPLING_TRAINING_DECISION",
        )
        self.assertEqual(
            candidate["status"],
            "FLIPS_SEED71_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW",
        )
        self.assertEqual(candidate["new_seeds"], [59, 71])
        self.assertTrue(candidate["preparation_completed"])
        self.assertFalse(candidate["scientific_training_authorized"])
        self.assertTrue(candidate["scientific_authorization_consumed"])
        self.assertTrue(candidate["scientific_training_completed"])
        self.assertEqual(
            candidate["authorized_scientific_runs"],
            ["Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed71"],
        )
        self.assertEqual(gate["future_runs_prepared"], 6)
        self.assertEqual(gate["future_runs_completed"], 6)
        self.assertFalse(gate["scientific_training_authorized"])
        self.assertTrue(
            state["confirmation_execution_locked_until_separate_authorization"]
        )

    def test_each_future_run_is_frozen_but_disabled(self):
        for seed in NEW_SEEDS:
            for condition in CONDITIONS:
                run = build_run_config(self.config, condition, seed)
                self.assertEqual(run["training"]["seed"], seed)
                self.assertEqual(run["training"]["epochs"], 30)
                self.assertFalse(run["phase12_confirmation"]["scientific_training_authorized"])
                self.assertFalse(run["phase12_confirmation"]["model_loading_authorized"])
                self.assertFalse(run["phase12_confirmation"]["metrics_authorized"])
                self.assertEqual(
                    run["training"]["imgsz"],
                    96 if condition == "Y8-UAV-B00" else 160,
                )
                if condition == "Y8-UAV-A01-FLIPS-HV-R160":
                    self.assertEqual(run["phase11_augmentation"]["seed"], seed)
                    self.assertEqual(run["phase11_augmentation"]["horizontal_probability"], 0.5)
                    self.assertEqual(run["phase11_augmentation"]["vertical_probability"], 0.5)

    def test_frozen_no_training_preflight_is_preserved_after_flips_seed71(self):
        state = json.loads(STATE.read_text(encoding="utf-8"))
        result = state["current_candidate"]["preflight"]
        self.assertEqual(result["status"], "PASS_PREPARED_NO_TRAINING")
        self.assertEqual(result["runs_prepared"], 6)
        self.assertEqual(result["models_loaded"], 0)
        self.assertEqual(result["epochs_started"], 0)
        self.assertEqual(result["candidate_metrics_computed"], 0)
        self.assertEqual(result["laura_references"], 0)
        self.assertEqual(result["laura_source_reads"], 0)
        self.assertEqual(state["current_candidate"]["future_runs_completed"], 6)
        self.assertFalse(state["current_candidate"]["scientific_training_authorized"])

    def test_confirmation_seeds_are_registered_for_the_frozen_flips_profile(self):
        for seed in NEW_SEEDS:
            profile = copy.deepcopy(self.config["flips_profile_template"])
            profile["seed"] = seed
            self.assertEqual(validate_confirmation_flips_profile(profile)["seed"], seed)

    def test_paired_t_interval_is_frozen_to_five_seeds(self):
        interval = paired_t_interval_95([0.01, 0.02, 0.03, 0.04, 0.05])
        self.assertAlmostEqual(interval["mean"], 0.03)
        self.assertLess(interval["ci95_low"], interval["mean"])
        self.assertGreater(interval["ci95_high"], interval["mean"])
        with self.assertRaisesRegex(RuntimeError, "exactly five seeds"):
            paired_t_interval_95([0.01, 0.02, 0.03])


if __name__ == "__main__":
    unittest.main()
