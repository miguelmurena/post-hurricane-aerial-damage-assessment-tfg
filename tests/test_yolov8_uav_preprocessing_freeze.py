import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FREEZE = (
    ROOT
    / "reports/yolov8_uav/Y8-UAV-PREPROCESSING-FREEZE-v1/decision.json"
)
R160 = ROOT / "reports/yolov8_uav/Y8-UAV-R160/five_seed_confirmation.json"
FLIPS = (
    ROOT
    / "reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/five_seed_confirmation.json"
)
GSD03 = (
    ROOT
    / "reports/yolov8_uav/Y8-UAV-P07-GSD03-R160/no_training_audit.json"
)
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
REGISTRY = ROOT / "UAV_PREPROCESSING_EXPERIMENTS.md"
RATIONALE = (
    ROOT
    / "docs/preprocessing/yolov8_uav_preprocessing_freeze_advisor_rationale.md"
)


class UavPreprocessingFreezeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
        cls.r160 = json.loads(R160.read_text(encoding="utf-8"))
        cls.flips = json.loads(FLIPS.read_text(encoding="utf-8"))
        cls.gsd03 = json.loads(GSD03.read_text(encoding="utf-8"))

    def test_selected_pipeline_is_explicit_and_minimal(self):
        pipeline = self.freeze["frozen_pipeline"]
        self.assertEqual(
            self.freeze["status"],
            "FROZEN_DEVELOPMENT_PIPELINE_AWAITING_ADVISOR_REVIEW",
        )
        self.assertIn("strictly greater than 0.50", pipeline["validity"])
        self.assertIn("0 percent", pipeline["building_crop"])
        self.assertIn("160x160", pipeline["input"])
        self.assertEqual(pipeline["train_only_augmentation"], "none")
        self.assertEqual(pipeline["dsm"], "not used")

    def test_r160_evidence_matches_source_report(self):
        recorded = self.freeze["selected_evidence"]["Y8-UAV-R160"]
        self.assertEqual(self.r160["decision"], "KEEP")
        self.assertEqual(recorded["seeds"], self.r160["seeds"])
        self.assertAlmostEqual(
            recorded["mean_equal_source_macro_f1_delta_vs_b00"],
            self.r160["mean_primary_delta"],
        )
        interval = self.r160["primary_delta_interval"]
        self.assertEqual(
            recorded["primary_ci95"],
            [interval["ci95_low"], interval["ci95_high"]],
        )
        self.assertTrue(all(self.r160["confirmation_checks"].values()))

    def test_flips_and_gsd03_rejections_are_preserved(self):
        by_family = {
            item["family"]: item for item in self.freeze["decision_inventory"]
        }
        self.assertEqual(self.flips["decision"], "REJECT")
        self.assertFalse(
            self.flips["confirmation_checks"][
                "paired_95_percent_interval_above_zero"
            ]
        )
        self.assertEqual(
            by_family["UAV-A01"]["pipeline_decision"],
            "REJECT_NO_GEOMETRIC_AUGMENTATION",
        )
        self.assertEqual(
            self.gsd03["formal_candidate_decision"],
            "REJECT_NO_TRAINING_REDUNDANT_PHYSICAL_SCALE_AND_INTERPOLATION_ONLY",
        )
        self.assertEqual(
            by_family["UAV-P07"]["key_values"][
                "maximum_final_physical_scale_relative_delta"
            ],
            self.gsd03["overall_diagnostics"][
                "maximum_final_physical_scale_relative_delta"
            ],
        )

    def test_evidence_categories_do_not_overclaim(self):
        by_family = {
            item["family"]: item for item in self.freeze["decision_inventory"]
        }
        self.assertEqual(
            by_family["UAV-A05"]["pipeline_decision"],
            "OPERATIONAL_SCOPE_CLOSURE_NOT_FORMAL_REJECT",
        )
        self.assertEqual(
            by_family["UAV-P08"]["pipeline_decision"],
            "NOT_AN_ABLATION_KEEP_NATIVE_RGB255_CLOSE_ALTERNATIVES",
        )
        self.assertEqual(
            by_family["UAV-M01"]["pipeline_decision"],
            "BLOCKED_NOT_REJECTED",
        )
        self.assertIn("promising", by_family["UAV-P06"]["evidence_basis"])

    def test_key_open_and_rejected_candidate_values_match_source_reports(self):
        by_family = {
            item["family"]: item for item in self.freeze["decision_inventory"]
        }

        r256 = json.loads(
            (
                ROOT
                / "reports/yolov8_uav/Y8-UAV-P06-R256/three_seed_comparison.json"
            ).read_text(encoding="utf-8")
        )
        r256_values = by_family["UAV-P06"]["key_values"]
        self.assertAlmostEqual(
            r256_values["r256_mean_equal_source_macro_f1_delta_vs_r160"],
            r256["comparison_to_r160"]["mean_candidate_minus_control"][
                "equal_source_macro_f1"
            ],
        )
        self.assertEqual(
            r256_values["r256_paired_seed_wins_vs_r160"],
            r256["comparison_to_r160"]["paired_seed_wins"],
        )

        shadow = json.loads(
            (
                ROOT
                / "reports/yolov8_uav/Y8-UAV-A05-SHADOW10-25-R160/seed17/comparison_to_r160_seed17.json"
            ).read_text(encoding="utf-8")
        )
        shadow_values = by_family["UAV-A05"]["key_values"]
        self.assertAlmostEqual(
            shadow_values["equal_source_macro_f1_delta"],
            shadow["equal_source_macro_f1"]["delta"],
        )
        self.assertAlmostEqual(
            shadow_values["major_recall_delta"], -shadow["major_recall"]["drop"]
        )
        self.assertAlmostEqual(
            shadow_values["dice_delta"],
            shadow["segmentation"]["ignore_aware_dice"]["delta"],
        )

        photometric = json.loads(
            (
                ROOT
                / "reports/preprocessing/uav_a02_photometric_augmentation/summary.json"
            ).read_text(encoding="utf-8")
        )
        primary = next(
            item
            for item in photometric["final_comparison"]["paired_differences"]
            if item["metric"] == "equal_event_macro_f1"
        )
        a02_values = by_family["UAV-A02"]["key_values"]
        self.assertAlmostEqual(
            a02_values["mean_equal_event_macro_f1_delta"], primary["mean"]
        )
        self.assertEqual(
            a02_values["primary_ci95"],
            [primary["ci95_low"], primary["ci95_high"]],
        )

        gaussian = json.loads(
            (
                ROOT
                / "reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/comparison_to_r160_seed17.json"
            ).read_text(encoding="utf-8")
        )
        self.assertAlmostEqual(
            by_family["UAV-A07"]["key_values"]["equal_source_macro_f1_delta"],
            gaussian["equal_source_macro_f1"]["delta"],
        )

    def test_freeze_adds_no_training_or_final_event_access(self):
        execution = self.freeze["execution_audit"]
        self.assertEqual(execution["models_loaded_for_freeze"], 0)
        self.assertEqual(execution["epochs_started_for_freeze"], 0)
        self.assertEqual(execution["new_model_metrics_computed"], 0)
        self.assertEqual(execution["external_accesses"], 0)
        self.assertEqual(execution["laura_references"], 0)
        self.assertEqual(execution["laura_source_reads"], 0)
        self.assertFalse(
            self.freeze["scope_closure"][
                "remaining_phase11_training_runs_authorized"
            ]
        )

    def test_registry_state_and_advisor_record_are_synchronized(self):
        state = json.loads(STATE.read_text(encoding="utf-8"))
        self.assertEqual(
            state["preprocessing_pipeline_freeze"]["freeze_id"],
            self.freeze["freeze_id"],
        )
        self.assertTrue(
            state["pending_preprocessing_audit"]["owner_scope_change_applied"]
        )
        self.assertEqual(
            state["status"],
            "STRICT_ORTHOMOSAIC_FOLDS_PREPARED_AWAITING_RESAMPLING_TRAINING_DECISION",
        )
        self.assertEqual(
            state["orthomosaic_looo_preparation"]["status"],
            "PASS_WITH_LIMITATIONS_PREPARED_NO_TRAINING",
        )
        self.assertFalse(
            state["orthomosaic_looo_preparation"][
                "scientific_training_authorized"
            ]
        )
        registry = REGISTRY.read_text(encoding="utf-8")
        rationale = RATIONALE.read_text(encoding="utf-8")
        self.assertIn(self.freeze["freeze_id"], registry)
        self.assertIn(self.freeze["freeze_id"], rationale)
        self.assertIn("R256 is not a formal", rationale)
        self.assertIn("BLOCKED`, not rejected", rationale)


if __name__ == "__main__":
    unittest.main()
