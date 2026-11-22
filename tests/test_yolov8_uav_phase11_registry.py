import csv
import json
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_phase11_registry_repeat.json"
REPORT_ROOT = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1"


class Phase11RegistryPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.report = json.loads(
            (REPORT_ROOT / "pretraining_inventory.json").read_text(encoding="utf-8")
        )
        with (REPORT_ROOT / "candidate_matrix.csv").open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            cls.matrix = list(csv.DictReader(handle))
        cls.by_id = {row["logical_id"]: row for row in cls.matrix}

    def test_matrix_is_exhaustive_and_unique(self):
        self.assertEqual(len(self.matrix), 67)
        self.assertEqual(len(self.by_id), 67)
        self.assertEqual(self.report["matrix"]["logical_rows"], 67)
        self.assertEqual(self.report["matrix"]["families"], 16)
        current_configured = Counter(
            row["configured_preparation_state"] for row in self.matrix
        )
        current_audited = Counter(
            row["audited_preparation_state"] for row in self.matrix
        )
        self.assertEqual(sum(current_configured.values()), 67)
        self.assertEqual(sum(current_audited.values()), 67)
        self.assertEqual(
            sum(self.report["matrix"]["configured_state_counts"].values()), 67
        )
        self.assertEqual(
            sum(self.report["matrix"]["audited_state_counts"].values()), 67
        )
        self.assertEqual(
            current_configured["CLOSED_NO_LATER_SEEDS_RETAIN_HISTORICAL_REJECT"],
            3,
        )
        self.assertEqual(
            current_audited["CLOSED_NO_LATER_SEEDS_RETAIN_HISTORICAL_REJECT"],
            3,
        )
        self.assertEqual(current_configured["CLOSED_EXACT_ALIAS_REUSES_P04_REJECT"], 1)
        self.assertEqual(current_audited["CLOSED_EXACT_ALIAS_REUSES_P04_REJECT"], 1)

    def test_uav_p01_is_fixed_and_not_an_ablation_family(self):
        self.assertNotIn("UAV-P01", self.config["families"])
        policy = self.config["alpha_policy"]
        self.assertEqual(policy["valid_when"], "alpha > 0")
        self.assertEqual(policy["invalid_rgb_fill"], [0, 0, 0])
        self.assertEqual(policy["target_ignore_value"], 255)
        self.assertEqual(policy["rejection_operator"], ">")
        self.assertEqual(policy["rejection_threshold"], 0.5)
        self.assertFalse(policy["dark_rgb_may_replace_alpha"])

    def test_reference_is_b00_and_one_seed_cannot_keep(self):
        self.assertEqual(self.config["reference"]["experiment_id"], "Y8-UAV-B00")
        self.assertEqual(self.config["reference"]["input_size"], 96)
        self.assertEqual(self.config["fixed_protocol"]["initial_seed"], 17)
        self.assertFalse(self.config["fixed_protocol"]["one_seed_keep_allowed"])
        self.assertFalse(self.config["scientific_training_authorized"])

    def test_individual_candidate_workflow_records_p04_owner_closure(self):
        workflow = self.config["approved_pretraining_decisions"][
            "individual_candidate_workflow"
        ]
        self.assertTrue(workflow["one_logical_candidate_per_chat"])
        self.assertFalse(workflow["advance_automatically"])
        self.assertTrue(workflow["closure_required_before_next_candidate"])
        self.assertIsNone(workflow["next_candidate"])
        self.assertEqual(workflow["current_family"], "UAV-P04")
        self.assertEqual(workflow["next_family_if_separately_authorized"], "UAV-P04")
        self.assertFalse(workflow["timing_epoch_authorized"])
        self.assertFalse(workflow["timing_epoch_completed"])
        self.assertTrue(workflow["timing_authorization_consumed"])
        self.assertTrue(workflow["timing_attempt_blocked_before_epoch"])
        self.assertFalse(workflow["scientific_training_authorized"])
        self.assertTrue(workflow["scientific_training_completed"])
        self.assertTrue(workflow["scientific_authorization_consumed"])
        self.assertTrue(workflow["scientific_timing_bypass_authorized"])
        self.assertEqual(workflow["allowed_scientific_epochs"], 30)
        self.assertEqual(workflow["allowed_scientific_seed"], 17)
        self.assertTrue(workflow["candidate_metrics_may_be_viewed"])
        self.assertEqual(
            workflow["scientific_epochs_completed"], 30
        )
        self.assertEqual(
            workflow["scientific_decision"], "NEEDS FULL DATA — INCONCLUSIVE"
        )
        self.assertFalse(workflow["one_seed_keep_allowed"])
        self.assertTrue(workflow["current_candidate_closed"])
        self.assertEqual(workflow["current_candidate_pipeline_decision"], "REJECT")
        self.assertEqual(workflow["retained_pipeline_control"], "Y8-UAV-B00")
        self.assertFalse(workflow["masked_building_included_in_pipeline"])
        self.assertEqual(
            workflow["current_candidate_definition"],
            "black exterior outside the released polygon on frozen B00-96",
        )
        self.assertEqual(
            workflow["current_candidate_canonical_alias"],
            "Y8-UAV-P09-BLACK",
        )
        self.assertEqual(
            workflow["current_candidate_transform_protocol"],
            "Y8-UAV-P04-MASK-B00-96-v2",
        )
        self.assertEqual(
            workflow["current_candidate_no_training_gate"],
            "PASS_V2_STATIC_AND_REAL_LOADER",
        )
        self.assertFalse(workflow["later_seed_authorized"])
        self.assertFalse(workflow["next_candidate_preparation_authorized"])
        self.assertEqual(
            self.by_id["Y8-UAV-P03-MEDIAN3"]["audited_preparation_state"],
            "CLOSED_NO_LATER_SEEDS_RETAIN_HISTORICAL_REJECT",
        )
        self.assertEqual(
            self.by_id["Y8-UAV-P04-MASK"]["audited_preparation_state"],
            "CLOSED_NO_LATER_SEEDS_RETAIN_HISTORICAL_REJECT",
        )
        self.assertEqual(
            self.by_id["Y8-UAV-P09-BLACK"]["audited_preparation_state"],
            "CLOSED_EXACT_ALIAS_REUSES_P04_REJECT",
        )
        self.assertEqual(
            self.by_id["Y8-UAV-P00-DARK35"]["audited_preparation_state"],
            "DEFERRED_BY_OWNER_PRIORITY_NOT_IN_ACTIVE_PHASE11_QUEUE",
        )
        self.assertEqual(
            self.report["individual_candidate_workflow"]["next_candidate"],
            "Y8-UAV-P02-AUTOCONTRAST",
        )

    def test_six_parameter_definitions_are_frozen_but_training_is_not_authorized(self):
        approval = self.config["approved_pretraining_decisions"]["parameter_proposals"]
        self.assertEqual(approval["freeze_status"], "APPROVED_FROZEN")
        self.assertEqual(len(approval["approved_variants"]), 6)
        self.assertTrue(approval["implementation_audit_authorized"])
        self.assertEqual(
            approval["implementation_audit_status"],
            "PASS_READY_FOR_VISUAL_REVIEW_AND_TIMING_APPROVAL",
        )
        self.assertFalse(approval["timing_epoch_authorized"])
        self.assertFalse(approval["scientific_training_authorized"])
        for logical_id in approval["approved_variants"]:
            expected_state = (
                "CLOSED_NO_LATER_SEEDS_RETAIN_B00_REJECT_ATTENUATION"
                if logical_id == "Y8-UAV-P09-ATTENUATED"
                else "IMPLEMENTATION_AUDIT_PASS_REQUIRES_TIMING_APPROVAL"
            )
            self.assertEqual(
                self.by_id[logical_id]["audited_preparation_state"],
                expected_state,
            )
            self.assertNotIn("BLOCKED_EXACT", self.by_id[logical_id]["audited_preparation_state"])
        self.assertEqual(
            self.by_id["Y8-UAV-A05-SHADOW-OBSERVED"]["audited_preparation_state"],
            "BLOCKED_TRAIN_SHADOW_AUDIT",
        )

    def test_thresholds_are_frozen_from_b00_only(self):
        variability = self.report["baseline_variability"]
        self.assertEqual(variability["status"], "FROZEN_BEFORE_CANDIDATE_RESULTS")
        self.assertEqual(variability["seeds"], [17, 29, 43])
        self.assertFalse(variability["candidate_results_used"])
        boundary = variability["decision_boundaries"][
            "strong_improvement_equal_source_macro_f1_delta_strictly_greater_than"
        ]
        self.assertAlmostEqual(boundary, 0.01942753750200593)
        self.assertAlmostEqual(
            variability["decision_boundaries"][
                "large_deterioration_equal_source_macro_f1_delta_strictly_less_than"
            ],
            -boundary,
        )
        self.assertEqual(
            variability["decision_boundaries"]["maximum_major_recall_drop"], 0.05
        )
        self.assertEqual(
            variability["decision_boundaries"]["maximum_destroyed_recall_drop"],
            0.05,
        )

    def test_exact_historical_a02_and_a03_definitions_are_preserved(self):
        a02 = self.config["families"]["UAV-A02"]
        self.assertTrue(a02["shared_draws_across_nested_variants"])
        self.assertEqual(
            [row["logical_id"] for row in a02["variants"]],
            [
                "Y8-UAV-A02-B10",
                "Y8-UAV-A02-BC10",
                "Y8-UAV-A02-BCG10",
                "Y8-UAV-A02-BCGS10",
            ],
        )
        for logical_id in ("Y8-UAV-A03-T02", "Y8-UAV-A03-T05", "Y8-UAV-A03-T10"):
            self.assertIn("source", self.by_id[logical_id]["definition"])
            self.assertNotIn("model canvas", self.by_id[logical_id]["definition"])

    def test_population_leakage_and_final_event_gates_pass(self):
        self.assertEqual(
            self.report["population"],
            {
                "train": 2270,
                "validation": 972,
                "total": 3242,
                "sources": 5,
                "validation_source_class_cells": 20,
            },
        )
        audit = self.report["leakage_and_final_event"]
        self.assertTrue(audit["same_frozen_population"])
        self.assertTrue(audit["same_train_validation_roles"])
        self.assertEqual(audit["cross_role_group_overlap"], 0)
        self.assertEqual(audit["materialized_augmentation_rows"], 0)
        self.assertEqual(audit["sealed_references"], 0)
        self.assertEqual(audit["final_event_source_reads"], 0)

    def test_inventory_exposes_gsd_alignment_and_dsm_limits(self):
        inventory = self.report["source_inventory"]
        self.assertEqual(inventory["rgb_sources_present"], 5)
        self.assertEqual(inventory["alignment_sources_present"], 3)
        self.assertEqual(inventory["alignment_effective_buildings"], 1680)
        self.assertEqual(inventory["local_dsm_file_count"], 0)
        self.assertEqual(inventory["matched_rgb_sources_with_dsm"], 0)
        self.assertAlmostEqual(inventory["maximum_gsd_cm_per_pixel"], 12.7)
        self.assertEqual(
            inventory["sources_outside_registered_gsd_augmentation_range"],
            ["20230830-SteinhatcheeRiver.geo.tif"],
        )
        self.assertFalse(inventory["external_access_performed"])

    def test_dark_filter_effect_is_reported_without_training(self):
        dark = self.report["dark_rgb_audit"]
        self.assertEqual(dark["audited_samples"], 3242)
        self.assertEqual(dark["excluded_samples"], 17)
        self.assertEqual(dark["excluded_by_role"], {"TRAIN": 13, "VALIDATION": 4})
        self.assertTrue(dark["evaluation_protocol_frozen"])
        self.assertTrue(dark["evaluation_protocol"]["filter_train_and_validation"])
        self.assertIn("972", dark["evaluation_protocol"]["validation_action"])
        self.assertFalse(dark["training_started"])

    def test_equivalent_runs_are_not_duplicated(self):
        equivalence = self.report["equivalence_audit"]
        self.assertEqual(equivalence["Y8-UAV-M10"]["status"], "EXACT_EQUIVALENCE")
        self.assertEqual(
            equivalence["Y8-UAV-M10"]["logical_aliases"],
            ["Y8-UAV-P04-M10", "Y8-UAV-P05-B10"],
        )
        self.assertEqual(
            equivalence["Y8-UAV-P08-YOLOPROCESSOR"]["status"],
            "EXACT_EQUIVALENCE",
        )
        self.assertEqual(
            self.by_id["Y8-UAV-P04-M10"]["canonical_run_id"], "Y8-UAV-M10"
        )

    def test_unsafe_geometry_is_rejected_before_training(self):
        rejected = {
            "Y8-UAV-A01-ROT15",
            "Y8-UAV-A01-ROT40",
            "Y8-UAV-A03-T05",
            "Y8-UAV-A03-T10",
            "Y8-UAV-A04-Z10",
            "Y8-UAV-A04-Z20",
        }
        for logical_id in rejected:
            self.assertEqual(
                self.by_id[logical_id]["audited_preparation_state"],
                "REJECT_GEOMETRY_GATE",
            )
            self.assertEqual(self.by_id[logical_id]["result_decision"], "REJECT")
        self.assertEqual(
            self.by_id["Y8-UAV-A03-T02"]["result_decision"], "NOT_RUN"
        )
        self.assertEqual(
            self.by_id["Y8-UAV-A04-Z05"]["result_decision"], "NOT_RUN"
        )

    def test_only_authorized_p02_science_and_no_external_action_was_used(self):
        self.assertEqual(self.report["training"]["timing_epochs_run"], 1)
        self.assertEqual(self.report["training"]["scientific_runs_started"], 1)
        self.assertEqual(self.report["training"]["scientific_runs_completed"], 1)
        self.assertTrue(
            self.report["training"]["candidate_metrics_auto_emitted_by_trainer"]
        )
        self.assertTrue(
            self.report["training"][
                "candidate_metrics_extracted_interpreted_or_used_for_selection"
            ]
        )
        self.assertEqual(self.report["external_actions"]["downloads"], 0)
        self.assertEqual(self.report["external_actions"]["dependency_installs"], 0)
        self.assertEqual(
            self.report["external_actions"]["external_services_accessed"], 0
        )


if __name__ == "__main__":
    unittest.main()
