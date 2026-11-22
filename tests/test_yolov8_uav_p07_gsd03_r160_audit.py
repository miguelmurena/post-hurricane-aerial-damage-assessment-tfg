import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_p07_gsd03_r160_audit.json"
REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-P07-GSD03-R160/no_training_audit.json"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Gsd03R160NoTrainingAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.report = json.loads(REPORT.read_text(encoding="utf-8"))

    def test_authorization_is_no_training_only(self):
        authorization = self.config["authorization"]
        self.assertEqual(authorization["authorized_by"], "Miguel")
        self.assertFalse(authorization["timing_epoch_authorized"])
        self.assertFalse(authorization["scientific_training_authorized"])
        self.assertFalse(authorization["final_event_access_authorized"])

    def test_frozen_inputs_match_configured_hashes(self):
        for path_key, hash_key in (
            ("registry_config", "registry_config_sha256"),
            ("master_config", "master_config_sha256"),
            ("master_manifest", "master_manifest_sha256"),
            ("r160_manifest", "r160_manifest_sha256"),
            ("visual_samples", "visual_samples_sha256"),
            ("final_event_seal", "final_event_seal_sha256"),
        ):
            path = ROOT / self.config["inputs"][path_key]
            self.assertTrue(path.is_file())
            self.assertEqual(sha256_file(path), self.config["inputs"][hash_key])

    def test_candidate_is_rejected_for_physical_scale_redundancy(self):
        self.assertEqual(
            self.report["formal_candidate_decision"],
            "REJECT_NO_TRAINING_REDUNDANT_PHYSICAL_SCALE_AND_INTERPOLATION_ONLY",
        )
        diagnostics = self.report["overall_diagnostics"]
        self.assertEqual(diagnostics["samples"], 3242)
        self.assertEqual(diagnostics["maximum_final_physical_scale_relative_delta"], 0.0)
        self.assertEqual(diagnostics["geometry_changed_samples"], 0)
        self.assertEqual(diagnostics["label_changed_samples"], 0)
        self.assertEqual(diagnostics["validity_changed_samples"], 0)
        self.assertEqual(diagnostics["bit_exact_r160_images"], 0)
        self.assertTrue(self.report["decision_checks"]["reject_without_training_rule_triggered"])

    def test_all_sources_and_classes_are_audited(self):
        self.assertEqual(len(self.report["diagnostics_by_source"]), 5)
        self.assertEqual(len(self.report["diagnostics_by_class"]), 4)
        self.assertEqual(
            sum(item["samples"] for item in self.report["diagnostics_by_source"].values()),
            3242,
        )
        native = sorted(
            item["native_gsd_cm_per_pixel"]
            for item in self.report["diagnostics_by_source"].values()
        )
        self.assertAlmostEqual(native[0], 3.084663289357, places=9)
        self.assertAlmostEqual(native[-1], 12.7, places=9)

    def test_execution_and_final_event_remain_locked(self):
        execution = self.report["execution_audit"]
        self.assertEqual(execution["models_loaded"], 0)
        self.assertEqual(execution["epochs_started"], 0)
        self.assertEqual(execution["timing_epochs_started"], 0)
        self.assertEqual(execution["model_quality_metrics_computed"], 0)
        self.assertFalse(execution["trainable_dataset_materialized"])
        self.assertEqual(execution["external_accesses"], 0)
        self.assertEqual(execution["laura_references"], 0)
        self.assertEqual(execution["laura_source_reads"], 0)

    def test_operational_state_records_the_reject_without_unlocking_runs(self):
        state = json.loads(STATE.read_text(encoding="utf-8"))
        audit = state["p07_gsd03_r160_no_training_audit"]
        self.assertEqual(audit["formal_candidate_decision"], self.report["formal_candidate_decision"])
        self.assertFalse(audit["timing_epoch_authorized"])
        self.assertFalse(audit["scientific_training_authorized"])
        self.assertEqual(audit["models_loaded"], 0)
        self.assertEqual(audit["epochs_started"], 0)
        self.assertEqual(audit["laura_references"], 0)
        self.assertEqual(audit["laura_source_reads"], 0)
        gate = state["current_review_gate_previous_p07_gsd03_r160"]
        self.assertEqual(gate["candidate"], self.report["audit_id"])
        self.assertFalse(gate["another_candidate_authorized"])
        self.assertFalse(gate["final_event_access_authorized"])
        self.assertEqual(gate["status"], "CLOSED_BY_OWNER_PIPELINE_FREEZE")


if __name__ == "__main__":
    unittest.main()
