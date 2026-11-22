import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDIT = (
    ROOT
    / "reports/yolov8_uav/Y8-UAV-PENDING-PREPROCESSING-AUDIT-v1/audit.json"
)
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PendingPreprocessingAuditTests(unittest.TestCase):
    def setUp(self):
        self.audit = json.loads(AUDIT.read_text(encoding="utf-8"))

    def test_audit_is_no_training_and_final_event_safe(self):
        execution = self.audit["execution_audit"]
        self.assertEqual(self.audit["status"], "PASS_NO_TRAINING_RECOMMENDATIONS_WAITING_MIGUEL_REVIEW")
        self.assertEqual(execution["models_loaded"], 0)
        self.assertEqual(execution["epochs_started"], 0)
        self.assertEqual(execution["candidate_metrics_computed"], 0)
        self.assertEqual(execution["external_accesses"], 0)
        self.assertEqual(execution["laura_references"], 0)
        self.assertEqual(execution["laura_source_reads"], 0)

    def test_frozen_matrix_is_complete_and_hash_locked(self):
        matrix = self.audit["frozen_matrix"]
        self.assertEqual(matrix["families"], 16)
        self.assertEqual(matrix["logical_rows"], 67)
        for path_key, hash_key in (
            ("config", "config_sha256"),
            ("candidate_matrix", "candidate_matrix_sha256"),
        ):
            path = ROOT / matrix[path_key]
            self.assertTrue(path.is_file())
            self.assertEqual(sha256_file(path), matrix[hash_key])

    def test_recommendations_do_not_authorize_execution(self):
        primary = self.audit["primary_recommendation"]
        secondary = self.audit["optional_secondary_recommendation"]
        self.assertEqual(primary["registered_row"], "Y8-UAV-P07-GSD03")
        self.assertEqual(primary["action"], "PREPARE_NO_TRAINING_FEASIBILITY_AND_EQUIVALENCE_AUDIT")
        self.assertFalse(primary["scientific_training_authorized"])
        self.assertFalse(secondary["scientific_training_authorized"])
        self.assertEqual(secondary["candidate"], "Y8-UAV-A05-SHADOW10-25-R160")

    def test_scope_is_only_proposed_not_changed(self):
        consequence = self.audit["scope_consequence"]
        self.assertTrue(consequence["owner_scope_change_required"])
        self.assertFalse(consequence["scope_changed_by_this_audit"])

    def test_operational_state_preserves_all_scientific_locks(self):
        state = json.loads(STATE.read_text(encoding="utf-8"))
        self.assertTrue(state["confirmation_execution_locked_until_separate_authorization"])
        self.assertTrue(state["final_event_must_remain_sealed"])
        self.assertFalse(state["current_candidate"]["scientific_training_authorized"])
        self.assertTrue(state["current_candidate"]["scientific_sequence_completed"])
        self.assertEqual(state["current_candidate"]["future_runs_completed"], 6)
        audit = state["pending_preprocessing_audit"]
        self.assertEqual(audit["audit_id"], self.audit["audit_id"])
        self.assertFalse(audit["scientific_training_authorized"])
        self.assertFalse(audit["timing_epoch_authorized"])
        self.assertEqual(audit["laura_references"], 0)
        self.assertEqual(audit["laura_source_reads"], 0)


if __name__ == "__main__":
    unittest.main()
