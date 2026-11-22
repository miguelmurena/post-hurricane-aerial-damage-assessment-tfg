import csv
import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = (
    ROOT
    / "outputs/local_context/yolov8_uav_phase11_p08_rgb255/equivalence_audit.json"
)
STATE_PATH = (
    ROOT
    / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
)
CONFIG_PATH = ROOT / "configs/yolov8_uav_phase11_registry_repeat.json"
MATRIX_PATH = (
    ROOT
    / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/candidate_matrix.csv"
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class P08Rgb255ControlReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = load_json(AUDIT_PATH)
        cls.state = load_json(STATE_PATH)
        cls.config = load_json(CONFIG_PATH)
        with MATRIX_PATH.open(newline="", encoding="utf-8") as stream:
            cls.matrix = list(csv.DictReader(stream))

    def test_rgb255_control_remains_closed_after_active_priority_moves(self):
        candidate = next(
            row
            for row in self.state["closed_candidates"]
            if row["logical_id"] == "Y8-UAV-P08-RGB255"
        )
        self.assertEqual(candidate["logical_id"], "Y8-UAV-P08-RGB255")
        self.assertEqual(candidate["canonical_run_id"], "Y8-UAV-B00")
        self.assertEqual(
            candidate["row_decision"],
            "CLOSED_BY_EXACT_CONTROL_REUSE_NO_NEW_TREATMENT_EFFECT",
        )
        self.assertEqual(candidate["epochs_run"], 0)
        self.assertEqual(
            candidate["family_decision"],
            "PENDING",
        )
        self.assertFalse(candidate["later_p08_candidate_authorized"])

    def test_registry_and_matrix_record_exact_control_reuse(self):
        family = self.config["families"]["UAV-P08"]
        rgb255 = next(
            row
            for row in family["variants"]
            if row["logical_id"] == "Y8-UAV-P08-RGB255"
        )
        self.assertEqual(family["control"], "Y8-UAV-B00")
        self.assertEqual(rgb255["mode"], "control")
        self.assertEqual(rgb255["canonical_run_id"], "Y8-UAV-B00")
        self.assertEqual(
            rgb255["preparation_state"], "CLOSED_BY_EXACT_CONTROL_REUSE"
        )

        matrix_row = next(
            row
            for row in self.matrix
            if row["logical_id"] == "Y8-UAV-P08-RGB255"
        )
        self.assertEqual(
            matrix_row["audited_preparation_state"],
            "CLOSED_BY_EXACT_CONTROL_REUSE",
        )
        self.assertEqual(
            matrix_row["result_decision"],
            "CONTROL_REUSE_NO_NEW_TREATMENT_EFFECT",
        )

        later_rows = {
            row["logical_id"]: row["preparation_state"]
            for row in family["variants"]
            if row["logical_id"] != "Y8-UAV-P08-RGB255"
        }
        self.assertEqual(
            later_rows,
            {
                "Y8-UAV-P08-IMAGENET": "READY_FOR_IMPLEMENTATION_AND_COST_GATE",
                "Y8-UAV-P08-UAVSTATS": "READY_AFTER_TRAIN_STATISTICS_AUDIT",
                "Y8-UAV-P08-YOLOPROCESSOR": "REUSE_PENDING_LOCAL_CODE_EQUIVALENCE",
            },
        )

    def test_manifest_b00_and_visual_hashes_still_match(self):
        manifest_check = self.audit["equivalence_checks"][
            "materialized_manifest_integrity"
        ]
        self.assertEqual(
            sha256_file(ROOT / manifest_check["path"]),
            manifest_check["expected_sha256"],
        )

        reports_check = self.audit["equivalence_checks"][
            "scientific_runs_reusable"
        ]
        self.assertEqual(reports_check["seeds"], [17, 29, 43])
        for report in reports_check["reports"]:
            path = ROOT / report["path"]
            self.assertEqual(sha256_file(path), report["sha256"])
            payload = load_json(path)
            self.assertEqual(payload["experiment_id"], "Y8-UAV-B00")
            self.assertTrue(all(payload["checks"].values()))

        visual = self.audit["equivalence_checks"]["visual_evidence"]
        self.assertEqual(sha256_file(ROOT / visual["artifact"]), visual["sha256"])
        self.assertEqual(visual["sample_count"], 20)

    def test_pinned_ultralytics_scaling_still_matches(self):
        scaling = self.audit["equivalence_checks"]["ultralytics_input_scaling"]
        source_path = ROOT / scaling["local_source_path"]
        self.assertEqual(sha256_file(source_path), scaling["expected_sha256"])
        self.assertIn(
            scaling["verified_operation"], source_path.read_text(encoding="utf-8")
        )
        self.assertFalse(scaling["imagenet_mean_std_applied"])

    def test_frozen_population_and_prohibited_steps(self):
        dataset = self.config["dataset"]
        with (ROOT / dataset["materialized_manifest"]).open(
            newline="", encoding="utf-8"
        ) as stream:
            rows = list(csv.DictReader(stream))

        self.assertEqual(len(rows), 3242)
        self.assertEqual(sum(row["dataset_role"] == "train" for row in rows), 2270)
        self.assertEqual(sum(row["dataset_role"] == "val" for row in rows), 972)
        self.assertEqual(len({row["source_file"] for row in rows}), 5)
        self.assertFalse(any("laura" in row["event"].lower() for row in rows))
        self.assertFalse(any(row["augmentation_applied"] == "True" for row in rows))
        self.assertFalse(any(row["dark_rgb_validity_used"] == "True" for row in rows))
        self.assertFalse(
            any(row["global_auto_contrast_applied"] == "True" for row in rows)
        )
        self.assertFalse(any(row["median_3x3_applied"] == "True" for row in rows))

    def test_alpha_and_final_event_guards_remain_fixed(self):
        alpha = self.audit["equivalence_checks"]["alpha_policy_match"]
        self.assertTrue(alpha["pass"])
        self.assertEqual(alpha["valid_when"], "alpha > 0")
        self.assertEqual(alpha["rejection_operator"], ">")
        self.assertEqual(alpha["rejection_threshold"], 0.5)
        self.assertFalse(alpha["dark_rgb_may_replace_alpha"])

        final_event = self.audit["equivalence_checks"]["final_event_sealed"]
        self.assertTrue(final_event["pass"])
        self.assertEqual(final_event["status"], "SEALED")
        self.assertEqual(final_event["manifest_references"], 0)
        self.assertEqual(final_event["scientific_run_source_reads"], 0)

    def test_audit_did_not_execute_or_advance(self):
        self.assertEqual(
            self.audit["equivalence_verdict"], "EXACT_CONTROL_REUSE_CONFIRMED"
        )
        self.assertEqual(self.audit["epochs_run_during_this_audit"], 0)
        self.assertEqual(self.audit["models_loaded_during_this_audit"], 0)
        self.assertEqual(self.audit["datasets_rebuilt_during_this_audit"], 0)
        self.assertEqual(self.audit["final_event_reads_during_this_audit"], 0)
        self.assertFalse(self.audit["parallel_m10_r160_job_touched"])


if __name__ == "__main__":
    unittest.main()
