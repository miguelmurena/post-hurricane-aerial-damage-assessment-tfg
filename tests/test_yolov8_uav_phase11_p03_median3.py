import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p03_median3 import (
    FAMILY,
    PROTOCOL_VERSION,
    VARIANT_ID,
    FrozenP03Median3Transform,
    P03Median3Error,
    apply_median3,
    validate_profile,
)
from uavdamage.experiments.yolo.phase11.audit_yolov8_uav_phase11_p03_median3 import validate_shared_evidence
from uavdamage.experiments.yolo.phase11.run_yolov8_uav_phase11_p03_timing import (
    load_candidate,
)
from uavdamage.experiments.yolo.phase11 import run_yolov8_uav_phase11_p03_scientific as scientific


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_phase11_p03_median3.json"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
SHARED = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/pretraining_inventory.json"
TIMING = ROOT / "reports/yolov8_uav/Y8-UAV-P03-MEDIAN3/timing_epoch.json"


class P03Median3Tests(unittest.TestCase):
    def test_apply_median3_matches_opencv_then_restores_invalid_black(self):
        image = np.asarray(
            [
                [[10, 20, 30], [10, 20, 30], [10, 20, 30]],
                [[10, 20, 30], [255, 0, 255], [10, 20, 30]],
                [[10, 20, 30], [10, 20, 30], [200, 210, 220]],
            ],
            dtype=np.uint8,
        )
        valid = np.ones((3, 3), dtype=bool)
        valid[2, 2] = False
        expected = cv2.medianBlur(np.ascontiguousarray(image), 3)
        expected[~valid] = 0
        actual = apply_median3(image, valid)
        self.assertTrue(np.array_equal(actual, expected))
        self.assertEqual(actual[2, 2].tolist(), [0, 0, 0])

    def test_isolated_impulse_is_removed_without_changing_input(self):
        image = np.full((5, 5, 3), 40, dtype=np.uint8)
        image[2, 2] = [255, 0, 180]
        original = image.copy()
        result = apply_median3(image, np.ones((5, 5), dtype=bool))
        self.assertEqual(result[2, 2].tolist(), [40, 40, 40])
        self.assertTrue(np.array_equal(image, original))

    def test_transform_uses_inverted_semantic_validity(self):
        profile = json.loads(CONFIG.read_text(encoding="utf-8"))["profile"]
        transform = FrozenP03Median3Transform(profile)
        image = np.full((3, 3, 3), 50, dtype=np.uint8)
        image[1, 1] = [250, 0, 250]
        labels = {
            "img": image,
            "semantic_mask": np.asarray(
                [[0, 0, 0], [0, 0, 0], [0, 0, 255]], dtype=np.uint8
            ),
        }
        transformed = transform.apply_image(labels)
        self.assertEqual(transformed["img"][1, 1].tolist(), [50, 50, 50])
        self.assertEqual(transformed["img"][2, 2].tolist(), [0, 0, 0])
        self.assertEqual(transformed["_phase11_parameters"]["kernel_size"], 3)

    def test_profile_fails_closed_if_kernel_or_stage_changes(self):
        profile = json.loads(CONFIG.read_text(encoding="utf-8"))["profile"]
        self.assertEqual(validate_profile(profile)["family"], FAMILY)
        changed = dict(profile)
        changed["kernel_size"] = 5
        with self.assertRaises(P03Median3Error):
            validate_profile(changed)
        changed = dict(profile)
        changed["pixel_application_stage"] = "native crop"
        with self.assertRaises(P03Median3Error):
            validate_profile(changed)

    def test_config_records_p03_closure_and_current_p04_state(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        state = json.loads(STATE.read_text(encoding="utf-8"))
        self.assertEqual(config["candidate_id"], VARIANT_ID)
        self.assertEqual(config["transform_protocol_version"], PROTOCOL_VERSION)
        self.assertEqual(config["definition_decision"], "B00_ISOLATED_96")
        self.assertTrue(config["definition_approved"])
        self.assertTrue(config["timing_epoch_authorized"])
        self.assertTrue(config["timing_epoch_completed"])
        self.assertTrue(config["timing_authorization_consumed"])
        self.assertFalse(config["scientific_training_authorized"])
        self.assertTrue(config["scientific_authorization_consumed"])
        self.assertTrue(config["scientific_candidate_metrics_may_be_viewed"])
        self.assertTrue(config["candidate_metrics_may_be_viewed"])
        self.assertFalse(config["next_candidate_preparation_authorized"])
        self.assertEqual(state["current_candidate"]["logical_id"], "Y8-UAV-P04-MASK")
        self.assertEqual(
            state["current_candidate"]["definition_decision"],
            "B00_MASK_RELEASED_POLYGON_BLACK_EXTERIOR",
        )
        self.assertTrue(state["current_candidate"]["definition_approved"])
        self.assertFalse(state["current_candidate"]["timing_epoch_authorized"])
        self.assertFalse(state["current_candidate"]["timing_epoch_completed"])
        self.assertTrue(
            state["current_candidate"]["timing_authorization_consumed"]
        )
        self.assertFalse(state["current_candidate"]["scientific_training_authorized"])
        self.assertTrue(state["current_candidate"]["scientific_training_completed"])
        self.assertTrue(
            state["current_candidate"]["scientific_authorization_consumed"]
        )
        self.assertTrue(state["current_candidate"]["candidate_metrics_may_be_viewed"])
        self.assertTrue(state["current_candidate"]["review_closed"])
        self.assertFalse(state["next_candidate_locked_until_current_closure"])
        self.assertFalse(state["next_candidate_preparation_authorized"])
        self.assertEqual(config["closure"]["pipeline_decision"], "REJECT")
        self.assertFalse(config["closure"]["median3_included_in_pipeline"])
        self.assertFalse(config["closure"]["later_seeds_authorized"])
        self.assertTrue(
            any(
                item["logical_id"] == VARIANT_ID
                and item["pipeline_decision"] == "REJECT"
                and item["later_seeds_authorized"] is False
                for item in state["closed_candidates"]
            )
        )

    def test_scientific_runner_is_exactly_one_seed17_30_epoch_p03_run(self):
        candidate = json.loads(CONFIG.read_text(encoding="utf-8"))
        run = scientific.build_run_config(candidate)
        self.assertEqual(run["experiment_id"], VARIANT_ID)
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["seed"], 17)
        self.assertEqual(run["training"]["imgsz"], 96)
        self.assertEqual(run["training"]["batch"], 16)
        self.assertEqual(run["training"]["workers"], 0)
        self.assertTrue(run["training"]["deterministic"])
        self.assertFalse(run["training"]["amp"])
        self.assertTrue(
            all(float(value) == 0.0 for value in run["training"]["augmentation"].values())
        )
        self.assertEqual(run["phase11_augmentation"], candidate["profile"])
        self.assertFalse(run["phase11_screen"]["keep_or_definitive_reject_allowed"])
        self.assertFalse(run["phase11_screen"]["next_candidate_preparation_authorized"])
        self.assertFalse(candidate["scientific_authorization"]["later_seed_authorized"])
        self.assertFalse(candidate["scientific_authorization"]["p04_preparation_authorized"])
        with self.assertRaisesRegex(RuntimeError, "scientific status changed"):
            scientific.load_candidate()

    def test_timing_result_passes_and_runner_refuses_a_repeat(self):
        timing = json.loads(TIMING.read_text(encoding="utf-8"))
        self.assertEqual(timing["status"], "PASS")
        self.assertEqual(timing["complete_timing_epochs"], 1)
        self.assertTrue(all(timing["checks"].values()))
        self.assertFalse(timing["metrics_used_for_scientific_selection"])
        self.assertFalse(timing["metrics_extracted_to_timing_report"])
        self.assertFalse(timing["metrics_interpreted"])
        self.assertEqual(timing["time_band"], "WITHIN_TARGET")
        self.assertEqual(timing["projected_30_epoch_minutes"], 33.83695)
        with self.assertRaisesRegex(RuntimeError, "timing status changed"):
            load_candidate()

    def test_shared_evidence_accepts_current_status_but_keeps_immutable_gates(self):
        shared = json.loads(SHARED.read_text(encoding="utf-8"))
        self.assertEqual(shared["status"], "P02_SEED17_COMPLETE_AWAITING_MIGUEL_REVIEW")
        validate_shared_evidence(shared)
        changed = json.loads(SHARED.read_text(encoding="utf-8"))
        changed["leakage_and_final_event"]["sealed_references"] = 1
        with self.assertRaises(Exception):
            validate_shared_evidence(changed)


if __name__ == "__main__":
    unittest.main()
