import json
import unittest
from pathlib import Path

import numpy as np

from uavdamage.experiments.yolo.phase11.audit_yolov8_uav_phase11_p04_mask import validate_shared_evidence
from uavdamage.experiments.yolo.run_yolov8_uav_phase9_baseline import augmentation_profile
from uavdamage.experiments.yolo.phase11.run_yolov8_uav_phase11_p04_scientific import (
    build_run_config as build_scientific_run_config,
    load_candidate as load_scientific_candidate,
)
from uavdamage.experiments.yolo.phase11.run_yolov8_uav_phase11_p04_timing import (
    build_timing_config,
    load_candidate,
)
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p04_mask import (
    CANONICAL_ALIAS,
    FAMILY,
    PROTOCOL_VERSION,
    VARIANT_ID,
    FrozenP04MaskTransform,
    P04MaskError,
    apply_masked_building,
    building_mask_from_yolo_label,
    validate_profile,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_phase11_p04_mask.json"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
SHARED = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/pretraining_inventory.json"
VALIDITY_ADAPTER = ROOT / "uavdamage/validity/yolov8_uav_validity.py"


class P04MaskTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(CONFIG.read_text(encoding="utf-8"))

    def test_mask_keeps_building_and_blacks_exterior_and_invalid(self):
        image = np.arange(6 * 6 * 3, dtype=np.uint8).reshape(6, 6, 3)
        valid = np.ones((6, 6), dtype=bool)
        valid[0, :] = False
        image[~valid] = 0
        building = np.zeros((6, 6), dtype=bool)
        building[2:5, 2:5] = True
        original = image.copy()
        result = apply_masked_building(image, valid, building)
        self.assertTrue(np.array_equal(result[valid & building], image[valid & building]))
        self.assertTrue(np.all(result[~building] == 0))
        self.assertTrue(np.all(result[~valid] == 0))
        self.assertTrue(np.array_equal(image, original))

    def test_mask_requires_valid_building_support(self):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        valid = np.ones((4, 4), dtype=bool)
        building = np.zeros((4, 4), dtype=bool)
        with self.assertRaises(P04MaskError):
            apply_masked_building(image, valid, building)

    def test_full_canvas_building_is_a_valid_identity_case(self):
        image = np.full((4, 4, 3), 80, dtype=np.uint8)
        valid = np.ones((4, 4), dtype=bool)
        building = np.ones((4, 4), dtype=bool)
        self.assertTrue(
            np.array_equal(apply_masked_building(image, valid, building), image)
        )

    def test_frozen_yolo_polygon_preserves_canvas_padding(self):
        mask = building_mask_from_yolo_label(
            "0 0.0 0.25 1.0 0.25 1.0 0.75 0.0 0.75\n", size=8
        )
        self.assertEqual(mask.shape, (8, 8))
        self.assertTrue(mask.any())
        self.assertFalse(mask[0].any())
        self.assertFalse(mask[-1].any())

    def test_transform_uses_exact_frozen_label_not_loader_resampling(self):
        image = np.full((96, 96, 3), 120, dtype=np.uint8)
        semantic = np.zeros((96, 96), dtype=np.uint8)
        semantic[0, :] = 255
        exact_label = "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n"
        labels = {
            "img": image,
            "semantic_mask": semantic,
            "_phase11_exact_yolo_label": exact_label,
        }
        building = building_mask_from_yolo_label(exact_label, size=96)
        transform = FrozenP04MaskTransform(self.config["profile"])
        transformed = transform.apply_image(labels)
        self.assertTrue(np.all(transformed["img"][~building] == 0))
        self.assertTrue(np.all(transformed["img"][semantic == 255] == 0))
        self.assertEqual(transformed["_phase11_parameters"]["variant_id"], VARIANT_ID)
        self.assertEqual(
            transformed["_phase11_parameters"]["canonical_alias"], CANONICAL_ALIAS
        )

    def test_profile_fails_closed_if_support_or_scope_changes(self):
        profile = self.config["profile"]
        self.assertEqual(validate_profile(profile)["family"], FAMILY)
        changed = dict(profile)
        changed["building_support"] = "bounding box"
        with self.assertRaises(P04MaskError):
            validate_profile(changed)
        changed = dict(profile)
        changed["application_scope"] = "train_only"
        with self.assertRaises(P04MaskError):
            validate_profile(changed)

    def test_config_records_owner_closure_and_retains_b00(self):
        state = json.loads(STATE.read_text(encoding="utf-8"))
        self.assertEqual(self.config["candidate_id"], VARIANT_ID)
        self.assertEqual(self.config["canonical_alias"], CANONICAL_ALIAS)
        self.assertEqual(self.config["transform_protocol_version"], PROTOCOL_VERSION)
        self.assertEqual(
            self.config["status"],
            "CLOSED_RETAIN_B00_REJECT_MASK_NO_LATER_SEEDS",
        )
        self.assertTrue(self.config["definition_approved"])
        self.assertFalse(self.config["timing_epoch_authorized"])
        self.assertFalse(self.config["timing_epoch_completed"])
        self.assertTrue(self.config["timing_authorization_consumed"])
        self.assertFalse(self.config["scientific_training_authorized"])
        self.assertTrue(self.config["scientific_training_completed"])
        self.assertTrue(self.config["scientific_authorization_consumed"])
        self.assertTrue(
            self.config["scientific_authorization"]["timing_bypass_authorized"]
        )
        self.assertEqual(self.config["scientific_authorization"]["epochs"], 30)
        self.assertEqual(self.config["scientific_authorization"]["seed"], 17)
        self.assertTrue(self.config["candidate_metrics_may_be_viewed"])
        self.assertEqual(
            self.config["scientific_result"]["decision"],
            "NEEDS FULL DATA — INCONCLUSIVE",
        )
        self.assertFalse(self.config["scientific_result"]["keep_allowed"])
        self.assertEqual(self.config["scientific_result"]["epochs_completed"], 30)
        self.assertEqual(self.config["closure"]["pipeline_decision"], "REJECT")
        self.assertEqual(
            self.config["closure"]["retained_pipeline_control"], "Y8-UAV-B00"
        )
        self.assertFalse(
            self.config["closure"]["masked_building_included_in_pipeline"]
        )
        self.assertFalse(self.config["closure"]["later_seeds_authorized"])
        self.assertFalse(self.config["next_candidate_preparation_authorized"])
        self.assertEqual(
            self.config["environment"]["required_pillow_version"], "12.3.0"
        )
        closed = next(
            row
            for row in state["closed_candidates"]
            if row["logical_id"] == VARIANT_ID
        )
        self.assertEqual(
            closed["scientific_decision"], "NEEDS FULL DATA — INCONCLUSIVE"
        )
        self.assertEqual(closed["pipeline_decision"], "REJECT")
        self.assertEqual(closed["retained_pipeline_control"], "Y8-UAV-B00")
        self.assertFalse(closed["masked_building_included_in_pipeline"])
        self.assertFalse(closed["later_seeds_authorized"])
        self.assertTrue(state["next_candidate_locked_until_current_closure"])
        self.assertFalse(state["next_candidate_preparation_authorized"])

    def test_timing_runner_is_exactly_one_seed17_epoch(self):
        candidate = self.config
        run = build_timing_config(candidate)
        self.assertEqual(run["experiment_id"], VARIANT_ID)
        self.assertEqual(run["training"]["epochs"], 1)
        self.assertEqual(run["training"]["seed"], 17)
        self.assertEqual(run["training"]["imgsz"], 96)
        self.assertEqual(run["training"]["batch"], 16)
        self.assertEqual(run["training"]["workers"], 0)
        self.assertTrue(run["training"]["deterministic"])
        self.assertFalse(run["training"]["amp"])
        self.assertTrue(
            all(
                float(value) == 0.0
                for value in run["training"]["augmentation"].values()
            )
        )
        self.assertTrue(run["phase11_candidate"]["model_metrics_prohibited"])
        self.assertFalse(
            run["phase11_candidate"]["scientific_training_authorized"]
        )
        self.assertEqual(augmentation_profile(run), self.config["profile"])

    def test_timing_runner_refuses_retry_without_new_authorization(self):
        with self.assertRaisesRegex(RuntimeError, "timing status changed"):
            load_candidate()

    def test_scientific_runner_is_exactly_one_seed17_30_epoch_run(self):
        candidate = self.config
        run = build_scientific_run_config(candidate)
        self.assertEqual(run["experiment_id"], VARIANT_ID)
        self.assertEqual(run["training"]["epochs"], 30)
        self.assertEqual(run["training"]["seed"], 17)
        self.assertEqual(run["training"]["imgsz"], 96)
        self.assertEqual(run["training"]["batch"], 16)
        self.assertEqual(run["training"]["workers"], 0)
        self.assertTrue(run["training"]["deterministic"])
        self.assertFalse(run["training"]["amp"])
        self.assertTrue(
            all(
                float(value) == 0.0
                for value in run["training"]["augmentation"].values()
            )
        )
        self.assertEqual(augmentation_profile(run), self.config["profile"])
        self.assertTrue(run["phase11_screen"]["timing_bypass_authorized"])
        self.assertFalse(
            run["phase11_screen"]["keep_or_definitive_reject_allowed"]
        )

    def test_scientific_runner_refuses_repeat_after_completed_result(self):
        with self.assertRaisesRegex(RuntimeError, "scientific status changed"):
            load_scientific_candidate()

    def test_shared_population_and_final_event_gate_remain_valid(self):
        shared = json.loads(SHARED.read_text(encoding="utf-8"))
        validate_shared_evidence(shared)
        changed = json.loads(SHARED.read_text(encoding="utf-8"))
        changed["leakage_and_final_event"]["sealed_references"] = 1
        with self.assertRaises(Exception):
            validate_shared_evidence(changed)

    def test_validity_loader_exposes_p04_profile_family(self):
        text = VALIDITY_ADAPTER.read_text(encoding="utf-8")
        self.assertIn('family == "p04_masked_building_b00"', text)
        self.assertIn("FrozenP04MaskTransform", text)


if __name__ == "__main__":
    unittest.main()
