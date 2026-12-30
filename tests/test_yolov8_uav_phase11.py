import copy
import unittest

import numpy as np
from ultralytics.utils.instance import Instances

from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as shared
from uavdamage.experiments.yolo.phase11.run_yolov8_uav_phase11 import (
    VARIANTS,
    build_run_config,
    exact_geometry_audit,
    load_config,
    require_full_run_approval,
    translation_geometry_audit,
    validate_variant,
)
from uavdamage.validity.yolov8_uav_validity import (
    RandomRightAngleRotation,
    RestoreInvalidPixels,
    ValidOnlyBrightness,
    ValidOnlyContrast,
    validity_tensor_from_semantic_mask,
)


class Yolov8UavPhase11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()

    def test_registered_family_order_and_r160_reference(self):
        self.assertEqual(tuple(self.config["screen"]["run_order"]), VARIANTS)
        self.assertEqual(
            self.config["scope_status"], "SUPERSEDED_TECHNICAL_PILOT"
        )
        self.assertEqual(self.config["status"], "SUPERSEDED_TECHNICAL_PILOT")
        self.assertFalse(self.config["scientific_training_authorized"])
        self.assertIsNone(self.config["execution_gate"]["first_requested_variant"])
        reference = self.config["reference"]
        self.assertEqual(reference["experiment_id"], "Y8-UAV-R160")
        self.assertEqual(reference["input_size"], 160)
        self.assertEqual(reference["context_margin_fraction"], 0.0)
        self.assertEqual(reference["augmentation"], "none")
        self.assertTrue(reference["reuse_without_retraining"])
        self.assertTrue(reference["do_not_combine_with_margin_10"])

    def test_superseded_pilot_cannot_start_scientific_training(self):
        config = copy.deepcopy(self.config)
        config["execution_gate"]["status"] = "FULL_RUN_APPROVED"
        config["execution_gate"]["full_run_variants_approved"] = ["flips_hv"]
        with self.assertRaisesRegex(RuntimeError, "superseded"):
            require_full_run_approval(config, "flips_hv")

    def test_each_variant_changes_only_its_registered_family(self):
        baseline = shared.load_config()
        for name in VARIANTS:
            candidate = build_run_config(self.config, name)
            self.assertEqual(candidate["training"]["imgsz"], 160)
            self.assertEqual(candidate["training"]["seed"], 17)
            self.assertEqual(candidate["training"]["epochs"], 30)
            self.assertTrue(candidate["phase11_augmentation"]["train_only"])
            self.assertEqual(
                candidate["phase11_augmentation"]["validation_augmentation"],
                "none",
            )
            expected = copy.deepcopy(baseline["training"]["augmentation"])
            expected.update(self.config["variants"][name]["ultralytics_augmentation"])
            self.assertEqual(candidate["training"]["augmentation"], expected)

    def test_all_variants_pass_frozen_input_and_final_event_checks(self):
        for name in VARIANTS:
            _candidate, rows, audit, _environment = validate_variant(
                self.config, name
            )
            self.assertEqual(len(rows), 3242)
            self.assertEqual(audit["counts"], {"TRAIN": 2270, "VALIDATION": 972})
            self.assertEqual(audit["final_event_audit"]["sealed_references"], 0)
            self.assertEqual(audit["source_data_reads_from_final_event"], 0)

    def test_right_angle_rotation_keeps_image_polygon_and_validity_aligned(self):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        image[0, 0] = (10, 20, 30)
        semantic = np.zeros((4, 4), dtype=np.uint8)
        semantic[0, 0] = 255
        segments = np.asarray([[[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]])
        instances = Instances(
            bboxes=np.asarray([[0.25, 0.25, 0.5, 0.5]], dtype=np.float32),
            segments=segments,
            bbox_format="xywh",
            normalized=True,
        )
        labels = {"img": image, "semantic_mask": semantic, "instances": instances}
        transform = RandomRightAngleRotation()
        params = {"quarter_turns": 1, "size": 4}
        labels = transform.apply_image(labels, params)
        labels = transform.apply_instances(labels, params)
        labels = transform.apply_semantic(labels, params)
        labels = RestoreInvalidPixels().apply_image(labels)
        self.assertEqual(int(labels["semantic_mask"][3, 0]), 255)
        self.assertTrue(np.array_equal(labels["img"][3, 0], np.zeros(3, dtype=np.uint8)))
        self.assertAlmostEqual(float(labels["instances"].segments[..., 0].min()), 0.0)
        self.assertAlmostEqual(float(labels["instances"].segments[..., 1].min()), 0.5)

    def test_photometric_transforms_preserve_invalid_black_pixels(self):
        image = np.full((3, 3, 3), 100, dtype=np.uint8)
        image[0, 0] = 0
        semantic = np.zeros((3, 3), dtype=np.uint8)
        semantic[0, 0] = 255
        for transform in (ValidOnlyContrast(0.1), ValidOnlyBrightness(0.1)):
            labels = {"img": image.copy(), "semantic_mask": semantic.copy()}
            labels = transform.apply_image(labels, {"factor": 1.1})
            labels = RestoreInvalidPixels().apply_image(labels)
            self.assertTrue(np.array_equal(labels["img"][0, 0], np.zeros(3, dtype=np.uint8)))

    def test_inverted_semantic_mask_maps_back_to_binary_validity(self):
        semantic = np.asarray([[0, 255], [255, 0]], dtype=np.uint8)
        validity = validity_tensor_from_semantic_mask(semantic)
        self.assertTrue(
            np.array_equal(validity.numpy(), np.asarray([[1.0, 0.0], [0.0, 1.0]]))
        )

    def test_translation_candidate_passes_registered_geometry_gate(self):
        rows = validate_variant(self.config, "translation_05")[1]
        audit = translation_geometry_audit(self.config, rows)
        self.assertEqual(audit["status"], "PASS")
        self.assertTrue(all(audit["checks"].values()))

    def test_exact_flip_rotation_raster_effect_passes_geometry_gate(self):
        rows = validate_variant(self.config, "rotations_90")[1]
        audit = exact_geometry_audit(self.config, rows)
        self.assertEqual(audit["status"], "PASS")
        self.assertTrue(all(audit["checks"].values()))


if __name__ == "__main__":
    unittest.main()
