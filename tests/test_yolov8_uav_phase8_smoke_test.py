import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics.utils.loss import v8SegmentationLoss

from uavdamage.experiments.yolo.run_yolov8_uav_phase8_cpu_audit import compare_states, metric_comparison
from uavdamage.experiments.yolo.run_yolov8_uav_phase8_smoke_test import load_config, select_subset
from uavdamage.validity.uav_alpha_validity import should_reject_crop
from uavdamage.validity.yolov8_uav_validity import (
    load_validity_mask,
    masked_single_mask_loss,
    validity_path_for_image,
)


class Yolov8UavPhase8SmokeTests(unittest.TestCase):
    def test_phase8_config_is_one_epoch_without_augmentation(self):
        config = load_config()
        self.assertEqual(config["status"], "COMPLETE_CPU_BACKEND_APPROVED")
        self.assertEqual(config["environment"]["ultralytics"], "8.4.104")
        self.assertEqual(config["training"]["epochs"], 1)
        self.assertEqual(config["training"]["batch"], 16)
        self.assertEqual(config["training"]["imgsz"], 96)
        reporting = config["reporting"]
        self.assertEqual(reporting["training_loss_comparison_y_scale"], "linear")
        self.assertEqual(
            reporting["binary_log_loss_function_figure"]["x_axis"],
            "predicted_probability",
        )
        self.assertTrue(reporting["binary_log_loss_function_figure"]["illustrative_not_experimental"])
        cpu_audit = config["cpu_determinism_audit"]
        self.assertEqual(cpu_audit["repetitions"], 2)
        self.assertEqual(cpu_audit["device"], "cpu")
        self.assertFalse(cpu_audit["amp"])
        decision = config["backend_decision"]
        self.assertEqual(decision["backend"], "cpu")
        self.assertTrue(decision["phase_8_closed"])
        self.assertFalse(decision["phase_9_start_authorized"])
        self.assertTrue(all(value == 0.0 for value in config["training"]["augmentation"].values()))

    def test_cpu_repeatability_excludes_runtime_but_not_model_metrics(self):
        comparison = metric_comparison(
            {"train/box_loss": 1.25, "time": 7.0},
            {"train/box_loss": 1.25, "time": 2.0},
        )
        self.assertTrue(comparison["exact_match"])
        self.assertEqual(comparison["maximum_absolute_difference"], 0.0)
        self.assertEqual(comparison["excluded_runtime_rows"][0]["metric"], "time")

    def test_cpu_checkpoint_comparison_requires_exact_tensor_values(self):
        first = {"weight": torch.tensor([1.0, 2.0]), "counter": torch.tensor(3)}
        identical = {"weight": torch.tensor([1.0, 2.0]), "counter": torch.tensor(3)}
        changed = {"weight": torch.tensor([1.0, 2.1]), "counter": torch.tensor(3)}
        self.assertTrue(compare_states(first, identical)["exact_match"])
        self.assertFalse(compare_states(first, changed)["exact_match"])

    def test_all_valid_mask_reproduces_ordinary_ultralytics_loss(self):
        torch.manual_seed(17)
        gt = torch.randint(0, 2, (2, 8, 8), dtype=torch.float32)
        pred = torch.randn(2, 3)
        proto = torch.randn(3, 8, 8)
        boxes = torch.tensor([[0.0, 0.0, 8.0, 8.0], [1.0, 1.0, 7.0, 7.0]])
        area = torch.tensor([1.0, 0.5625])
        ordinary = v8SegmentationLoss.single_mask_loss(gt, pred, proto, boxes, area)
        masked = masked_single_mask_loss(gt, pred, proto, boxes, area, torch.ones(8, 8))
        self.assertTrue(torch.allclose(ordinary, masked, rtol=0.0, atol=1e-7))

    def test_invalid_pixels_have_zero_segmentation_gradient(self):
        gt = torch.zeros((1, 4, 4))
        pred = torch.ones((1, 1))
        proto = torch.zeros((1, 4, 4), requires_grad=True)
        box = torch.tensor([[0.0, 0.0, 4.0, 4.0]])
        area = torch.tensor([1.0])
        validity = torch.ones((4, 4))
        validity[:, :2] = 0
        loss = masked_single_mask_loss(gt, pred, proto, box, area, validity)
        loss.backward()
        self.assertTrue(torch.equal(proto.grad[0, :, :2], torch.zeros((4, 2))))
        self.assertTrue(torch.any(proto.grad[0, :, 2:] != 0))

    def test_dark_rgb_does_not_change_validity(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary) / "dataset"
            image_dir = dataset / "images" / "train"
            validity_dir = dataset / "validity" / "train"
            image_dir.mkdir(parents=True)
            validity_dir.mkdir(parents=True)
            image_path = image_dir / "sample.png"
            Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8), mode="RGB").save(image_path)
            Image.fromarray(np.full((4, 4), 255, dtype=np.uint8), mode="L").save(
                validity_dir / "sample.valid.png"
            )
            loaded = load_validity_mask(image_path, (4, 4))
            self.assertTrue(torch.equal(loaded, torch.ones((4, 4))))

    def test_validity_path_is_fail_closed(self):
        expected = Path("root/dataset/validity/val/sample.valid.png")
        self.assertEqual(validity_path_for_image("root/dataset/images/val/sample.png"), expected)
        with self.assertRaises(ValueError):
            validity_path_for_image("root/other/sample.png")

    def test_strict_alpha_rejection_boundary_is_unchanged(self):
        self.assertFalse(should_reject_crop(0.5))
        self.assertTrue(should_reject_crop(0.500001))

    def test_subset_is_deterministic_and_group_safe(self):
        config = load_config()
        rows = []
        for role, cell_count, per_cell in (("TRAIN", 19, 5), ("VALIDATION", 20, 3)):
            for cell in range(cell_count):
                available = 1 if role == "VALIDATION" and cell == 19 else per_cell
                for index in range(available):
                    sample = f"{role}-{cell}-{index}"
                    rows.append(
                        {
                            "sample_id": sample,
                            "future_split": role,
                            "source_file": f"source-{cell // 4}",
                            "event": "Hurricane Ian",
                            "label": f"class-{cell % 4}",
                            "class_id": str(cell % 4),
                            "building_group_id": f"building-{sample}",
                            "split_group_id": f"split-{sample}",
                            "augmentation_applied": "False",
                            "dark_rgb_validity_used": "False",
                        }
                    )
        first = select_subset(rows, config)
        second = select_subset(list(reversed(rows)), config)
        self.assertEqual([row["sample_id"] for row in first], [row["sample_id"] for row in second])
        self.assertEqual(len(first), 115)


if __name__ == "__main__":
    unittest.main()
