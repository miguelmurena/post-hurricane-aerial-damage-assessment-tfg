import copy
import json
import unittest
from pathlib import Path

from uavdamage.validity.validate_yolov8_uav_protocol import validate_protocol


PROTOCOL_PATH = Path("configs/yolov8_uav_protocol.json")


class Yolov8UavProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with PROTOCOL_PATH.open("r", encoding="utf-8") as handle:
            cls.protocol = json.load(handle)

    def test_frozen_protocol_passes(self):
        validate_protocol(copy.deepcopy(self.protocol))

    def test_phase8_environment_is_pinned(self):
        model = self.protocol["model"]
        self.assertEqual(model["ultralytics_version"], "8.4.104")
        self.assertEqual(model["torch_version"], "2.13.0")
        self.assertEqual(
            model["initial_weights_sha256"],
            "a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c",
        )

    def test_phase9_backend_is_approved_cpu_without_amp(self):
        training = self.protocol["training"]
        self.assertEqual(training["device"], "cpu")
        self.assertFalse(training["amp"])
        self.assertEqual(training["backend_approved_by_miguel"], "2026-08-10")

    def test_protocol_rejects_backend_change(self):
        changed = copy.deepcopy(self.protocol)
        changed["training"]["device"] = "mps"
        with self.assertRaisesRegex(ValueError, "backend"):
            validate_protocol(changed)

    def test_log_loss_function_figure_is_probability_based_and_explanatory(self):
        visualization = self.protocol["metrics"]["loss_function_visualization"]
        self.assertEqual(visualization["function"], "binary_cross_entropy_log_loss")
        self.assertEqual(visualization["x_axis"], "predicted_probability")
        self.assertTrue(visualization["does_not_replace_epoch_loss_curves"])
        self.assertTrue(visualization["illustrative_not_experimental"])

    def test_baseline_rejects_nonzero_augmentation(self):
        changed = copy.deepcopy(self.protocol)
        changed["baseline_augmentation"]["ultralytics_arguments"]["mosaic"] = 1.0
        with self.assertRaisesRegex(ValueError, "mosaic"):
            validate_protocol(changed)

    def test_alpha_threshold_comparison_must_remain_strict(self):
        changed = copy.deepcopy(self.protocol)
        changed["alpha_validity"]["building_polygon_invalid_fraction_operator"] = ">="
        with self.assertRaisesRegex(ValueError, "strict"):
            validate_protocol(changed)

    def test_dark_rgb_heuristic_cannot_be_reintroduced(self):
        changed = copy.deepcopy(self.protocol)
        changed["alpha_validity"]["dark_rgb_is_validity_signal"] = True
        with self.assertRaisesRegex(ValueError, "Dark RGB"):
            validate_protocol(changed)

    def test_final_event_cannot_select_checkpoint(self):
        changed = copy.deepcopy(self.protocol)
        changed["final_event"]["prohibited_uses"].remove("checkpoint_selection")
        with self.assertRaisesRegex(ValueError, "checkpoint_selection"):
            validate_protocol(changed)

    def test_final_event_must_remain_declared_and_sealed(self):
        changed = copy.deepcopy(self.protocol)
        changed["final_event"]["status"] = "UNDECLARED"
        with self.assertRaisesRegex(ValueError, "declared and sealed"):
            validate_protocol(changed)

    def test_final_event_name_cannot_change_silently(self):
        changed = copy.deepcopy(self.protocol)
        changed["final_event"]["canonical_name"] = "Hurricane Example"
        with self.assertRaisesRegex(ValueError, "Unexpected final event"):
            validate_protocol(changed)


if __name__ == "__main__":
    unittest.main()
