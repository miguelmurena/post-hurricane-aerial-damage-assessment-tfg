import tempfile
import unittest
from pathlib import Path

from uavdamage.experiments.yolo.run_yolov8_uav_phase10_feasibility import (
    ZERO_AUGMENTATION,
    load_config,
    time_band,
    training_arguments,
    validate_variant,
)


class Yolov8UavPhase10FeasibilityTests(unittest.TestCase):
    def test_materialized_resolution_variants_match_the_frozen_population(self):
        config = load_config()
        for name, size in (
            ("resolution_128", 128),
            ("resolution_160", 160),
            ("resolution_192", 192),
            ("resolution_256", 256),
        ):
            variant, dataset_yaml, summary = validate_variant(config, name)
            self.assertEqual(variant["input_size"], size)
            self.assertTrue(dataset_yaml.is_file())
            self.assertEqual(summary["counts"], {"train": 2270, "validation": 972, "total": 3242})
            self.assertEqual(summary["final_event_audit"]["sealed_references"], 0)

    def test_time_bands_enforce_the_protocol_breakpoints(self):
        config = load_config()
        self.assertEqual(time_band(59.99, config), "WITHIN_TARGET")
        self.assertEqual(time_band(60.0, config), "REQUIRES_MIGUEL_APPROVAL_BEFORE_FULL_RUN")
        self.assertEqual(time_band(240.0, config), "REQUIRES_MIGUEL_APPROVAL_BEFORE_FULL_RUN")
        self.assertEqual(time_band(240.01, config), "HARD_STOP_ABOVE_FOUR_HOURS")

    def test_one_epoch_arguments_keep_training_controls_fixed(self):
        config = load_config()
        variant, dataset_yaml, _summary = validate_variant(config, "resolution_128")
        with tempfile.TemporaryDirectory() as temporary:
            arguments = training_arguments(
                config, variant, dataset_yaml, Path(temporary)
            )
        self.assertEqual(arguments["epochs"], 1)
        self.assertEqual(arguments["imgsz"], 128)
        self.assertEqual(arguments["batch"], 16)
        self.assertEqual(arguments["device"], "cpu")
        self.assertEqual(arguments["seed"], 17)
        self.assertFalse(arguments["amp"])
        self.assertTrue(all(arguments[name] == value for name, value in ZERO_AUGMENTATION.items()))


if __name__ == "__main__":
    unittest.main()
