"""First-block boundaries, resume safety, evidence checks and report fixtures."""
import copy
import unittest
from unittest.mock import patch

from uavdamage.experiments.yolo.orthomosaic import run_yolov8_uav_orthomosaic_flips_brightness_seed17 as driver
from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_flips_brightness_runtime as rt
from uavdamage.reporting import report_yolov8_uav_orthomosaic_flips_brightness_seed17 as report
from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_brightness_trainer import (
    ordinary_schedule,
    trainer_class,
)
from tests import pilot_cases as cases


class PilotCase(unittest.TestCase):
    driver = driver
    rt = rt
    report = report
    bootstrap = False
    brightness = True


class ConfigurationTests(cases.ConfigurationTests, PilotCase):
    def test_frozen_brightness_and_flip_parameters_cannot_change(self):
        config = rt.read_json(rt.CONFIG)
        for key, value in (("seed", 29), ("validation_augmentation", "brightness")):
            changed = copy.deepcopy(config)
            changed["profile"][key] = value
            with self.assertRaises(ValueError):
                rt.validate_config(changed)
        for key, value in (("factor_uniform", [.8, 1.2]), ("application_probability", .5)):
            changed = copy.deepcopy(config)
            changed["profile"]["brightness"][key] = value
            with self.assertRaisesRegex(ValueError, "Brightness"):
                rt.validate_config(changed)
        changed = copy.deepcopy(config)
        changed["profile"]["flips"]["horizontal_probability"] = 1.
        with self.assertRaisesRegex(ValueError, "flip profile"):
            rt.validate_config(changed)


class DeadlineTests(cases.DeadlineTests, PilotCase):
    pass


class OrchestrationTests(cases.OrchestrationTests, PilotCase):
    pass


class IntegrityTests(cases.IntegrityTests, PilotCase):
    pass


class RuleTests(cases.RuleTests, PilotCase):
    pass


class FullReportTests(cases.FullReportTests, PilotCase):
    pass


class OrdinaryLoaderTests(unittest.TestCase):
    def test_brightness_leaves_global_rng_and_flip_decisions_unchanged(self):
        import random
        import numpy as np
        import torch
        from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_brightness_trainer import (
            brightness_factor,
        )
        from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import flip_parameters
        profile = rt.read_json(rt.CONFIG)["profile"]
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        flips = [flip_parameters(profile["flips"], f"{i:064x}", e) for i in range(20) for e in range(30)]
        draws = [brightness_factor(profile, f"{i:064x}", e) for i in range(20) for e in range(30)]
        self.assertEqual(before[0], random.getstate())
        self.assertTrue(np.array_equal(before[1][1], np.random.get_state()[1]))
        self.assertTrue(torch.equal(before[2], torch.get_rng_state()))
        self.assertTrue(all(.9 <= d <= 1.1 for d in draws))
        self.assertTrue(any(d < 1 for d in draws) and any(d > 1 for d in draws))
        self.assertEqual(draws, [brightness_factor(profile, f"{i:064x}", e) for i in range(20) for e in range(30)])
        self.assertEqual(
            flips, [flip_parameters(profile["flips"], f"{i:064x}", e) for i in range(20) for e in range(30)]
        )

    def test_every_epoch_is_ordinary_and_reproducible_without_changing_global_rng(self):
        import torch
        import numpy as np
        from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import RuntimeTrace
        ids = tuple(f"{i:064x}" for i in range(21))
        torch_state = torch.get_rng_state().clone()
        numpy_state = np.random.get_state()
        schedule = ordinary_schedule(ids)
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        self.assertTrue(np.array_equal(numpy_state[1], np.random.get_state()[1]))
        self.assertEqual(schedule.epochs, ordinary_schedule(ids).epochs)
        self.assertNotEqual(schedule.epochs[0], schedule.epochs[1])
        self.assertTrue(all(len(e) == len(ids) and set(e) == set(ids) for e in schedule.epochs))
        trace = RuntimeTrace(schedule)
        trace.observe_batch(0, [s+'.png' for s in schedule.epochs[0][:16]])
        with self.assertRaises(ValueError):
            trace.observe_batch(0, [schedule.epochs[0][0]+'.png']*5)

    def test_model_loss_and_sampling_are_the_original_factories(self):
        from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer
        config = rt.read_json(rt.CONFIG)
        cls = trainer_class(config["profile"], {"seed":17,"close_mosaic":0})
        self.assertIs(cls.get_model, ValiditySegmentationTrainer.get_model)
        self.assertIsNot(cls.build_dataset, ValiditySegmentationTrainer.build_dataset)
        for key,value in (("seed",29),("validation_augmentation","brightness")):
            profile = dict(config["profile"], **{key:value})
            with self.assertRaises((RuntimeError, ValueError)):
                trainer_class(profile, {"seed":17,"close_mosaic":0})
        with self.assertRaises(ValueError):
            trainer_class(config["profile"], {"seed":17,"close_mosaic":10})


class CombinationTests(RuleTests):
    def test_both_comparators_must_pass_even_when_primary_passes(self):
        control = self.fixture()
        flips = copy.deepcopy(control)
        candidate = copy.deepcopy(control)
        flips["equal_orthomosaic_mean_macro_f1"] = .48
        candidate["equal_orthomosaic_mean_macro_f1"] = .485
        candidate["pooled"]["damage_and_ignore_aware_segmentation"]["combined_major_destroyed_recall"] = .6
        candidate["dangerous_false_negative_count"] = 80
        result = report.combined_comparison({"control": control, "flips": flips, "flips_brightness": candidate},
                                            rt.read_json(rt.CONFIG)["decision_rule"])
        self.assertEqual(result["incremental_vs_flips"]["pilot_screen"], "PASS_REGISTERED_CRITERIA")
        self.assertEqual(result["total_vs_control"]["pilot_screen"], "FAIL_REGISTERED_CRITERIA")
        self.assertEqual(result["pilot_screen"], "FAIL_REGISTERED_CRITERIA")
        self.assertFalse(result["keep_allowed"])

    def test_identity_to_flips_is_not_an_incremental_improvement(self):
        control = self.fixture()
        candidate = copy.deepcopy(control)
        candidate["pooled"]["damage_and_ignore_aware_segmentation"]["combined_major_destroyed_recall"] = .6
        candidate["dangerous_false_negative_count"] = 80
        result = report.combined_comparison({"control": control, "flips": candidate, "flips_brightness": candidate},
                                            rt.read_json(rt.CONFIG)["decision_rule"])
        self.assertEqual(result["total_vs_control"]["pilot_screen"], "PASS_REGISTERED_CRITERIA")
        self.assertEqual(result["incremental_vs_flips"]["pilot_screen"], "FAIL_REGISTERED_CRITERIA")
        self.assertEqual(result["pilot_screen"], "FAIL_REGISTERED_CRITERIA")

    def test_pixels_clip_without_wraparound_and_targets_remain_identical(self):
        import numpy as np
        from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_brightness_trainer import (
            MildBrightnessTransform,
        )

        profile = rt.read_json(rt.CONFIG)["profile"]
        original = np.array([[[250, 100, 0], [99, 100, 101]]], dtype=np.uint8)
        target = object()
        labels = {"img": original, "im_file": "a.png", "_phase11_epoch": 0,
                  "semantic_mask": np.array([[0, 255]], dtype=np.uint8), "instances": target}
        with patch(
            "uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_brightness_trainer.brightness_factor",
            return_value=1.1,
        ):
            out = MildBrightnessTransform(profile)(labels)
        self.assertEqual(out["img"].tolist(), [[[255, 110, 0], [0, 0, 0]]])
        self.assertIs(out["instances"], target)
        self.assertEqual(out["semantic_mask"].tolist(), [[0, 255]])


if __name__ == "__main__":
    unittest.main()
