"""First-block boundaries, resume safety, evidence checks and report fixtures."""
import copy
import unittest

from uavdamage.experiments.yolo.orthomosaic import run_yolov8_uav_orthomosaic_shadow_seed17 as driver
from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_shadow_runtime as rt
from uavdamage.reporting import report_yolov8_uav_orthomosaic_shadow_seed17 as report
from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_shadow_trainer import (
    ordinary_schedule,
    trainer_class,
)
from tests import pilot_cases as cases


class PilotCase(unittest.TestCase):
    driver = driver
    rt = rt
    report = report
    bootstrap = False
    brightness = False


class ConfigurationTests(cases.ConfigurationTests, PilotCase):
    def test_historical_shadow_parameters_cannot_change(self):
        config = rt.read_json(rt.CONFIG)
        for key, value in (("application_probability", 1.0), ("building_coverage_uniform", [.25, .5]),
                           ("seed", 29), ("validation_augmentation", "shadow")):
            changed = copy.deepcopy(config)
            changed["profile"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "shadow profile"):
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
    def test_shadow_draws_leave_global_random_streams_unchanged(self):
        import random
        import numpy as np
        import torch
        from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import a05_parameters
        profile = rt.read_json(rt.CONFIG)["profile"]
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        draws = [a05_parameters(profile, f"{i:064x}", e) for i in range(20) for e in range(30)]
        self.assertEqual(before[0], random.getstate())
        self.assertTrue(np.array_equal(before[1][1], np.random.get_state()[1]))
        self.assertTrue(torch.equal(before[2], torch.get_rng_state()))
        self.assertTrue(any(d["applied"] for d in draws))
        self.assertTrue(any(not d["applied"] for d in draws))
        self.assertEqual(draws, [a05_parameters(profile, f"{i:064x}", e) for i in range(20) for e in range(30)])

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
        self.assertIs(cls.build_dataset, ValiditySegmentationTrainer.build_dataset)
        for key,value in (("application_probability",1.),("validation_augmentation","shadow")):
            profile = dict(config["profile"], **{key:value})
            with self.assertRaises((RuntimeError, ValueError)):
                trainer_class(profile, {"seed":17,"close_mosaic":0})
        with self.assertRaises(ValueError):
            trainer_class(config["profile"], {"seed":17,"close_mosaic":10})


if __name__ == "__main__":
    unittest.main()
