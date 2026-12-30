"""First-block boundaries, resume safety, evidence checks and report fixtures."""
import unittest

from uavdamage.experiments.yolo.orthomosaic import run_yolov8_uav_orthomosaic_flips_seed17 as driver
from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_flips_runtime as rt
from uavdamage.reporting import report_yolov8_uav_orthomosaic_flips_seed17 as report
from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_trainer import ordinary_schedule, trainer_class
from tests import pilot_cases as cases


class PilotCase(unittest.TestCase):
    driver = driver
    rt = rt
    report = report
    bootstrap = False
    brightness = False


class ConfigurationTests(cases.ConfigurationTests, PilotCase):
    pass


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
        for key,value in (("horizontal_probability",1.),("validation_augmentation","flips")):
            profile = dict(config["profile"], **{key:value})
            with self.assertRaises(RuntimeError):
                trainer_class(profile, {"seed":17,"close_mosaic":0})
        with self.assertRaises(ValueError):
            trainer_class(config["profile"], {"seed":17,"close_mosaic":10})


if __name__ == "__main__":
    unittest.main()
