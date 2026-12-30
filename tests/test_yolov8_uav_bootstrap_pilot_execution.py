"""First-block boundaries, resume safety, evidence checks and report fixtures."""
import unittest

from uavdamage.experiments.yolo import run_yolov8_uav_bootstrap_pilot_seed17 as driver
from uavdamage.experiments.yolo import yolov8_uav_bootstrap_pilot_runtime as rt
from uavdamage.reporting import report_yolov8_uav_bootstrap_pilot_seed17 as report
from tests import pilot_cases as cases


class PilotCase(unittest.TestCase):
    driver = driver
    rt = rt
    report = report
    bootstrap = True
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


if __name__ == "__main__":
    unittest.main()
