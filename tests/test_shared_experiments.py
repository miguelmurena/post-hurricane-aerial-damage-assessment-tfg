"""Shared execution safeguards tested with synthetic state and no model calls."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from uavdamage.experiments.yolo.confirmation import run_yolov8_uav_advisor_flips_scientific as flips
from uavdamage.experiments.yolo.confirmation import run_yolov8_uav_advisor_rot3_scientific as rotation
from uavdamage.experiments.yolo.confirmation import run_yolov8_uav_advisor_gaussian_timing as noise
from uavdamage.experiments.yolo.confirmation import run_yolov8_uav_advisor_rot3_timing as timing
from uavdamage.experiments.yolo.confirmation import run_yolov8_uav_b00_seed59_scientific as baseline
from uavdamage.experiments.yolo.confirmation import run_yolov8_uav_b00_seed71_scientific as later
from uavdamage.experiments.yolo.orthomosaic import run_yolov8_uav_orthomosaic_flips_brightness_seed17 as brightness
from uavdamage.experiments.yolo import run_yolov8_uav_bootstrap_pilot_seed17 as bootstrap
from uavdamage.experiments.yolo.orthomosaic import audit_yolov8_uav_orthomosaic_shadow as shadow
from uavdamage.experiments.yolo.orthomosaic import audit_yolov8_uav_orthomosaic_shadow_confirmation as confirmation


class ExperimentIsolationTests(unittest.TestCase):
    def test_seed_cannot_consume_another_runs_permission(self):
        with tempfile.TemporaryDirectory() as d:
            config = {"status": baseline.AUTHORIZED}
            path = Path(d) / "config.json"
            update = Mock()
            with self.assertRaisesRegex(RuntimeError, "Authorization"):
                later.CONFIRMATION.consume_authorization(path, config, update)
            update.assert_not_called()
            self.assertFalse(path.exists())
            self.assertEqual(config, {"status": baseline.AUTHORIZED})

    def test_failure_after_consumption_does_not_authorize_a_retry(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            keys = ("output_root", "report_root", "failure_report", "handoff_report")
            config = {"status": baseline.AUTHORIZED, "artifacts": {k: str(Path(d) / k) for k in keys}}
            update = Mock()
            run = baseline.CONFIRMATION
            run.consume_authorization(path, config, update)
            run.mark_failed(path, RuntimeError("interrupted"), update)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["status"], baseline.FAILED)
            self.assertFalse(saved["scientific_failure"]["retry_authorized"])
            with self.assertRaisesRegex(RuntimeError, "Authorization"):
                run.consume_authorization(path, saved, update)
            self.assertEqual(update.call_count, 2)

    def test_timing_always_rejects_scientific_permissions(self):
        for command in (timing, noise):
            with self.subTest(candidate=command.CANDIDATE_ID):
                config = json.loads(command.DEFAULT_CONFIG.read_text())
                config["scientific_training_authorized"] = True
                with self.assertRaisesRegex(RuntimeError, "Science entered timing"):
                    command.EXPERIMENT.validate_scope(config)

    def test_scientific_authorizations_cannot_be_exchanged(self):
        for command, other in ((flips, rotation), (rotation, flips)):
            with self.subTest(candidate=command.CANDIDATE_ID):
                config = json.loads(other.DEFAULT_CONFIG.read_text())
                with self.assertRaisesRegex(RuntimeError, "candidate changed"):
                    command.EXPERIMENT.validate_authorization(config, 17)

    def test_brightness_requires_its_own_active_gate(self):
        runtime = Mock()
        runtime.read_json.return_value = {"current_review_gate": {"candidate": bootstrap.PILOT.experiment_id}}

        def require(condition, message):
            if not condition:
                raise ValueError(message)

        runtime.require.side_effect = require
        with self.assertRaisesRegex(ValueError, "Active authorization"):
            brightness.check_authorization(runtime, {"experiment_id": brightness.PILOT.experiment_id}, {"runs": {}})

    def test_shadow_audits_refuse_to_overwrite_an_experiment_in_progress(self):
        for module, args in ((shadow, ()), (confirmation, (29,))):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as d:
                (Path(d) / "execution_state.json").write_text("{}")
                with patch.object(module.rt, "OUTPUT", Path(d)), patch.object(module.rt, "read_json") as read:
                    with self.assertRaisesRegex(ValueError, "Do not regenerate"):
                        (module.audit_seed if args else module.main)(*args)
                    read.assert_not_called()
