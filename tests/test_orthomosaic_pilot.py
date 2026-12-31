"""Regression checks shared by the two seed-17 pilots, without archived runs."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from uavdamage.experiments.yolo.orthomosaic import orthomosaic_pilot as pilot
from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_flips_runtime as flips
from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_shadow_runtime as shadow
from uavdamage.experiments.yolo.orthomosaic.orthomosaic_runtime import validate_records, verify_registered_sources
from uavdamage.experiments.yolo.orthomosaic.orthomosaic_trainer import ValiditySegmentationTrainer


class PilotIsolationTests(unittest.TestCase):
    def test_console_labels_preserve_registered_identifiers_and_spanish_progress(self):
        self.assertEqual(pilot.BRIGHTNESS.scope, "for R160 + flips + brightness")
        self.assertEqual(pilot.SHADOW.scope, "for R160 + shadows")
        self.assertEqual(pilot.SHADOW.condition, "shadow10_25")
        self.assertEqual(pilot.BOOTSTRAP.next_runs, "the other twenty runs")
        state = {"status": "PAUSED_BUDGET", "runs": {"fold_01": "COMPLETE"}}
        with tempfile.TemporaryDirectory() as folder:
            pilot.write_progress(pilot.SHADOW, Path(folder), state)
            report = (Path(folder) / "estado_es.md").read_text(encoding="utf-8")
        self.assertIn("R160 + sombras", report)
        self.assertIn("| fold_01 | COMPLETE |", report)

    def test_other_pilot_cannot_overwrite_active_handoff(self):
        for active, other in ((flips, shadow), (shadow, flips)):
            with self.subTest(active=active.CONDITION), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                path = root / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
                pilot.write_json(path, {"current_review_gate": {"candidate": active.PILOT.experiment_id}})
                original = path.read_bytes()
                with self.assertRaisesRegex(ValueError, "active candidate"):
                    pilot.synchronize_local_state(other.PILOT, root, root / "state.json", {"status": "READY"})
                self.assertEqual(path.read_bytes(), original)

    def test_shared_sources_must_all_be_registered_and_unchanged(self):
        paths = [f"uavdamage/experiments/yolo/orthomosaic/orthomosaic_{name}.py"
                 for name in ("pilot", "runtime", "trainer")]
        paths.append("uavdamage/reporting/orthomosaic_report.py")
        hashes = {path: flips.sha256(pilot.ROOT / path) for path in paths}
        audit = {"source_hashes": {}}
        verify_registered_sources({"source_hashes": hashes}, audit, lambda: None)
        for path in paths:
            with self.subTest(path=path):
                missing = hashes.copy()
                del missing[path]
                with self.assertRaisesRegex(ValueError, "Unregistered"):
                    verify_registered_sources({"source_hashes": missing}, audit, lambda: None)
                with self.assertRaisesRegex(ValueError, "changed"):
                    verify_registered_sources({"source_hashes": {**hashes, path: "changed"}}, audit, lambda: None)

    def test_only_held_out_development_records_are_accepted(self):
        row = dict(sample_id="one", source_file="s", event="dev", class_id=1, future_split="VALIDATION")
        prediction = dict(sample_id="one", source_file="s", event="dev", true_class_id=1)
        validate_records([prediction], [row])
        with self.assertRaisesRegex(ValueError, "identities"):
            validate_records([prediction], [dict(row, future_split="TRAIN")])
        with self.assertRaisesRegex(ValueError, "metadata"):
            validate_records([dict(prediction, source_file="other")], [row])
        with self.assertRaisesRegex(ValueError, "Final event"):
            validate_records([dict(prediction, event="Laura")], [dict(row, event="Laura")])

    def test_trainer_preserves_legacy_trace_and_rejects_validation_transforms(self):
        for runtime, trace, other in ((flips, "flips_trace", "shadow_trace"),
                                      (shadow, "shadow_trace", "flips_trace")):
            profile = runtime.read_json(runtime.CONFIG)["profile"]
            cls = runtime.trainer_class(profile, {"seed": 17, "close_mosaic": 0})
            trainer = object.__new__(cls)
            trainer.args = SimpleNamespace(workers=0)
            dataset = SimpleNamespace(im_files=[f"{i}.png" for i in range(16)], phase11_profile=profile)
            loader = SimpleNamespace(drop_last=False, sampler=SimpleNamespace(replacement=False), dataset=dataset)
            with (
                self.subTest(trace=trace),
                patch.object(ValiditySegmentationTrainer, "get_dataloader", return_value=loader),
            ):
                trainer.get_dataloader("train")
                self.assertIs(trainer.pilot_trace, getattr(trainer, trace))
                self.assertFalse(hasattr(trainer, other))
                with self.assertRaisesRegex(ValueError, "rebuild"):
                    trainer.get_dataloader("train")
                with self.assertRaisesRegex(ValueError, "Held-out augmentation"):
                    trainer.get_dataloader("val", mode="val")
                dataset.phase11_profile = None
                self.assertIs(trainer.get_dataloader("val", mode="val"), loader)
