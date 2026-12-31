"""Scientific scope and consumed/partial-launch guards for the 4+1 overlay."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from uavdamage.experiments.hybrid import uav_hybrid_fixed_kennedy as experiment
from uavdamage.experiments.hybrid import run_uav_hybrid_fixed_kennedy as runner


class FixedHoldoutTests(unittest.TestCase):
    def test_overlay_preserves_entire_historical_training_and_model_recipe(self):
        historical = experiment.ft.load_config()
        c = experiment.load_config()
        for key in ("training", "models", "input", "evaluation", "environment"):
            self.assertEqual(c[key], historical[key])
        self.assertEqual(c["folds"], historical["folds"][:1])
        self.assertEqual(c["planned_budget"]["total_classifier_epochs"], 60)
        self.assertEqual(c["segmenter"]["planned_shared_inference_cases"], 0)

    def test_inner_selection_or_early_stopping_change_is_rejected(self):
        spec = experiment.read_json(experiment.CONFIG)
        for key, value in (
            ("inner_selection_sources", 1),
            ("early_stopping", True),
            ("checkpoint_epoch", 24),
            ("device", "mps"),
        ):
            changed = deepcopy(spec); changed["protocol"][key] = value
            with tempfile.TemporaryDirectory() as td:
                config = Path(td) / "config.json"; experiment.write_json(config, changed)
                with patch.object(experiment, "CONFIG", config), self.assertRaisesRegex(RuntimeError, "fixed30"):
                    experiment.load_config()

    def test_fifth_source_or_training_population_cannot_silently_change(self):
        spec = experiment.read_json(experiment.CONFIG)
        spec["holdout"]["source"] = "1001-San-Carlos-Island.geo.tif"
        with tempfile.TemporaryDirectory() as td:
            config = Path(td) / "config.json"; experiment.write_json(config, spec)
            with patch.object(experiment, "CONFIG", config), self.assertRaisesRegex(RuntimeError, "Kennedy population"):
                experiment.load_config()

    def test_redirected_output_and_provenance_restore_after_error(self):
        previous = experiment.ft.CONFIG, experiment.ft.OUT
        with self.assertRaises(ValueError):
            with experiment.historical_runtime():
                self.assertEqual(experiment.ft.CONFIG, experiment.CONFIG)
                self.assertEqual(experiment.ft.OUT, experiment.OUT)
                raise ValueError("test cleanup")
        self.assertEqual((experiment.ft.CONFIG, experiment.ft.OUT), previous)

    def test_preparation_review_blocks_model_construction_and_forward(self):
        with experiment.no_model_execution():
            for build in (experiment.ft.build_model, experiment.ft.hybrid.load_segmenter):
                with self.assertRaisesRegex(RuntimeError, "No"):
                    build(None)
            with self.assertRaisesRegex(RuntimeError, "No forward"):
                experiment.ft.torch.nn.Identity()(experiment.ft.torch.ones(1))

    def test_source_overlap_rejected_even_with_different_building_ids(self):
        c = experiment.load_config()
        names = c["fixed_holdout"]["train_sources"]
        train = [{"source_file": names[i % 4], "sample_id": f"train_{i}"} for i in range(2254)]
        val = [{"source_file": c["fixed_holdout"]["source"], "sample_id": f"val_{i}"} for i in range(988)]
        fold = {"train": train, "val": val}
        self.assertEqual(experiment.audit_split(c, [fold])["source_and_building_overlap"], 0)
        fold["val"][0]["source_file"] = names[0]
        with self.assertRaisesRegex(RuntimeError, "Orthomosaic leakage"):
            experiment.audit_split(c, [fold])

    def test_building_overlap_rejected_with_disjoint_sources(self):
        c = experiment.load_config()
        names = c["fixed_holdout"]["train_sources"]
        train = [{"source_file": names[i % 4], "sample_id": str(i)} for i in range(2254)]
        val = [{"source_file": c["fixed_holdout"]["source"], "sample_id": str(i)} for i in range(988)]
        with self.assertRaisesRegex(RuntimeError, "Building leakage"):
            experiment.audit_split(c, [{"train": train, "val": val}])


class ManualLaunchTests(unittest.TestCase):
    def fixture(self, folder, status="PREPARED_NOT_STARTED"):
        c = experiment.load_config()
        state = {"current_candidate": {"candidate_id": experiment.EXPERIMENT, "status": status},
                 "current_review_gate": {"status": status}, experiment.NAMESPACE: {
                     "preparation_authorized": True, "assistant_scientific_execution_authorized": False,
                     "final_event_access_authorized": False, "config_sha256": experiment.sha256(experiment.CONFIG),
                     "status": status, "manual_launch_available": True, "progress": []}}
        path = folder / "state.json"; experiment.write_json(path, state)
        return c, path

    def test_closed_nested_or_old_candidate_cannot_launch_fixed_repeat(self):
        with tempfile.TemporaryDirectory() as td:
            c, path = self.fixture(Path(td))
            state = experiment.read_json(path)
            state["current_candidate"]["candidate_id"] = "UAV-HYBRID-NESTED-ORTHO-R160-S17"
            experiment.write_json(path, state)
            with (
                patch.object(experiment, "STATE", path),
                self.assertRaisesRegex(RuntimeError, "current prepared block"),
            ):
                runner.state_gate(c)

    def test_partial_run_or_consumed_launch_cannot_restart(self):
        for status, available in (("PARTIAL_REQUIRES_REVIEW", True), ("PREPARED_NOT_STARTED", False)):
            with tempfile.TemporaryDirectory() as td:
                c, path = self.fixture(Path(td), status)
                state = experiment.read_json(path); state[experiment.NAMESPACE]["manual_launch_available"] = available
                experiment.write_json(path, state)
                with patch.object(experiment, "STATE", path), self.assertRaises(RuntimeError):
                    runner.state_gate(c)

    def test_existing_model_directory_prevents_overwrite_before_training(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td); c, path = self.fixture(folder)
            (folder / "models").mkdir()
            with patch.object(experiment, "STATE", path), patch.object(experiment, "OUT", folder), \
                 patch.object(experiment.ft, "space_check") as space, self.assertRaisesRegex(RuntimeError, "overwrite"):
                runner.preflight(c, [{}])
            space.assert_not_called()

    def test_failed_classifier_consumes_launch_and_stops_before_second_model(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td); c, path = self.fixture(folder)
            for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
                (folder / name).write_text("Historical notes.\n")
            folds = [{"info": {"fold_id": "fold_01_kennedy_green"}}]
            with patch.object(experiment, "STATE", path), patch.object(experiment, "OUT", folder), \
                 patch.object(experiment.ft, "space_check"), patch.object(experiment.ft, "segment"), \
                 patch.object(experiment, "registration_check"), \
                 patch.object(experiment.ft, "run_fold", side_effect=ValueError("artificial failure")) as train:
                with self.assertRaisesRegex(ValueError, "artificial failure"):
                    runner.run_all(c, folds, {})
                self.assertEqual(train.call_count, 1)
                self.assertEqual(train.call_args.args[1], "mobilenet")
                state = experiment.read_json(path)[experiment.NAMESPACE]
                self.assertEqual(state["status"], "PARTIAL_REQUIRES_REVIEW")
                self.assertFalse(state["manual_launch_available"])
                self.assertTrue((folder / "launch_all.json").exists())
                self.assertFalse((folder / "batch_complete.json").exists())
                with self.assertRaises(RuntimeError):
                    runner.preflight(c, folds)


if __name__ == "__main__":
    unittest.main()
