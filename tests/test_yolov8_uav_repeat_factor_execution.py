"""Scientific budget, trainer dispatch, and five-run orchestration regressions."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from uavdamage.experiments.yolo import run_yolov8_uav_repeat_factor_seed17 as runner
from uavdamage.reporting import report_yolov8_uav_repeat_factor_seed17 as report
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import CLASSES, build_schedule
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import (
    RuntimeTrace,
    trainer_class,
    assert_control_arguments,
)
from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer


def schedule_fixture():
    rows = [{"sample_id": f"sample_{i:03d}", "label": CLASSES[i % 4], "future_split": "TRAIN",
             "source_file": "train-source", "event": "development"} for i in range(21)]
    return build_schedule(rows, "held-out")


class TraceTests(unittest.TestCase):
    def test_real_stream_partial_batches_and_optimizer_positions(self):
        schedule = schedule_fixture()
        trace = RuntimeTrace(schedule)
        last_step = -1
        for epoch, ids in enumerate(schedule.epochs):
            for start in range(0, len(ids), 16):
                trace.observe_batch(epoch, [f"/dataset/{sid}.png" for sid in ids[start:start + 16]])
                ni = trace.batch_count - 1
                nw = trace.budget["warmup_batches"]
                accumulation = max(1, round(1 + 3 * ni / nw)) if ni < nw else 4
                if ni - last_step >= accumulation:
                    trace.observe_optimizer_step()
                    last_step = ni
        result = trace.finish()
        self.assertEqual(result["presentations"], 630)
        self.assertEqual(result["batches"], 60)
        self.assertTrue(result["budget"]["actual_optimizer_steps_observed"])

    def test_missing_wrong_or_replayed_batches_fail(self):
        schedule = schedule_fixture()
        trace = RuntimeTrace(schedule)
        with self.assertRaisesRegex(ValueError, "Actual training batch"):
            trace.observe_batch(0, [f"{sid}.png" for sid in schedule.epochs[0][1:17]])
        with self.assertRaisesRegex(ValueError, "Epoch replay"):
            trace.observe_batch(1, [f"{sid}.png" for sid in schedule.epochs[0][:16]])
        with self.assertRaisesRegex(ValueError, "batch budget"):
            trace.finish()

    def test_optimizer_duplicates_and_missing_updates_fail(self):
        trace = RuntimeTrace(schedule_fixture())
        with self.assertRaisesRegex(ValueError, "optimizer step"):
            trace.observe_optimizer_step()
        for epoch, ids in enumerate(trace.schedule.epochs):
            for start in range(0, len(ids), 16):
                trace.observe_batch(epoch, [f"{s}.png" for s in ids[start:start + 16]])
        trace.observe_optimizer_step()
        with self.assertRaisesRegex(ValueError, "optimizer step"):
            trace.observe_optimizer_step()
        with self.assertRaisesRegex(ValueError, "Optimizer update"):
            trace.finish()

    def test_validation_delegates_and_training_dispatches_registered_loader(self):
        schedule = schedule_fixture()
        cls = trainer_class(schedule, {})
        trainer = object.__new__(cls)
        trainer.args = type("Args", (), {"workers": 0})()
        with patch.object(ValiditySegmentationTrainer, "get_dataloader", return_value="VAL") as val:
            self.assertEqual(trainer.get_dataloader("heldout", 32, -1, "val"), "VAL")
            val.assert_called_once_with("heldout", 32, -1, "val")
        with (
            patch.object(cls, "build_dataset", return_value="DATA") as dataset,
            patch(
                "uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer.build_index_loader", return_value="RFS"
            ) as loader,
        ):
            self.assertEqual(trainer.get_dataloader("training", 16, -1, "train"), "RFS")
            dataset.assert_called_once_with("training", mode="train", batch=16)
            loader.assert_called_once_with(schedule, "DATA")
            with self.assertRaisesRegex(ValueError, "Rebuilding TRAIN"):
                trainer.get_dataloader("training", 16, -1, "train")

    def test_optimizer_hook_records_actual_parent_calls(self):
        cls = trainer_class(schedule_fixture(), {})
        trainer = object.__new__(cls)
        trainer.rfs_trace = RuntimeTrace(schedule_fixture())
        trainer.rfs_trace.batch_count = 1
        with patch.object(ValiditySegmentationTrainer, "optimizer_step") as parent:
            trainer.optimizer_step()
            parent.assert_called_once()
        self.assertEqual(trainer.rfs_trace.optimizer_indices, [0])

    def test_different_optimization_arguments_rejected(self):
        assert_control_arguments({"lr0": .01, "name": "RFS"}, {"lr0": .01, "name": "control"})
        with self.assertRaisesRegex(ValueError, "arguments differ"):
            assert_control_arguments({"lr0": .02}, {"lr0": .01})

    def test_nonfinite_loss_cannot_trigger_an_unregistered_retry(self):
        import torch
        cls = trainer_class(schedule_fixture(), {})
        trainer = object.__new__(cls)
        trainer.loss, trainer.fitness, trainer.best_fitness = torch.tensor(float("nan")), .2, .2
        with self.assertRaisesRegex(ValueError, "automatic retry"):
            trainer._handle_nan_recovery(0)
        trainer.loss = torch.tensor(1.0)
        self.assertFalse(trainer._handle_nan_recovery(1))


class ExecutionTests(unittest.TestCase):
    def test_exact_authorization_and_frozen_methodology(self):
        config = runner.read_json(runner.CONFIG)
        runner.validate_config(config)
        for key, value in (("authorized_candidate_runs", 6), ("retry_training_authorized", True),
                           ("final_event_access_authorized", True)):
            changed = copy.deepcopy(config)
            changed["authorization"][key] = value
            with self.assertRaises(ValueError):
                runner.validate_config(changed)
        changed = copy.deepcopy(config)
        changed["training"]["epochs"] = 31
        with self.assertRaisesRegex(ValueError, "Frozen training"):
            runner.validate_config(changed)

    def test_partial_training_never_retried_and_completed_training_reused(self):
        self.assertEqual(runner.next_run_action("NOT_STARTED", False), "TRAIN")
        for status in ("TRAINING", "TRAINED", "EVALUATING", "COMPLETE"):
            self.assertEqual(runner.next_run_action(status, True), "REUSE_TRAINING")
            with self.assertRaises(ValueError):
                runner.next_run_action(status, False)
        with self.assertRaises(ValueError):
            runner.next_run_action("NOT_STARTED", True)

    def test_sequential_five_run_orchestration_and_rerun_without_new_training(self):
        self.exercise_orchestrator()

    def test_failure_stops_before_starting_the_next_fold(self):
        self.exercise_orchestrator(fail_at=2)

    def exercise_orchestrator(self, fail_at=None):
        config = runner.read_json(runner.CONFIG)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "output"
            output.mkdir()
            folds = [{"fold_id": f"fold{i}", "held_out_source": f"source{i}", "materialized_manifest": "unused"}
                     for i in range(5)]
            events = []
            def resolved(c, f):
                return {"run_id": f["fold_id"], "output_root": f"output/{f['fold_id']}"}
            def train(r, *args):
                events.append(("train", r["run_id"]))
                if fail_at is not None and len([e for e in events if e[0] == "train"]) == fail_at:
                    raise RuntimeError("synthetic interruption")
                runner.write_json(root / r["output_root"] / "training_complete.json", {"status": "PASS"})
                return {
                    "status": "PASS",
                    "checkpoint_hashes": {"epoch29.pt": runner.hashlib.sha256(b"fixture").hexdigest()},
                }

            def evaluate(c, f, r, training):
                events.append(("evaluate", r["run_id"]))
                folder = root / r["output_root"]
                (folder / "weights.pt").write_text("fixture")
                (folder / "predictions.gz").write_text("fixture")
                s = {"checkpoint_path": str(folder / "weights.pt"), "prediction_record": str(folder / "predictions.gz"),
                     "run_id": r["run_id"], "condition": "repeat_factor", "training": training,
                     "checkpoint_epoch": 30, "confidence_threshold": .5, "checks": {"fixture": True},
                     "checkpoint_sha256": runner.hashlib.sha256(b"fixture").hexdigest()}
                runner.write_json(folder / "fixed_evaluation_summary.json", s)
                return s
            with (
                patch.multiple(runner, ROOT=root, OUTPUT=output, STATE=output / "state.json", REPORT=root / "report"),
                patch.object(runner, "resolved_config", side_effect=resolved),
                patch.object(runner, "synchronize_local_state"),
                patch.object(runner, "reference_summary", return_value={}),
                patch.object(runner, "run_training", side_effect=train),
                patch.object(
                    runner,
                    "verify_training",
                    return_value={
                        "status": "PASS",
                        "checkpoint_hashes": {"epoch29.pt": runner.hashlib.sha256(b"fixture").hexdigest()},
                    },
                ),
                patch.object(runner.legacy, "evaluate_fixed_run", side_effect=evaluate),
                patch.object(runner.qa, "load_prediction_records", return_value=[]),
                patch.object(runner.qa, "read_csv", return_value=[]),
                patch.object(runner, "validate_records"),
                patch.object(report, "aggregate", return_value={"actual_optimizer_updates": 6672}),
            ):
                args = (config, {"folds": folds}, {"folds": folds}, {f["fold_id"]: None for f in folds}, {})
                if fail_at:
                    with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                        runner.execute(*args)
                    self.assertEqual(events, [("train", "fold0"), ("evaluate", "fold0"), ("train", "fold1")])
                    self.assertEqual(runner.read_json(runner.STATE)["status"], "STOPPED")
                else:
                    runner.execute(*args)
                    self.assertEqual(
                        events, [(action, f"fold{i}") for i in range(5) for action in ("train", "evaluate")]
                    )
                    runner.execute(*args)
                    self.assertEqual(len([e for e in events if e[0] == "train"]), 5)
                    self.assertEqual(runner.read_json(runner.STATE)["status"], "COMPLETE")

    def test_metrics_are_not_selected_from_results(self):
        config = runner.read_json(runner.CONFIG)
        classes = {c: {"support": 100, "recall": .5} for c in CLASSES}
        d = {"macro_f1": .5, "weighted_f1": .5, "balanced_accuracy": .5,
             "combined_major_destroyed_recall": .5, "class_metrics": classes}
        control = {"pooled": {"damage_and_ignore_aware_segmentation": d},
                   "by_source": {"source": {"damage_and_ignore_aware_segmentation": d}},
                   "equal_orthomosaic_mean_macro_f1": .5, "dangerous_false_negative_count": 100}
        candidate = copy.deepcopy(control)
        candidate["pooled"]["damage_and_ignore_aware_segmentation"]["combined_major_destroyed_recall"] = .6
        candidate["dangerous_false_negative_count"] = 80
        result = report.compare_conditions(control, candidate, config["decision_rule"])
        self.assertEqual(result["scientific_decision"], "PENDING")
        self.assertFalse(result["keep_allowed"])
        self.assertEqual(len(result["conditional_rule_scenarios"]), 4)
        self.assertEqual(
            {s["conditional_screen"] for s in result["conditional_rule_scenarios"]}, {"NEEDS FULL DATA", "REJECT"}
        )

    @unittest.skipUnless((runner.OUTPUT / "proposal_audit.json").is_file(), "Local frozen evidence is required")
    def test_full_report_with_saved_controls_as_both_fixture_conditions(self):
        """Exercise report schemas using saved predictions, never train or infer.

        The synthetic candidate deliberately equals the controls. All outputs
        and fabricated runtime traces live only in a temporary test directory.
        """
        config = runner.read_json(runner.CONFIG)
        preparation = runner.read_json(runner.ROOT / config["reference_preparation"])
        audit = runner.read_json(runner.OUTPUT / "proposal_audit.json")
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "local_fixture"
            output.mkdir()
            for previous in audit["folds"]:
                fid = previous["fold_id"]
                run = output / "runs" / f"{fid}__repeat_factor__seed17"
                run.mkdir(parents=True)
                summary = runner.read_json(runner.ROOT / previous["references"]["control"]["summary"])
                summary.update(condition="repeat_factor", run_id=f"{fid}__repeat_factor__seed17")
                runner.write_json(run / "fixed_evaluation_summary.json", summary)
                budget = previous["budget"]
                trace = {"status": "PASS", "optimizer_updates": budget["planned_optimizer_updates"],
                         "batches": budget["total_batches"], "presentations": budget["total_presentations"],
                         "optimizer_step_indices_sha256": budget["optimizer_step_indices_sha256"]}
                runner.write_json(run / "runtime_trace.json", trace)
                runner.write_json(run / "training_complete.json", {
                    "runtime_trace_sha256": runner.sha256(run / "runtime_trace.json"),
                    "timing": {"total_wall_minutes": 0}})
                runner.write_json(run / "evaluation_integrity.json", {
                    "prediction_sha256": runner.sha256(Path(summary["prediction_record"])),
                    "summary_sha256": runner.sha256(run / "fixed_evaluation_summary.json")})
            with (
                patch.multiple(report, OUTPUT=output, REPORT=Path(temp) / "report"),
                patch.object(report, "record_completion"),
            ):
                summary = report.aggregate(config, preparation, audit)
            self.assertEqual(summary["scientific_decision"], "PENDING")
            self.assertTrue(all(v == 0 for v in summary["comparison"]["deltas"].values()))
            self.assertEqual(summary["paired_OOF_buildings"], 3242)
            self.assertEqual(summary["metrics"]["control"]["independent_classification_verification"], "PASS")
            self.assertEqual((output / "comparacion_visual.html").read_text().count("<article>"), 45)
            self.assertTrue((output / "resultado_es.md").is_file())


if __name__ == "__main__":
    unittest.main()
