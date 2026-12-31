"""First-block boundaries, resume safety, evidence checks and report fixtures."""
import copy
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import CLASSES, planned_budget, sequence_hash
from uavdamage.experiments.yolo.yolov8_uav_stratified_bootstrap import build_schedule
from uavdamage.experiments.yolo.orthomosaic.orthomosaic_trainer import ordinary_schedule


class ConfigurationTests:
    def test_only_five_first_block_runs_and_frozen_inputs(self):
        rt = self.rt
        config = rt.read_json(rt.CONFIG)
        rt.validate_config(config)
        for key, value in (("authorized_candidate_runs_this_command", 25),
                           ("authorized_control_runs_this_command", 10),
                           ("member_seed_this_command" if self.bootstrap else "seed_this_command", 29),
                           ("advance_to_next_block_automatically", True),
                           ("resume_partial_training_authorized", True),
                           ("retry_partial_training_authorized", True),
                           ("external_access_authorized", True),
                           ("final_event_access_authorized", True)):
            changed = copy.deepcopy(config)
            changed["authorization"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                rt.validate_config(changed)
        for key, value in (("epochs", 29), ("imgsz", 256), ("seed", 29)):
            changed = copy.deepcopy(config)
            changed["training"][key] = value
            with self.assertRaisesRegex(ValueError, "Frozen training"):
                rt.validate_config(changed)

    def test_deadline_and_metric_definition_cannot_expand(self):
        rt = self.rt
        config = rt.read_json(rt.CONFIG)
        for key, value in (("maximum_wall_seconds", 18001), ("stop_work_reserve_seconds", 0)):
            changed = copy.deepcopy(config)
            changed["block_budget"][key] = value
            with self.assertRaisesRegex(ValueError, "Five-hour"):
                rt.validate_config(changed)
        changed = copy.deepcopy(config)
        changed["decision_rule"]["macro_f1_aggregation"] = "pooled"
        with self.assertRaisesRegex(ValueError, "metric definition"):
            rt.validate_config(changed)


class DeadlineTests:
    def test_boundary_admission_and_expiration(self):
        driver = self.driver
        clock = [100.]
        deadline = driver.Deadline(110., lambda: clock[0])
        self.assertTrue(deadline.can_start(10.))
        self.assertFalse(deadline.can_start(10.01))
        deadline.check()
        clock[0] = 110.
        with self.assertRaises(driver.BlockWindowEnd):
            deadline.check()

    def test_supervisor_finishes_short_process_and_kills_unresponsive_process(self):
        driver = self.driver
        code = driver.supervise([sys.executable, "-c", "pass"], dict(os.environ), seconds=32., grace_seconds=.1)
        self.assertEqual(code, 0)
        start = time.monotonic()
        code = driver.supervise(
            [
                sys.executable,
                "-c",
                "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
            ],
            dict(os.environ),
            seconds=30.3,
            grace_seconds=0.1,
        )
        self.assertEqual(code, 75)
        self.assertLess(time.monotonic()-start, 3.)


class OrchestrationTests:
    def test_no_partial_resume_and_completed_training_reused(self):
        driver = self.driver
        self.assertEqual(driver.next_run_action("NOT_STARTED", False), "TRAIN")
        for status in ("TRAINING", "TRAINED", "EVALUATING", "COMPLETE"):
            self.assertEqual(driver.next_run_action(status, True), "REUSE_TRAINING")
            with self.assertRaisesRegex(ValueError, "No automatic resume"):
                driver.next_run_action(status, False)
        with self.assertRaisesRegex(ValueError, "without a state record"):
            driver.next_run_action("NOT_STARTED", True)

    def exercise(self, scenario):
        driver, rt, report = self.driver, self.rt, self.report
        config = rt.read_json(rt.CONFIG)
        config["block_budget"].update(training_admission_multiplier=1., training_admission_extra_seconds=0,
                                      minimum_seconds_before_evaluation=2., minimum_seconds_before_report=1.)
        folds = [{"fold_id": f"fold{i}", "held_out_source": f"source{i}"} for i in range(5)]
        schedules = {f["fold_id"]: None for f in folds}
        refs = {f["fold_id"]: {"training": {"timing": {"total_wall_minutes": 10/60}}} for f in folds}
        with tempfile.TemporaryDirectory() as temp:
            root, clock, events = Path(temp), [0.], []
            output = root / "pilot"
            output.mkdir()
            config_path = root / "execution.json"
            rt.write_json(config_path, config)
            if self.brightness:
                rt.write_json(root / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json",
                              {"current_review_gate": {"candidate": config["experiment_id"],
                                                       "training_authorized": True, "new_inference_authorized": True}})
            deadline = driver.Deadline(1000. if scenario != "admission" else 33., lambda: clock[0])
            def resolved(c, f):
                return {"run_id": f["fold_id"], "output_root": f"pilot/{f['fold_id']}"}
            def train(r, *args):
                events.append(("train", r["run_id"]))
                clock[0] += 10.
                if scenario in {"failure", "during_training"} and r["run_id"] == "fold1":
                    if scenario == "during_training":
                        raise driver.BlockWindowEnd("synthetic deadline")
                    raise RuntimeError("synthetic failure")
                rt.write_json(root / r["output_root"] / "training_complete.json", {"status": "PASS"})
                return {"status": "PASS"}
            def evaluate(c, f, r, training, **kwargs):
                events.append(("evaluate", r["run_id"]))
                clock[0] += 2.
                return {"status": "PASS"}
            def aggregate(*args):
                events.append(("report", None))
                return {"actual_optimizer_updates": 6672, "pilot_screen": "FAIL_REGISTERED_CRITERIA"}
            with patch.multiple(driver, ROOT=root, OUTPUT=output, STATE=output/"state.json", CONFIG=config_path), \
                 patch.multiple(rt, ROOT=root, OUTPUT=output), \
                 patch.object(driver, "synchronize_local_state"), \
                 patch.object(rt, "resolved_config", side_effect=resolved), \
                 patch.object(rt, "run_training", side_effect=train), \
                 patch.object(rt, "verify_training", return_value={"status": "PASS"}), \
                 patch.object(rt, "evaluate_run", side_effect=evaluate), \
                 patch.object(report, "aggregate", side_effect=aggregate):
                args = (config, {"folds": folds}, {"folds": folds}, schedules, refs, {})
                if scenario == "failure":
                    with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                        driver.execute(*args, deadline)
                else:
                    code = driver.execute(*args, deadline)
                    self.assertEqual(code, 0 if scenario == "complete" else 75)
                state = rt.read_json(output/"state.json")
                if scenario == "complete":
                    self.assertEqual(events[:5], [("train", f"fold{i}") for i in range(5)])
                    self.assertEqual(state["status"], "COMPLETE")
                    driver.execute(*args, driver.Deadline(1000., lambda: 0.))
                    self.assertEqual(len([e for e in events if e[0] == "train"]), 5)
                    self.assertEqual(set(state["runs"]), set(schedules))
                elif scenario in {"failure", "during_training"}:
                    self.assertEqual(events, [("train", "fold0"), ("train", "fold1")])
                    self.assertEqual(state["runs"]["fold1"], "TRAINING")
                    with self.assertRaisesRegex(ValueError, "No automatic resume"):
                        driver.execute(*args, driver.Deadline(1000., lambda: 0.))
                    self.assertEqual(len(events), 2)
                elif scenario == "admission":
                    self.assertEqual([e for e in events if e[0] == "train"], [("train", f"fold{i}") for i in range(3)])
                    self.assertEqual(state["runs"]["fold3"], "NOT_STARTED")
                    self.assertEqual(state["status"], "PAUSED_BUDGET")
                    driver.execute(*args, driver.Deadline(1000., lambda: 0.))
                    self.assertEqual(len([e for e in events if e[0] == "train"]), 5)

    def test_complete_pilot_and_second_invocation_never_add_training(self):
        self.exercise("complete")

    def test_failure_stops_before_next_fold_and_cannot_retry(self):
        self.exercise("failure")

    def test_deadline_during_training_does_not_claim_completion(self):
        self.exercise("during_training")

    def test_admission_defers_training_and_later_invocation_only_finishes_pending(self):
        self.exercise("admission")


class IntegrityTests:
    def test_training_checkpoint_and_trace_tampering_is_rejected(self):
        rt = self.rt
        rows = [
            {
                "sample_id": f"s{i}",
                "class_id": str(i % 4),
                "label": CLASSES[i % 4],
                "source_file": "train",
                "event": "dev",
                "future_split": "TRAIN",
                "building_group_id": str(i),
                "split_group_id": str(i),
            }
            for i in range(21)
        ]
        schedule = (build_schedule(rows, "heldout") if self.bootstrap else
                    ordinary_schedule(r["sample_id"] for r in rows))
        budget = planned_budget(21)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "run"
            train_dir = output / "training" / "fixture"
            (train_dir / "weights").mkdir(parents=True)
            fields = ["epoch"] + sorted(rt.shared.REQUIRED_LOSS_COLUMNS)
            csv = train_dir / "results.csv"
            csv.write_text(
                ','.join(fields)
                + '\n'
                + ''.join(','.join([str(i)] + ['1'] * (len(fields) - 1)) + '\n' for i in range(30))
            )
            names = [f"epoch{i}.pt" for i in range(30)] + ["best.pt", "last.pt"]
            for name in names:
                (train_dir / "weights" / name).write_bytes(b"synthetic checkpoint, never loaded")
            trace = {"status": "PASS", "sample_stream_sha256": sequence_hash(s for e in schedule.epochs for s in e),
                     "batches": budget["total_batches"], "presentations": budget["total_presentations"],
                     "optimizer_updates": budget["planned_optimizer_updates"],
                     "optimizer_step_indices_sha256": budget["optimizer_step_indices_sha256"]}
            rt.write_json(output / "runtime_trace.json", trace)
            complete = {"status": "PASS", "run_id": "fixture", "execution_config_sha256": rt.sha256(rt.CONFIG),
                        "run_directory": str(train_dir), "results_csv": str(csv), "results_csv_sha256": rt.sha256(csv),
                        "runtime_trace_sha256": rt.sha256(output/"runtime_trace.json"),
                        "checkpoint_hashes": {n:rt.sha256(train_dir/"weights"/n) for n in names},
                        "timing": {"train_epoch_seconds": [1]*30}}
            if not self.bootstrap:
                complete.update(
                    registered_augmentation_profile={"fixture": True}, zero_augmentation=False, sampler=rt.VERSION
                )
            rt.write_json(output/"training_complete.json", complete)
            with patch.object(rt, "ROOT", root):
                resolved = {"output_root": "run", "run_id": "fixture"}
                if not self.bootstrap:
                    resolved["phase11_augmentation"] = {"fixture": True}
                rt.verify_training(resolved, schedule)
                (train_dir/"weights"/"epoch29.pt").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
                    rt.verify_training(resolved, schedule)
                (train_dir/"weights"/"epoch29.pt").write_bytes(b"synthetic checkpoint, never loaded")
                trace["optimizer_updates"] += 1
                rt.write_json(output/"runtime_trace.json", trace)
                with self.assertRaisesRegex(ValueError, "Runtime trace changed"):
                    rt.verify_training(resolved, schedule)

    def test_completed_evaluation_is_never_regenerated_if_artifacts_are_missing(self):
        rt = self.rt
        with tempfile.TemporaryDirectory() as temp, patch.object(rt, "ROOT", Path(temp)), \
             patch.object(rt.legacy, "evaluate_fixed_run") as inference:
            with self.assertRaisesRegex(ValueError, "do not silently regenerate"):
                rt.evaluate_run({}, {}, {"output_root": "missing"}, {}, cached_only=True)
            inference.assert_not_called()


class RuleTests:
    def fixture(self):
        classes = {c:{"support":100, "recall":.65} for c in CLASSES}
        d = {
            "macro_f1": 0.5,
            "weighted_f1": 0.5,
            "balanced_accuracy": 0.5,
            "combined_major_destroyed_recall": 0.5,
            "class_metrics": classes,
        }
        return {"pooled":{"damage_and_ignore_aware_segmentation":d},
                "by_source":{"zone":{"damage_and_ignore_aware_segmentation":d}},
                "equal_orthomosaic_mean_macro_f1":.5,"dangerous_false_negative_count":100}

    def test_selected_rule_never_switches_to_a_more_favorable_metric(self):
        rt, report = self.rt, self.report
        control = self.fixture()
        candidate = copy.deepcopy(control)
        candidate["pooled"]["damage_and_ignore_aware_segmentation"]["macro_f1"] = .8
        candidate["pooled"]["damage_and_ignore_aware_segmentation"]["combined_major_destroyed_recall"] = .49
        result = report.selected_comparison(control, candidate, rt.read_json(rt.CONFIG)["decision_rule"])
        self.assertEqual(result["pilot_screen"], "FAIL_REGISTERED_CRITERIA")
        self.assertEqual(result["scientific_decision"], "PENDING")
        self.assertFalse(result["keep_allowed"])

    def test_equal_zone_floor_and_supported_exact_class_safeguard(self):
        rt, report = self.rt, self.report
        control, rule = self.fixture(), rt.read_json(rt.CONFIG)["decision_rule"]
        candidate = copy.deepcopy(control)
        candidate["pooled"]["damage_and_ignore_aware_segmentation"]["combined_major_destroyed_recall"] = .6
        candidate["dangerous_false_negative_count"] = 80
        candidate["equal_orthomosaic_mean_macro_f1"] = .49
        candidate["by_source"]["zone"]["damage_and_ignore_aware_segmentation"]["class_metrics"]["destroyed"][
            "recall"
        ] = 0.60
        result = report.selected_comparison(control, candidate, rule)
        self.assertEqual(result["pilot_screen"], "PASS_REGISTERED_CRITERIA")
        candidate["by_source"]["zone"]["damage_and_ignore_aware_segmentation"]["class_metrics"]["destroyed"][
            "recall"
        ] = 0.59
        result = report.selected_comparison(control, candidate, rule)
        self.assertFalse(result["checks"]["supported_severe_cells"])
        candidate["equal_orthomosaic_mean_macro_f1"] = .489
        self.assertFalse(report.selected_comparison(control, candidate, rule)["checks"]["macro_f1_floor"])


class FullReportTests:
    def test_full_saved_control_fixture_has_zero_deltas_without_model_or_inference(self):
        rt, report = self.rt, self.report
        config = rt.read_json(rt.CONFIG)
        prep = rt.read_json(rt.ROOT/config["reference_preparation"])
        audit = rt.read_json(rt.ROOT/config["preparation_audit" if self.bootstrap else "reference_control_audit"])
        refs = {f["fold_id"]:rt.reference_summary(config,f,a) for f,a in zip(prep["folds"],audit["folds"],strict=True)}
        schedules = {f["fold_id"]:None for f in prep["folds"]}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            def resolved(c, f):
                return {"output_root":str(output/f["fold_id"]),"run_id":f["fold_id"]}
            for fold in prep["folds"]:
                budget = planned_budget(fold["train_rows"])
                rt.write_json(
                    output / fold["fold_id"] / "runtime_trace.json",
                    {"status": "PASS", "optimizer_updates": budget["planned_optimizer_updates"]},
                )

            def evaluate(c, f, r, t, **kwargs):
                self.assertTrue(kwargs["cached_only"])
                return refs[f["fold_id"]]
            # Use the real metric/visual/report code with historical controls on
            # both sides; all synthetic outputs live in a temporary directory.
            real_resolved = rt.resolved_config(config,prep["folds"][0])
            def resolve_for_report(c, f):
                r = copy.deepcopy(real_resolved)
                r.update(resolved(c,f))
                return r
            with patch.object(report,"OUTPUT",output), patch.object(report,"record_completion"), \
                 patch.object(rt,"resolved_config",side_effect=resolve_for_report), \
                 patch.object(rt,"verify_training",return_value={"timing":{"total_wall_minutes":0}}), \
                 patch.object(rt,"evaluate_run",side_effect=evaluate):
                result = report.aggregate(config,prep,audit,schedules,refs)
            self.assertEqual(result["paired_OOF_buildings"],3242)
            self.assertEqual(result["actual_optimizer_updates"],6672)
            comparison = result["comparison"]
            if self.brightness:
                self.assertEqual(set(result["metrics"]), {"control", "flips", "flips_brightness"})
                comparison = comparison["total_vs_control"]
            self.assertTrue(all(v == 0 for v in comparison["deltas"].values()))
            self.assertEqual(result["pilot_screen"],"FAIL_REGISTERED_CRITERIA")
            self.assertFalse(result["ensemble_evaluated"])
            self.assertEqual((output/"comparacion_visual.html").read_text().count('<article>'),50)
            self.assertTrue((output/"resultado_es.md").is_file())
