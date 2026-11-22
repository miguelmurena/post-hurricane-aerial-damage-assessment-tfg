"""First-block boundaries, resume safety, evidence checks and report fixtures."""
import copy
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_yolov8_uav_orthomosaic_flips_brightness_seed17 as driver
from scripts import yolov8_uav_orthomosaic_flips_brightness_runtime as rt
from scripts import report_yolov8_uav_orthomosaic_flips_brightness_seed17 as report
from scripts.yolov8_uav_repeat_factor_sampling import CLASSES, planned_budget, sequence_hash
from scripts.yolov8_uav_orthomosaic_flips_brightness_trainer import ordinary_schedule, trainer_class


class ConfigurationTests(unittest.TestCase):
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

    def test_only_five_first_block_runs_and_frozen_inputs(self):
        config = rt.read_json(rt.CONFIG)
        rt.validate_config(config)
        for key, value in (("authorized_candidate_runs_this_command", 25),
                           ("authorized_control_runs_this_command", 10),
                           ("seed_this_command", 29),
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


class DeadlineTests(unittest.TestCase):
    def test_boundary_admission_and_expiration(self):
        clock = [100.]
        deadline = driver.Deadline(110., lambda: clock[0])
        self.assertTrue(deadline.can_start(10.))
        self.assertFalse(deadline.can_start(10.01))
        deadline.check()
        clock[0] = 110.
        with self.assertRaises(driver.BlockWindowEnd):
            deadline.check()

    def test_supervisor_finishes_short_process_and_kills_unresponsive_process(self):
        code = driver.supervise([sys.executable, "-c", "pass"], dict(os.environ), seconds=32., grace_seconds=.1)
        self.assertEqual(code, 0)
        start = time.monotonic()
        code = driver.supervise([sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"],
                                 dict(os.environ), seconds=30.3, grace_seconds=.1)
        self.assertEqual(code, 75)
        self.assertLess(time.monotonic()-start, 3.)


class OrchestrationTests(unittest.TestCase):
    def test_no_partial_resume_and_completed_training_reused(self):
        self.assertEqual(driver.next_run_action("NOT_STARTED", False), "TRAIN")
        for status in ("TRAINING", "TRAINED", "EVALUATING", "COMPLETE"):
            self.assertEqual(driver.next_run_action(status, True), "REUSE_TRAINING")
            with self.assertRaisesRegex(ValueError, "No se reanudará"):
                driver.next_run_action(status, False)
        with self.assertRaisesRegex(ValueError, "sin estado registrado"):
            driver.next_run_action("NOT_STARTED", True)

    def exercise(self, scenario):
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
            rt.write_json(root / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json",
                          {"current_review_gate": {"candidate": config["experiment_id"],
                                                  "training_authorized": True, "new_inference_authorized": True}})
            config_path = root / "execution.json"
            rt.write_json(config_path, config)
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
                    with self.assertRaisesRegex(ValueError, "No se reanudará"):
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


class IntegrityTests(unittest.TestCase):
    def test_training_checkpoint_and_trace_tampering_is_rejected(self):
        rows = [{"sample_id": f"s{i}", "class_id": str(i%4), "label": CLASSES[i%4], "source_file": "train",
                 "event": "dev", "future_split": "TRAIN", "building_group_id": str(i), "split_group_id": str(i)} for i in range(21)]
        schedule = ordinary_schedule(r["sample_id"] for r in rows)
        budget = planned_budget(21)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "run"
            train_dir = output / "training" / "fixture"
            (train_dir / "weights").mkdir(parents=True)
            fields = ["epoch"] + sorted(rt.shared.REQUIRED_LOSS_COLUMNS)
            csv = train_dir / "results.csv"
            csv.write_text(','.join(fields)+'\n'+''.join(','.join([str(i)]+['1']*(len(fields)-1))+'\n' for i in range(30)))
            names = [f"epoch{i}.pt" for i in range(30)] + ["best.pt", "last.pt"]
            for name in names:
                (train_dir / "weights" / name).write_bytes(b"synthetic checkpoint, never loaded")
            trace = {"status": "PASS", "sample_stream_sha256": sequence_hash(s for e in schedule.epochs for s in e),
                     "batches": budget["total_batches"], "presentations": budget["total_presentations"],
                     "optimizer_updates": budget["planned_optimizer_updates"],
                     "optimizer_step_indices_sha256": budget["optimizer_step_indices_sha256"]}
            rt.write_json(output / "runtime_trace.json", trace)
            complete = {"status": "PASS", "run_id": "fixture", "execution_config_sha256": rt.sha256(rt.CONFIG),
                        "registered_augmentation_profile": {"fixture": True}, "zero_augmentation": False, "sampler": rt.VERSION,
                        "run_directory": str(train_dir), "results_csv": str(csv), "results_csv_sha256": rt.sha256(csv),
                        "runtime_trace_sha256": rt.sha256(output/"runtime_trace.json"),
                        "checkpoint_hashes": {n:rt.sha256(train_dir/"weights"/n) for n in names},
                        "timing": {"train_epoch_seconds": [1]*30}}
            rt.write_json(output/"training_complete.json", complete)
            with patch.object(rt, "ROOT", root):
                resolved = {"output_root": "run", "run_id": "fixture", "phase11_augmentation": {"fixture": True}}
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
        with tempfile.TemporaryDirectory() as temp, patch.object(rt, "ROOT", Path(temp)), \
             patch.object(rt.legacy, "evaluate_fixed_run") as inference:
            with self.assertRaisesRegex(ValueError, "do not silently regenerate"):
                rt.evaluate_run({}, {}, {"output_root": "missing"}, {}, cached_only=True)
            inference.assert_not_called()


class RuleTests(unittest.TestCase):
    def fixture(self):
        classes = {c:{"support":100, "recall":.65} for c in CLASSES}
        d = {"macro_f1":.5,"weighted_f1":.5,"balanced_accuracy":.5,"combined_major_destroyed_recall":.5,"class_metrics":classes}
        return {"pooled":{"damage_and_ignore_aware_segmentation":d},
                "by_source":{"zone":{"damage_and_ignore_aware_segmentation":d}},
                "equal_orthomosaic_mean_macro_f1":.5,"dangerous_false_negative_count":100}

    def test_selected_rule_never_switches_to_a_more_favorable_metric(self):
        control = self.fixture()
        candidate = copy.deepcopy(control)
        candidate["pooled"]["damage_and_ignore_aware_segmentation"]["macro_f1"] = .8
        candidate["pooled"]["damage_and_ignore_aware_segmentation"]["combined_major_destroyed_recall"] = .49
        result = report.selected_comparison(control, candidate, rt.read_json(rt.CONFIG)["decision_rule"])
        self.assertEqual(result["pilot_screen"], "FAIL_REGISTERED_CRITERIA")
        self.assertEqual(result["scientific_decision"], "PENDING")
        self.assertFalse(result["keep_allowed"])

    def test_equal_zone_floor_and_supported_exact_class_safeguard(self):
        control, rule = self.fixture(), rt.read_json(rt.CONFIG)["decision_rule"]
        candidate = copy.deepcopy(control)
        candidate["pooled"]["damage_and_ignore_aware_segmentation"]["combined_major_destroyed_recall"] = .6
        candidate["dangerous_false_negative_count"] = 80
        candidate["equal_orthomosaic_mean_macro_f1"] = .49
        candidate["by_source"]["zone"]["damage_and_ignore_aware_segmentation"]["class_metrics"]["destroyed"]["recall"] = .60
        result = report.selected_comparison(control, candidate, rule)
        self.assertEqual(result["pilot_screen"], "PASS_REGISTERED_CRITERIA")
        candidate["by_source"]["zone"]["damage_and_ignore_aware_segmentation"]["class_metrics"]["destroyed"]["recall"] = .59
        result = report.selected_comparison(control, candidate, rule)
        self.assertFalse(result["checks"]["supported_severe_cells"])
        candidate["equal_orthomosaic_mean_macro_f1"] = .489
        self.assertFalse(report.selected_comparison(control, candidate, rule)["checks"]["macro_f1_floor"])


class FullReportTests(unittest.TestCase):
    def test_full_saved_control_fixture_has_zero_deltas_without_model_or_inference(self):
        config = rt.read_json(rt.CONFIG)
        prep = rt.read_json(rt.ROOT/config["reference_preparation"])
        audit = rt.read_json(rt.ROOT/config["reference_control_audit"])
        refs = {f["fold_id"]:rt.reference_summary(config,f,a) for f,a in zip(prep["folds"],audit["folds"],strict=True)}
        schedules = {f["fold_id"]:None for f in prep["folds"]}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            def resolved(c, f):
                return {"output_root":str(output/f["fold_id"]),"run_id":f["fold_id"]}
            for fold in prep["folds"]:
                budget = planned_budget(fold["train_rows"])
                rt.write_json(output/fold["fold_id"]/"runtime_trace.json", {"status":"PASS","optimizer_updates":budget["planned_optimizer_updates"]})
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
            self.assertTrue(all(v==0 for v in result["comparison"]["total_vs_control"]["deltas"].values()))
            self.assertEqual(set(result["metrics"]), {"control", "flips", "flips_brightness"})
            self.assertEqual(result["pilot_screen"],"FAIL_REGISTERED_CRITERIA")
            self.assertFalse(result["ensemble_evaluated"])
            self.assertEqual((output/"comparacion_visual.html").read_text().count('<article>'),50)
            self.assertTrue((output/"resultado_es.md").is_file())


class OrdinaryLoaderTests(unittest.TestCase):
    def test_brightness_leaves_global_rng_and_flip_decisions_unchanged(self):
        import random
        import numpy as np
        import torch
        from scripts.yolov8_uav_orthomosaic_flips_brightness_trainer import brightness_factor
        from scripts.yolov8_uav_advisor_augmentations import flip_parameters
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
        self.assertEqual(flips, [flip_parameters(profile["flips"], f"{i:064x}", e) for i in range(20) for e in range(30)])

    def test_every_epoch_is_ordinary_and_reproducible_without_changing_global_rng(self):
        import torch
        import numpy as np
        from scripts.yolov8_uav_repeat_factor_trainer import RuntimeTrace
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
        from scripts.yolov8_uav_validity import ValiditySegmentationTrainer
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
        from scripts.yolov8_uav_orthomosaic_flips_brightness_trainer import MildBrightnessTransform
        profile = rt.read_json(rt.CONFIG)["profile"]
        original = np.array([[[250, 100, 0], [99, 100, 101]]], dtype=np.uint8)
        target = object()
        labels = {"img": original, "im_file": "a.png", "_phase11_epoch": 0,
                  "semantic_mask": np.array([[0, 255]], dtype=np.uint8), "instances": target}
        with patch("scripts.yolov8_uav_orthomosaic_flips_brightness_trainer.brightness_factor", return_value=1.1):
            out = MildBrightnessTransform(profile)(labels)
        self.assertEqual(out["img"].tolist(), [[[255, 110, 0], [0, 0, 0]]])
        self.assertIs(out["instances"], target)
        self.assertEqual(out["semantic_mask"].tolist(), [[0, 255]])


if __name__ == "__main__":
    unittest.main()
