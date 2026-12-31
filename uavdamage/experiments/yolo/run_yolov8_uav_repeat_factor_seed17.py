#!/usr/bin/env python3
"""Preflight and execute exactly five authorized RFS runs, without downloads."""
from __future__ import annotations

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
import argparse
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace

logger = get_logger(__name__)

# Set before importing Ultralytics, which otherwise checks connectivity on import.
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
OUTPUT = ROOT / "outputs/local_context/yolov8_uav_repeat_factor_seed17"
os.environ["YOLO_CONFIG_DIR"] = str(OUTPUT / "runtime_settings")
os.environ["MPLCONFIGDIR"] = str(OUTPUT / "matplotlib_cache")

from uavdamage.experiments.yolo.orthomosaic import run_yolov8_uav_orthomosaic_resampling_seed17 as legacy
from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as qa
from uavdamage.experiments.yolo.prepare_yolov8_uav_repeat_factor_seed17 import audit_loader
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import build_schedule, require, sequence_hash
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import assert_control_arguments, trainer_class

shared = legacy.shared
CONFIG = ROOT / "configs/yolov8_uav_orthomosaic_repeat_factor_seed17_execution.json"
STATE = OUTPUT / "execution_state.json"
REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-ORTHO-RFS-S17"
CONDITION = "repeat_factor"
read_json, sha256, write_json = qa.read_json, qa.sha256_file, legacy.write_json


def validate_config(config):
    prep_path = ROOT / config["preparation_config"]
    require(sha256(prep_path) == config["preparation_config_sha256"], "Preparation config changed")
    prep = read_json(prep_path)
    require(config["experiment_id"] == "Y8-UAV-ORTHO-RFS-S17", "Candidate changed")
    for key in ("training", "evaluation", "sampling", "environment"):
        require(config[key] == prep[key], f"Frozen {key} changed")
    require(config["local_output_root"] == OUTPUT.relative_to(ROOT).as_posix(), "Output root changed")
    auth = config["authorization"]
    require(auth["scientific_training_authorized"] and auth["new_inference_authorized"], "Execution is not authorized")
    require(auth["authorized_candidate_runs"] == 5 and auth["authorized_control_runs"] == 0,
            "Only five new candidates and no new controls are authorized")
    for key in ("later_seeds_authorized", "retry_training_authorized", "timing_authorized",
                "external_access_authorized", "final_event_access_authorized"):
        require(auth[key] is False, f"Unregistered authorization: {key}")
    require(config["decision_rule"] == prep["decision_rule"],
            "Metric definitions remain pending; do not choose them from observed results")


def resolved_config(config, fold):
    resolved = legacy.run_config(config, fold, "control")
    rid = f"{fold['fold_id']}__{CONDITION}__seed17"
    resolved.update(run_id=rid, condition=CONDITION,
                    output_root=(OUTPUT / "runs" / rid).relative_to(ROOT).as_posix())
    resolved["training"]["run_name"] = rid
    return resolved


def reference_summary(audited_fold):
    ref = audited_fold["references"]["control"]
    path = ROOT / ref["summary"]
    require(sha256(path) == ref["summary_sha256"], "Frozen control summary changed")
    summary = read_json(path)
    require(sha256(Path(summary["prediction_record"])) == ref["prediction_sha256"],
            "Frozen control predictions changed")
    training = summary["training"]
    require(training["status"] == "PASS" and training["epochs_completed"] == 30
            and len(training["timing"]["train_epoch_seconds"]) == 30
            and training["optimizer"] == "AdamW", "Control has an incomplete/replayed or incompatible training budget")
    return summary


def validate_records(records, rows):
    expected = {r["sample_id"]: r for r in rows if r["future_split"] == "VALIDATION"}
    require(len(records) == len(expected) and {r["sample_id"] for r in records} == set(expected),
            "Held-out prediction identities differ")
    for sample in records:
        row = expected[sample["sample_id"]]
        require(sample["source_file"] == row["source_file"] and sample["event"] == row["event"]
                and int(sample["true_class_id"]) == int(row["class_id"]), "Prediction target metadata differs")
        require("laura" not in sample["event"].lower(), "Final event in development predictions")


def actual_loader_preflight(schedule, resolved, reference, fold):
    """Exercise actual image/mask loading and normalization, without a model."""
    import torch
    import yaml
    from ultralytics.cfg import get_cfg
    from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer

    arguments = shared.training_arguments(resolved, ROOT / resolved["output_root"])
    arguments.update(task="segment", mode="train", model=str(ROOT / resolved["weights"]["local_path"]))
    args = get_cfg(overrides=arguments)
    # The pinned optimizer='auto' resolves to AdamW and sets warmup_bias_lr=0.
    # This mirrors that resolution for comparison only; training receives the
    # unchanged original arguments and checks the real resolution after setup.
    expected_resolved = dict(vars(args))
    expected_resolved["warmup_bias_lr"] = 0.0
    assert_control_arguments(expected_resolved, reference["training"]["resolved_training_arguments"])
    data = yaml.safe_load((ROOT / fold["dataset_yaml"]).read_text())
    data.update(nc=4, channels=3)
    cls = trainer_class(schedule, reference["training"]["resolved_training_arguments"])
    trainer = object.__new__(cls)
    trainer.args, trainer.data = args, data
    trainer.model = SimpleNamespace(stride=torch.tensor([32]))
    trainer.device, trainer.epoch = torch.device("cpu"), 0
    loader = trainer.get_dataloader(str(Path(data["path"]) / data["train"]), 16, -1, "train")
    require(len(loader.dataset) == fold["train_rows"], "Real TRAIN dataset population changed")
    batch = next(iter(loader))
    raw = batch["img"].clone()
    result = trainer.preprocess_batch(batch)
    require(torch.equal(result["img"], raw.float() / 255), "RGB normalization changed")
    require("validity_masks" in result,
            f"Alpha validity tensor missing from real batch: {list(result)}")
    loader.close()
    val_path = str(Path(data["path"]) / data["val"])
    candidate_loader = trainer.get_dataloader(val_path, 16, -1, "val")
    baseline = object.__new__(ValiditySegmentationTrainer)
    baseline.args, baseline.data, baseline.model = args, data, trainer.model
    baseline.device = trainer.device
    ordinary_loader = baseline.get_dataloader(val_path, 16, -1, "val")
    require(candidate_loader.dataset.im_files == ordinary_loader.dataset.im_files,
            "Validation population/order changed")
    a, b = next(iter(candidate_loader)), next(iter(ordinary_loader))
    require(a.keys() == b.keys(), "Validation batch fields changed")
    for key in a:
        require(torch.equal(a[key], b[key]) if isinstance(a[key], torch.Tensor) else a[key] == b[key],
                f"Validation batch changed: {key}")
    candidate_loader.close()
    ordinary_loader.close()
    return {"status": "PASS", "models_loaded": 0, "epochs_started": 0,
            "train_first_batch_matches_schedule": True, "RGB_div_255_exact": True,
            "validation_first_batch_bit_exact": True, "validation_population_order_exact": True}


def preflight(config):
    require(
        subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
        == "miguel/uav-preprocessing",
        "The active branch must be miguel/uav-preprocessing. No automatic branch change.",
    )
    validate_config(config)
    registration = read_json(ROOT / config["runtime_registration"])
    require(registration["config_sha256"] == sha256(CONFIG), "Registered execution config changed")
    for value, digest in registration["source_hashes"].items():
        require(sha256(ROOT / value) == digest, f"Registered implementation/input changed: {value}")
    audit = read_json(OUTPUT / "proposal_audit.json")
    for value, digest in audit["source_hashes"].items():
        require(sha256(ROOT / value) == digest, f"Frozen reference changed: {value}")
    old, prep = read_json(ROOT / config["reference_config"]), read_json(ROOT / config["reference_preparation"])
    require(config["weights"] == old["weights"], "Initialization changed")
    shared.validate_environment(config, shared.environment_record(config))
    _, isolation = qa.validate_split(old, prep)
    require(len(prep["folds"]) == 5, "Five folds required")
    allowed_root = (ROOT / old["base_r160_manifest"]).parent.resolve()
    hashed = {}
    schedules, results = {}, []
    for fold, previous in zip(prep["folds"], audit["folds"], strict=True):
        fid = fold["fold_id"]
        logger.info(f"Checking data, control and loader: {fid}", extra={"flush": True})
        require(fid == previous["fold_id"], "Fold order changed")
        manifest = ROOT / fold["materialized_manifest"]
        rows = qa.read_csv(manifest)
        for row in rows:
            require(
                "laura" not in row["event"].lower() and "laura" not in row["source_file"].lower(),
                "Final event referenced by a development manifest",
            )
            for field, hash_field in (
                ("image_path", "image_file_sha256"),
                ("label_path", "label_sha256"),
                ("validity_path", "validity_sha256"),
            ):
                path = (manifest.parent / row[field]).resolve()
                require(path.is_relative_to(allowed_root), "Input outside the approved R160 dataset")
                if path not in hashed:
                    hashed[path] = sha256(path)
                require(hashed[path] == row[hash_field], f"R160 input changed: {field}")
        require(sha256(ROOT / fold["dataset_yaml"]) == fold["dataset_yaml_sha256"], "Dataset YAML changed")
        target_root = ROOT / fold["fold_root"] / "evaluation_targets"
        target_summary = read_json(target_root / "summary.json")
        require(target_summary == fold["evaluation_target_summary"], "Frozen evaluation targets changed")
        for record in target_summary["records"]:
            require(
                sha256(target_root / f"{record['sample_id']}.png") == record["mask_sha256"],
                "Target mask changed",
            )
        schedule = build_schedule([r for r in rows if r["future_split"] == "TRAIN"], fold["held_out_source"])
        with gzip.open(OUTPUT / fid / "schedule.json.gz", "rt") as handle:
            frozen = json.load(handle)
        require(tuple(frozen["sample_ids"]) == schedule.sample_ids, "Frozen schedule population changed")
        require(
            [tuple(frozen["sample_ids"][i] for i in e) for e in frozen["epoch_indices"]] == schedule.epochs,
            "Frozen schedule differs from registered algorithm",
        )
        require(
            sequence_hash(s for e in schedule.epochs for s in e) == previous["schedule"]["sequence_sha256"],
            "Schedule hash changed",
        )
        reference = reference_summary(previous)
        records = qa.load_prediction_records(Path(reference["prediction_record"]))
        validate_records(records, rows)
        independent = qa.independently_compute_metrics(records)
        damage = dict(reference["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"])
        damage["dangerous_false_negative_count"] = reference["dangerous_false_negative_count"]
        qa.compare_metrics(independent, damage, fid + " control")
        loader = audit_loader(schedule)
        actual = actual_loader_preflight(schedule, resolved_config(config, fold), reference, fold)
        schedules[fid] = schedule
        results.append(
            {
                "fold_id": fid,
                "index_loader": loader,
                "real_loader": actual,
                "paired_control_exact": True,
                "budget": previous["budget"],
            }
        )
        gc.collect()
    require(
        shutil.disk_usage(OUTPUT).free >= 5 * 1024**3, "Five training runs require at least 5 GB of free space"
    )
    result = {
        "status": "PASS",
        "date": legacy.now_utc(),
        "config_sha256": sha256(CONFIG),
        "registration_sha256": sha256(ROOT / config["runtime_registration"]),
        "folds": results,
        "isolation": isolation,
        "unique_input_files_verified": len(hashed),
        "models_loaded": 0,
        "epochs_started": 0,
        "external_accesses": 0,
        "final_event_source_reads": 0,
        "actual_optimizer_trace": "Required during each of the five authorized scientific runs",
    }
    write_json(OUTPUT / "execution_preflight.json", result)
    return prep, audit, schedules, result


def verify_training(resolved, schedule):
    output = ROOT / resolved["output_root"]
    completion = read_json(output / "training_complete.json")
    require(
        completion["status"] == "PASS" and completion["run_id"] == resolved["run_id"],
        "Training completion differs",
    )
    require(completion["execution_config_sha256"] == sha256(CONFIG), "Training config differs")
    run_dir = output / "training" / resolved["run_id"]
    require(Path(completion["run_directory"]).resolve() == run_dir.resolve(), "Training directory differs")
    require(
        sha256(Path(completion["results_csv"])) == completion["results_csv_sha256"], "Training results changed"
    )
    shared.normalized_results(Path(completion["results_csv"]), 30)
    for name, digest in completion["checkpoint_hashes"].items():
        require(sha256(run_dir / "weights" / name) == digest, "Checkpoint changed")
    require(
        set(completion["checkpoint_hashes"]) == {f"epoch{i}.pt" for i in range(30)} | {"last.pt", "best.pt"},
        "The 30 epoch checkpoints are required",
    )
    trace = read_json(output / "runtime_trace.json")
    require(
        sha256(output / "runtime_trace.json") == completion["runtime_trace_sha256"], "Runtime trace changed"
    )
    require(
        trace["status"] == "PASS"
        and trace["sample_stream_sha256"] == sequence_hash(s for e in schedule.epochs for s in e),
        "Training stream differs",
    )
    from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import planned_budget

    budget = planned_budget(len(schedule.sample_ids))
    require(
        trace["batches"] == budget["total_batches"]
        and trace["presentations"] == budget["total_presentations"]
        and trace["optimizer_updates"] == budget["planned_optimizer_updates"]
        and trace["optimizer_step_indices_sha256"] == budget["optimizer_step_indices_sha256"],
        "Completed training has an incompatible optimizer/batch budget",
    )
    return completion


def run_training(resolved, schedule, reference, input_audit):
    from ultralytics import YOLO, settings

    output = ROOT / resolved["output_root"]
    run_dir = output / "training" / resolved["run_id"]
    require(not run_dir.exists(), "Partial training detected. No automatic retry.")
    settings.update({"sync": False})
    monitor = shared.RuntimeMonitor()
    model = YOLO(str(ROOT / resolved["weights"]["local_path"]))
    for event in (
        "on_train_epoch_start",
        "on_train_batch_end",
        "on_train_epoch_end",
        "on_val_start",
        "on_val_batch_end",
        "on_val_end",
    ):
        model.add_callback(event, getattr(monitor, event))
    started = time.perf_counter()
    model.train(
        trainer=trainer_class(schedule, reference["training"]["resolved_training_arguments"]),
        **shared.training_arguments(resolved, output),
    )
    seconds = time.perf_counter() - started
    trainer = model.trainer
    require(Path(trainer.save_dir).resolve() == run_dir.resolve(), "Unexpected output directory")
    trace = trainer.rfs_trace.finish()
    write_json(output / "runtime_trace.json", trace)
    args = shared.serializable(vars(trainer.args))
    assert_control_arguments(args, reference["training"]["resolved_training_arguments"])
    results = run_dir / "results.csv"
    shared.normalized_results(results, 30)
    checkpoint_paths = shared.expected_checkpoints(run_dir, 30) + [
        run_dir / "weights" / p for p in ("last.pt", "best.pt")
    ]
    completion = {
        "status": "PASS",
        "experiment_id": resolved["experiment_id"],
        "run_id": resolved["run_id"],
        "run_directory": str(run_dir),
        "results_csv": str(results),
        "results_csv_sha256": sha256(results),
        "epochs_completed": 30,
        "epoch_checkpoint_count": 30,
        "best_checkpoint": str(run_dir / "weights/best.pt"),
        "last_checkpoint": str(run_dir / "weights/last.pt"),
        "checkpoint_hashes": {p.name: sha256(p) for p in checkpoint_paths},
        "resolved_training_arguments": args,
        "optimizer": type(trainer.optimizer).__name__,
        "timing": {
            "total_wall_seconds": seconds,
            "total_wall_minutes": seconds / 60,
            "train_epoch_seconds": monitor.train_seconds,
            "validation_pass_seconds": monitor.validation_seconds,
        },
        "memory": {"peak_process_rss_bytes_sampled": monitor.peak_rss_bytes},
        "input_audit_sha256": hashlib.sha256(json.dumps(input_audit, sort_keys=True).encode()).hexdigest(),
        "zero_augmentation": True,
        "registered_augmentation_profile": None,
        "model_metrics_extracted": True,
        "alpha_validity_loss_adapter": "MaskedV8SegmentationLoss",
        "sampler": "Y8-UAV-ORTHO-RFS-v1",
        "runtime_trace_sha256": sha256(output / "runtime_trace.json"),
        "execution_config_sha256": sha256(CONFIG),
    }
    write_json(output / "training_complete.json", completion)
    del model, trainer
    gc.collect()
    return verify_training(resolved, schedule)


def next_run_action(status, completion_exists):
    if completion_exists:
        require(status in {"TRAINING", "TRAINED", "EVALUATING", "COMPLETE"}, "Unregistered completed training")
        return "REUSE_TRAINING"
    require(status == "NOT_STARTED", "Incomplete training run. Authorization required before repeating it.")
    return "TRAIN"


def synchronize_local_state(state):
    path = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
    current = read_json(path)
    require(
        current["current_review_gate"]["candidate"] == "Y8-UAV-ORTHO-RFS-S17", "Another candidate became active"
    )
    status = state["status"]
    current["status"] = f"RFS_FIVE_RUNS_{status}"
    current["orthomosaic_repeat_factor_seed17"].update(
        status=status,
        execution_state=STATE.relative_to(ROOT).as_posix(),
        completed_candidate_runs=sum(s == "COMPLETE" for s in state["runs"].values()),
        scientific_decision="PENDING",
        actual_optimizer_updates=state.get("actual_optimizer_updates", 0),
        training_authorized=status != "COMPLETE",
        remaining_not_started_runs=sum(s == "NOT_STARTED" for s in state["runs"].values()),
    )
    candidate = current["orthomosaic_repeat_factor_seed17"]
    for key in ("models_loaded", "epochs_started", "new_inference"):
        if key in candidate:
            candidate[f"preparation_{key}"] = candidate.pop(key)
    candidate.update(
        training_authorization_consumed=state.get("authorization_consumed", False),
        scientific_runs_started=sum(s != "NOT_STARTED" for s in state["runs"].values()),
        verified_scientific_epochs_completed=30
        * sum(s in {"TRAINED", "EVALUATING", "COMPLETE"} for s in state["runs"].values()),
    )
    current["current_review_gate"].update(
        status=f"RFS_FIVE_RUNS_{status}",
        training_authorized=status != "COMPLETE",
        required_action="MIGUEL_REVIEWS_RFS_RESULT_AND_RESOLVES_METRIC_DEFINITIONS"
        if status == "COMPLETE"
        else "FINISH_ONLY_THE_FIVE_AUTHORIZED_RFS_RUNS_NO_AUTOMATIC_TRAINING_RETRIES",
    )
    write_json(path, current)
    start, end = "<!-- RFS-EXECUTION-STATUS:START -->", "<!-- RFS-EXECUTION-STATUS:END -->"
    completed = sum(s == "COMPLETE" for s in state["runs"].values())
    note = (
        f"{start}\nEstado de ejecución: `{status}`. Entrenamientos con evaluación completa: {completed}/5. "
        f"Última actualización: {legacy.now_utc()}.\n\n"
        "La ejecución y la recuperación de evaluaciones completas usan exclusivamente esta autorización de cinco runs. "
        "No hay repetición automática de entrenamientos parciales. Decisión científica: `PENDING` "
        "hasta resolver las definiciones de métricas con Miguel. "
        f"Detalle en `outputs/local_context/yolov8_uav_repeat_factor_seed17/execution_state.json`.\n{end}"
    )
    for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
        document = path.parent / name
        original = document.read_text()
        require(start in original and end in original, "Local execution handoff marker is missing")
        before, rest = original.split(start, 1)
        _, after = rest.split(end, 1)
        document.write_text(before + note + after)


def execute(config, prep, audit, schedules, input_audit):
    if STATE.exists():
        state = read_json(STATE)
        require(state["config_sha256"] == sha256(CONFIG), "Execution configuration changed")
    else:
        state = {"status": "READY", "config_sha256": sha256(CONFIG), "authorized_candidate_runs": 5,
                 "authorized_control_runs": 0, "authorized_by": "Miguel", "authorization_date": "2026-09-08",
                 "runs": {f["fold_id"]: "NOT_STARTED" for f in prep["folds"]},
                 "external_accesses": 0, "final_event_source_reads": 0, "started_at": legacy.now_utc()}
    require(set(state["runs"]) == set(schedules), "Registered run population changed")
    active = None
    try:
        state["status"] = "IN_PROGRESS"
        write_json(STATE, state)
        synchronize_local_state(state)
        for index, (fold, reference) in enumerate(zip(prep["folds"], audit["folds"], strict=True), 1):
            active = fid = fold["fold_id"]
            resolved = resolved_config(config, fold)
            output = ROOT / resolved["output_root"]
            output.mkdir(parents=True, exist_ok=True)
            action = next_run_action(state["runs"][fid], (output / "training_complete.json").is_file())
            logger.info(f"\n[{index}/5] {fold['held_out_source']} — {action}", extra={"flush": True})
            if action == "TRAIN":
                state["runs"][fid] = "TRAINING"
                state["authorization_consumed"] = True
                write_json(STATE, state)
                synchronize_local_state(state)
                write_json(output / "resolved_config.json", resolved)
                training = run_training(resolved, schedules[fid], reference_summary(reference), input_audit)
            else:
                training = verify_training(resolved, schedules[fid])
            state["runs"][fid] = "EVALUATING"
            write_json(STATE, state)
            summary = legacy.evaluate_fixed_run(config, fold, resolved, training)
            require(summary["run_id"] == resolved["run_id"] and summary["condition"] == CONDITION
                    and summary["training"] == training and summary["checkpoint_epoch"] == 30
                    and summary["confidence_threshold"] == .5 and all(summary["checks"].values()),
                    "Existing fixed evaluation belongs to a different run/protocol")
            require(sha256(Path(summary["checkpoint_path"])) == summary["checkpoint_sha256"]
                    == training["checkpoint_hashes"]["epoch29.pt"], "Fixed checkpoint differs from completed training")
            validate_records(qa.load_prediction_records(Path(summary["prediction_record"])),
                             qa.read_csv(ROOT / fold["materialized_manifest"]))
            manifest_path = output / "evaluation_integrity.json"
            integrity = {"checkpoint_sha256": sha256(Path(summary["checkpoint_path"])),
                         "prediction_sha256": sha256(Path(summary["prediction_record"])),
                         "summary_sha256": sha256(output / "fixed_evaluation_summary.json")}
            if manifest_path.exists():
                require(read_json(manifest_path) == integrity, "Completed evaluation files changed")
            else:
                write_json(manifest_path, integrity)
            state["runs"][fid] = "COMPLETE"
            write_json(STATE, state)
            synchronize_local_state(state)
            gc.collect()
        from uavdamage.reporting.report_yolov8_uav_repeat_factor_seed17 import aggregate
        summary = aggregate(config, prep, audit)
        state.update(status="COMPLETE", completed_at=legacy.now_utc(), scientific_epochs_completed=150,
                     fixed_evaluations_completed=5, actual_optimizer_updates=summary["actual_optimizer_updates"],
                     report=(REPORT.relative_to(ROOT) / "summary.json").as_posix())
        state.pop("error", None)
        write_json(STATE, state)
        synchronize_local_state(state)
        logger.info(
            f"\nCOMPLETE: five training runs and five evaluations.\nReport: {OUTPUT / 'resultado_es.md'}",
            extra={"flush": True},
        )
    except BaseException as exc:
        state.update(
            status="STOPPED", stopped_at=legacy.now_utc(), active_fold=active, error=f"{type(exc).__name__}: {exc}"
        )
        write_json(STATE, state)
        synchronize_local_state(state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Consume the authorization for five candidate runs")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "execution.lock").open("a+") as lock:
        try:
            _platform.lock_exclusive(lock)
        except BlockingIOError:
            raise SystemExit("This experiment is already running in another terminal.")
        config = read_json(CONFIG)
        prep, audit, schedules, checked = preflight(config)
        logger.info("PASS: checks complete. No training during preflight.", extra={"flush": True})
        if args.execute:
            execute(config, prep, audit, schedules, checked)


if __name__ == "__main__":
    main()
