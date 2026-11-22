"""Paired seed29 runtime. Original seed17 evidence and implementations remain frozen."""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/local_context/yolov8_uav_paired_seed29"
CONFIG = ROOT / "configs/yolov8_uav_paired_seed29.json"
(OUTPUT / "runtime_settings").mkdir(parents=True, exist_ok=True)
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_CONFIG_DIR"] = str(OUTPUT / "runtime_settings")
os.environ["MPLCONFIGDIR"] = str(OUTPUT / "matplotlib_cache")

from scripts import run_yolov8_uav_orthomosaic_resampling_seed17 as legacy
from scripts import validate_yolov8_uav_orthomosaic_resampling_seed17_results as qa
from scripts.yolov8_uav_repeat_factor_sampling import require, sequence_hash
from scripts.yolov8_uav_paired_seed29_trainer import trainer_class, loader_audit
from scripts.yolov8_uav_validity import set_phase11_dataset_epoch
from scripts.yolov8_uav_repeat_factor_trainer import assert_control_arguments
from scripts.yolov8_uav_repeat_factor_sampling import planned_budget

shared = legacy.shared
CONDITION = "flips_hv"
VERSION = "PINNED_NATIVE_ORDINARY_NO_REPLACEMENT"
read_json, sha256 = qa.read_json, qa.sha256_file


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def validate_config(config):
    require(config["experiment_id"] == "Y8-UAV-PAIRED-S29", "Unexpected experiment")
    original = read_json(ROOT / "configs/yolov8_uav_orthomosaic_flips_seed17.json")
    expected_training = dict(original["training"], seed=29)
    require(config["training"] == expected_training, "Only the scientific seed may change")
    for key in ("reference_config", "reference_config_sha256", "reference_preparation", "reference_preparation_sha256",
                "evaluation", "environment", "weights", "sampling", "decision_rule", "block_budget", "profile_source"):
        require(config[key] == original[key], f"Frozen {key} changed")
    require(config["profile"] == dict(original["profile"], seed=29), "Flip treatment changed")
    require(config["local_output_root"] == str(OUTPUT.relative_to(ROOT)), "Unexpected output root")
    require(config["manual_blocks"] == ["control", "flips_hv"], "Two paired blocks required")
    auth = config["authorization"]
    require(auth["seed_this_command"] == 29 and auth["authorized_candidate_runs_this_command"] == 5
            and auth["authorized_control_runs_this_command"] == 5, "Exactly ten new runs required")
    for key in ("scientific_training_authorized", "new_inference_authorized", "complete_pending_fixed_evaluation_authorized"):
        require(auth[key] is True, f"Missing authorization: {key}")
    for key in ("advance_to_next_block_automatically", "retry_partial_training_authorized", "resume_partial_training_authorized",
                "external_access_authorized", "final_event_access_authorized"):
        require(auth[key] is False, f"Not authorized: {key}")
    require(config["alert_rule"] == {"classes": [2, 3], "confidence_threshold": .5, "operator": "OR",
            "decision_uses_ground_truth": False, "decision_uses_mask_iou": False,
            "false_alarm_budget": None, "keep_allowed": False}, "Fixed crop-alert endpoint changed")
    gate = read_json(ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json")["current_review_gate"]
    require(gate["candidate"] == config["experiment_id"] and gate["authorized_seed"] == 29
            and gate["authorized_new_runs"] == 10, "Active owner authorization differs")
    require(gate["external_access_authorized"] is False and gate["final_event_access_authorized"] is False,
            "Local development scope changed")


def resolved_config(config, fold, condition="flips_hv"):
    require(condition in config["manual_blocks"], "Unknown paired condition")
    resolved = legacy.run_config(config, fold, "control")
    rid = f"{fold['fold_id']}__{condition}__seed29"
    resolved.update(run_id=rid, condition=condition,
                    output_root=str((OUTPUT / "runs" / rid).relative_to(ROOT)))
    resolved["training"]["run_name"] = rid
    resolved["phase11_augmentation"] = dict(config["profile"]) if condition == "flips_hv" else None
    return resolved


def expected_seed29_reference(summary):
    """Argument/timing template only, never counted as a newly trained control."""
    result = copy.deepcopy(summary)
    require(result["training"]["resolved_training_arguments"]["seed"] == 17, "Wrong historical template")
    result["training"]["resolved_training_arguments"]["seed"] = 29
    return result


def reference_summary(config, fold, audited):
    old = read_json(ROOT / config["reference_config"])
    rid = f"{fold['fold_id']}__control__seed17"
    path = ROOT / old["local_output_root"] / "runs" / rid / "fixed_evaluation_summary.json"
    require(sha256(path) == audited["control_summary_sha256"], "Control summary changed")
    summary = read_json(path)
    training = summary["training"]
    require(training["status"] == "PASS" and training["epochs_completed"] == 30
            and len(training["timing"]["train_epoch_seconds"]) == 30
            and training["optimizer"] == "AdamW", "Incomplete/replayed ordinary control")
    require(sha256(Path(training["results_csv"])) == training["results_csv_sha256"], "Control log changed")
    require(sha256(Path(summary["checkpoint_path"])) == summary["checkpoint_sha256"]
            == audited["control_checkpoint_sha256"], "Ordinary epoch30 checkpoint changed")
    validation = read_json(qa.VALIDATION_PATH)
    predictions = {r["run_id"]: r["sha256"] for r in validation["prediction_records"]}
    require(sha256(Path(summary["prediction_record"])) == predictions[rid], "Control predictions changed")
    return summary


def validate_records(records, rows):
    expected = {r["sample_id"]: r for r in rows if r["future_split"] == "VALIDATION"}
    require(len(records) == len(expected) and {r["sample_id"] for r in records} == set(expected),
            "Held-out prediction identities differ")
    for sample in records:
        row = expected[sample["sample_id"]]
        require(sample["source_file"] == row["source_file"] and sample["event"] == row["event"]
                and int(sample["true_class_id"]) == int(row["class_id"]), "Prediction target metadata differs")
        require("laura" not in (sample["event"] + sample["source_file"]).lower(), "Final event in development predictions")


def preflight(config, guard=lambda: None):
    require(subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
            == "miguel/uav-preprocessing", "La rama activa debe ser miguel/uav-preprocessing; no se cambiará automáticamente")
    validate_config(config)
    registration = read_json(ROOT / config["runtime_registration"])
    require(registration["config_sha256"] == sha256(CONFIG), "Registered execution config changed")
    audit = read_json(ROOT / config["reference_control_audit"])
    for mapping in (registration["source_hashes"], audit["source_hashes"]):
        for path, digest in mapping.items():
            guard()
            require(sha256(ROOT / path) == digest, f"Registered implementation/input changed: {path}")
    visual = read_json(ROOT / "outputs/local_context/yolov8_uav_orthomosaic_flips_seed17/geometry_visual_audit.json")
    require(visual["status"] == "PASS" and visual["transform_checks"] == 12968
            and visual.get("assistant_visual_review", {}).get("status") == "PASS",
            "Geometry and representative visual review must be complete before training")
    for filename in ("runtime_registration.json", "proposal_audit.json"):
        frozen = read_json(ROOT / "outputs/local_context/yolov8_uav_repeat_factor_seed17" / filename)
        for path, digest in frozen["source_hashes"].items():
            require(sha256(ROOT / path) == digest, f"Historical evidence changed: {path}")
    for key in ("reference_config", "reference_preparation"):
        require(sha256(ROOT / config[key]) == config[key + "_sha256"], "Frozen data config changed")
    old, prep = read_json(ROOT / config["reference_config"]), read_json(ROOT / config["reference_preparation"])
    shared.validate_environment(config, shared.environment_record(config))
    from matplotlib import font_manager
    require(any("Arial.ttf" in p and Path(p).is_file() for p in font_manager.findSystemFonts()),
            "Arial local no disponible; se detiene para evitar una descarga automática")
    require(sha256(ROOT / config["weights"]["local_path"]) == config["weights"]["sha256"], "Initialization changed")
    _, isolation = qa.validate_split(old, prep)
    require(len(prep["folds"]) == 5, "Five folds required")
    allowed_root = (ROOT / old["base_r160_manifest"]).parent.resolve()
    assets, schedules, results, references = {}, {}, [], {}
    targets_verified = 0
    for fold, audited in zip(prep["folds"], audit["folds"], strict=True):
        guard()
        fid = fold["fold_id"]
        require(fid == audited["fold_id"], "Fold order changed")
        print(f"Comprobando datos, controles y flips: {fid}", flush=True)
        manifest = ROOT / fold["materialized_manifest"]
        rows = qa.read_csv(manifest)
        for row in rows:
            guard()
            require("laura" not in (row["event"] + row["source_file"]).lower(), "Final event referenced")
            for field, hashkey in (("image_path", "image_file_sha256"), ("label_path", "label_sha256"), ("validity_path", "validity_sha256")):
                path = (manifest.parent / row[field]).resolve()
                require(path.is_relative_to(allowed_root), "Input outside approved R160 data")
                if path not in assets:
                    assets[path] = sha256(path)
                require(assets[path] == row[hashkey], "R160 input changed")
        require(sha256(ROOT / fold["dataset_yaml"]) == fold["dataset_yaml_sha256"], "Dataset YAML changed")
        target_root = ROOT / fold["fold_root"] / "evaluation_targets"
        require(read_json(target_root / "summary.json") == fold["evaluation_target_summary"], "Targets summary changed")
        for target in fold["evaluation_target_summary"]["records"]:
            require(sha256(target_root / f"{target['sample_id']}.png") == target["mask_sha256"], "Original evaluation target changed")
            targets_verified += 1
        reference = reference_summary(config, fold, audited)
        records = qa.load_prediction_records(Path(reference["prediction_record"]))
        validate_records(records, rows)
        expected = dict(reference["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"])
        expected["dangerous_false_negative_count"] = reference["dangerous_false_negative_count"]
        qa.compare_metrics(qa.independently_compute_metrics(records), expected, fid + " control")
        reference = expected_seed29_reference(reference)
        schedule, image_check = loader_audit(config, fold, reference)
        budget = planned_budget(len(schedule.sample_ids))
        schedules[fid], references[fid] = schedule, reference
        results.append({"fold_id": fid, "image_loader": image_check,
                        "paired_control_exact": True, "budget": budget})
        gc.collect()
    require(shutil.disk_usage(OUTPUT).free >= 5 * 1024**3, "Se necesitan al menos 5 GB libres")
    result = {"status": "PASS", "date": legacy.now_utc(), "config_sha256": sha256(CONFIG),
              "registration_sha256": sha256(ROOT / config["runtime_registration"]),
              "folds": results, "isolation": isolation, "unique_input_files_verified": len(assets),
              "original_target_masks_verified": targets_verified, "models_loaded": 0, "epochs_started": 0,
              "external_accesses": 0, "final_event_source_reads": 0,
              "actual_optimizer_trace": "Required during each authorized scientific run"}
    path = OUTPUT / "execution_preflight.json"
    if path.exists():
        existing = read_json(path)
        require({k: v for k, v in existing.items() if k != "date"}
                == {k: v for k, v in result.items() if k != "date"}, "Preflight provenance changed")
        result = existing
    else:
        write_json(path, result)
    return prep, audit, schedules, references, result


def verify_training(resolved, schedule):
    output = ROOT / resolved["output_root"]
    completion = read_json(output / "training_complete.json")
    require(completion["status"] == "PASS" and completion["run_id"] == resolved["run_id"], "Training completion differs")
    require(completion["execution_config_sha256"] == sha256(CONFIG), "Training config differs")
    require(completion["registered_augmentation_profile"] == resolved["phase11_augmentation"]
            and completion["zero_augmentation"] is (resolved["phase11_augmentation"] is None) and completion["sampler"] == VERSION,
            "Completed training treatment differs")
    run_dir = output / "training" / resolved["run_id"]
    require(Path(completion["run_directory"]).resolve() == run_dir.resolve(), "Training directory differs")
    require(sha256(Path(completion["results_csv"])) == completion["results_csv_sha256"], "Training log changed")
    shared.normalized_results(Path(completion["results_csv"]), 30)
    require(set(completion["checkpoint_hashes"]) == {f"epoch{i}.pt" for i in range(30)} | {"last.pt", "best.pt"},
            "All 30 epoch checkpoints are required")
    for name, digest in completion["checkpoint_hashes"].items():
        require(sha256(run_dir / "weights" / name) == digest, "Checkpoint changed")
    trace = read_json(output / "runtime_trace.json")
    require(sha256(output / "runtime_trace.json") == completion["runtime_trace_sha256"], "Runtime trace changed")
    require(trace["status"] == "PASS" and trace["sample_stream_sha256"]
            == sequence_hash(s for e in schedule.epochs for s in e), "Training stream differs")
    budget = planned_budget(len(schedule.sample_ids))
    require(trace["batches"] == budget["total_batches"]
            and trace["presentations"] == budget["total_presentations"]
            and trace["optimizer_updates"] == budget["planned_optimizer_updates"]
            and trace["optimizer_step_indices_sha256"] == budget["optimizer_step_indices_sha256"], "Optimizer/batch budget differs")
    require(len(completion["timing"]["train_epoch_seconds"]) == 30, "Incomplete or replayed epochs")
    require(completion["resolved_training_arguments"]["seed"] == 29, "Seed29 training required")
    return completion


def run_training(resolved, schedule, reference, input_audit, guard=lambda: None):
    from ultralytics import YOLO, settings
    guard()
    output = ROOT / resolved["output_root"]
    run_dir = output / "training" / resolved["run_id"]
    require(not run_dir.exists(), "Entrenamiento parcial detectado: no se repetirá automáticamente")
    settings.update({"sync": False})
    monitor = shared.RuntimeMonitor()
    model = YOLO(str(ROOT / resolved["weights"]["local_path"]))
    for event in ("on_train_epoch_start", "on_train_batch_end", "on_train_epoch_end",
                  "on_val_start", "on_val_batch_end", "on_val_end"):
        model.add_callback(event, getattr(monitor, event))
    for event in ("on_train_batch_start", "on_val_batch_start", "on_train_epoch_start"):
        model.add_callback(event, lambda trainer: guard())
    started = time.perf_counter()
    model.add_callback("on_train_epoch_start", set_phase11_dataset_epoch)
    model.train(trainer=trainer_class(resolved["phase11_augmentation"], reference["training"]["resolved_training_arguments"]),
                **shared.training_arguments(resolved, output))
    seconds = time.perf_counter() - started
    trainer = model.trainer
    require(Path(trainer.save_dir).resolve() == run_dir.resolve(), "Unexpected output directory")
    trace = trainer.flips_trace.finish()
    write_json(output / "runtime_trace.json", trace)
    args = shared.serializable(vars(trainer.args))
    assert_control_arguments(args, reference["training"]["resolved_training_arguments"])
    results = run_dir / "results.csv"
    shared.normalized_results(results, 30)
    checkpoints = shared.expected_checkpoints(run_dir, 30) + [run_dir / "weights" / p for p in ("last.pt", "best.pt")]
    completion = {"status": "PASS", "experiment_id": resolved["experiment_id"], "run_id": resolved["run_id"],
                  "run_directory": str(run_dir), "results_csv": str(results), "results_csv_sha256": sha256(results),
                  "epochs_completed": 30, "epoch_checkpoint_count": 30,
                  "best_checkpoint": str(run_dir / "weights/best.pt"), "last_checkpoint": str(run_dir / "weights/last.pt"),
                  "checkpoint_hashes": {p.name: sha256(p) for p in checkpoints},
                  "resolved_training_arguments": args, "optimizer": type(trainer.optimizer).__name__,
                  "timing": {"total_wall_seconds": seconds, "total_wall_minutes": seconds/60,
                             "train_epoch_seconds": monitor.train_seconds, "validation_pass_seconds": monitor.validation_seconds},
                  "memory": {"peak_process_rss_bytes_sampled": monitor.peak_rss_bytes},
                  "input_audit_sha256": hashlib.sha256(json.dumps(input_audit, sort_keys=True).encode()).hexdigest(),
                  "zero_augmentation": resolved["phase11_augmentation"] is None, "registered_augmentation_profile": resolved["phase11_augmentation"],
                  "model_metrics_extracted": True, "alpha_validity_loss_adapter": "MaskedV8SegmentationLoss",
                  "sampler": VERSION, "runtime_trace_sha256": sha256(output / "runtime_trace.json"),
                  "execution_config_sha256": sha256(CONFIG)}
    write_json(output / "training_complete.json", completion)
    del model, trainer
    gc.collect()
    return verify_training(resolved, schedule)


def evaluate_run(config, fold, resolved, training, *, cached_only=False):
    output = ROOT / resolved["output_root"]
    if cached_only:
        require(all((output / name).is_file() for name in ("fixed_evaluation_summary.json", "evaluation_integrity.json",
                                                          "evaluation_intent.json", "predictions/epoch30_fixed.jsonl.gz")),
                "Completed evaluation artifacts missing; do not silently regenerate")
    intent = {"config_sha256": sha256(CONFIG), "checkpoint_sha256": training["checkpoint_hashes"]["epoch29.pt"],
              "manifest_sha256": sha256(ROOT / fold["materialized_manifest"]), "run_id": resolved["run_id"]}
    intent_path = output / "evaluation_intent.json"
    if intent_path.exists():
        require(read_json(intent_path) == intent, "Evaluation provenance changed")
    else:
        require(not (output / "predictions").exists() and not (output / "fixed_evaluation_summary.json").exists(),
                "Unregistered evaluation artifacts")
        write_json(intent_path, intent)
    summary = legacy.evaluate_fixed_run(config, fold, resolved, training)
    require(summary["run_id"] == resolved["run_id"] and summary["condition"] == resolved["condition"]
            and summary["training"] == training and summary["checkpoint_epoch"] == 30
            and summary["confidence_threshold"] == .5 and all(summary["checks"].values()), "Fixed evaluation differs")
    require(sha256(Path(summary["checkpoint_path"])) == summary["checkpoint_sha256"]
            == training["checkpoint_hashes"]["epoch29.pt"], "Wrong fixed checkpoint")
    records = qa.load_prediction_records(Path(summary["prediction_record"]))
    validate_records(records, qa.read_csv(ROOT / fold["materialized_manifest"]))
    expected = dict(summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"])
    expected["dangerous_false_negative_count"] = summary["dangerous_false_negative_count"]
    qa.compare_metrics(qa.independently_compute_metrics(records), expected, resolved["run_id"])
    integrity = {"checkpoint_sha256": summary["checkpoint_sha256"],
                 "prediction_sha256": sha256(Path(summary["prediction_record"])),
                 "summary_sha256": sha256(output / "fixed_evaluation_summary.json")}
    path = output / "evaluation_integrity.json"
    if path.exists():
        require(read_json(path) == integrity, "Completed evaluation files changed")
    else:
        write_json(path, integrity)
    return summary
