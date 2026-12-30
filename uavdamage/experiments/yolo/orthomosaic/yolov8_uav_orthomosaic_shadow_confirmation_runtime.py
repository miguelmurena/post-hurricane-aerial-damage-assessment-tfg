"""Locked multiseed shadow preparation and per-block execution; historical files stay frozen."""
from __future__ import annotations
from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
import copy
import gc
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

logger = get_logger(__name__)

OUTPUT = ROOT / "outputs/local_context/yolov8_uav_orthomosaic_shadow_confirmation"
CONFIG = ROOT / "configs/yolov8_uav_orthomosaic_shadow_confirmation.json"
HANDOFF = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
EXPERIMENT = "Y8-UAV-ORTHO-SHADOW-S29-S43"
BLOCKS = {"shadow29": (29, "shadow10_25"), "control43": (43, "control"), "shadow43": (43, "shadow10_25")}
(OUTPUT / "runtime_settings").mkdir(parents=True, exist_ok=True)
(OUTPUT / "matplotlib_cache").mkdir(parents=True, exist_ok=True)
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_CONFIG_DIR"] = str(OUTPUT / "runtime_settings")
os.environ["MPLCONFIGDIR"] = str(OUTPUT / "matplotlib_cache")
from uavdamage.experiments.yolo.orthomosaic import run_yolov8_uav_orthomosaic_resampling_seed17 as legacy
from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as qa
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import require, sequence_hash, planned_budget
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import assert_control_arguments
from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_shadow_confirmation_trainer import (
    trainer_class,
    loader_audit,
)
from uavdamage.validity.yolov8_uav_validity import set_phase11_dataset_epoch
shared, read_json, sha256 = legacy.shared, qa.read_json, qa.sha256_file
VERSION = "PINNED_NATIVE_ORDINARY_NO_REPLACEMENT"
os.environ["YOLO_CONFIG_DIR"] = str(OUTPUT / "runtime_settings")
os.environ["MPLCONFIGDIR"] = str(OUTPUT / "matplotlib_cache")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def validate_config(config):
    old = read_json(ROOT / config["reference_shadow_config"])
    require(
        config["experiment_id"] == EXPERIMENT
        and config["seeds"] == [29, 43]
        and config["report_seeds"] == [17, 29, 43],
        "Frozen seed scope changed",
    )
    for key in (
        "training",
        "evaluation",
        "environment",
        "weights",
        "profile",
        "profile_source",
        "profile_source_candidate",
        "profile_source_sha256",
        "sampling",
        "decision_rule",
        "block_budget",
        "reference_config",
        "reference_config_sha256",
        "reference_preparation",
        "reference_preparation_sha256",
        "reference_control_audit",
    ):
        require(config[key] == old[key], f"Frozen {key} changed")
    require(
        config["reference_seed29_config"] == "configs/yolov8_uav_paired_seed29.json",
        "Seed29 provenance changed",
    )
    require(
        config["manual_blocks"]
        == [{"id": k, "seed": s, "condition": c, "new_runs": 5} for k, (s, c) in BLOCKS.items()]
        and config["planned_new_trainings"] == 15,
        "Three five-run blocks required",
    )
    require(
        config["local_output_root"] == OUTPUT.relative_to(ROOT).as_posix()
        and config["runtime_registration"] == (OUTPUT / "runtime_registration.json").relative_to(ROOT).as_posix(),
        "Output paths changed",
    )
    auth = config["authorization"]
    require(auth["preparation_authorized"] is True, "Preparation consent absent")
    for key in (
        "scientific_training_authorized",
        "new_inference_authorized",
        "external_access_authorized",
        "final_event_access_authorized",
        "advance_to_next_block_automatically",
        "retry_partial_training_authorized",
        "resume_partial_training_authorized",
    ):
        require(auth[key] is False, "Immutable config cannot grant execution: " + key)
    for key in ("reference_config", "reference_preparation", "profile_source"):
        require(sha256(ROOT / config[key]) == config[key + "_sha256"], "Historical reference changed")


def require_execution(block, handoff=None):
    require(block in BLOCKS, "Unknown execution block")
    h = read_json(HANDOFF) if handoff is None else handoff
    gate = h["current_review_gate"]
    require(h["current_candidate"]["candidate_id"] == EXPERIMENT and gate["candidate"] == EXPERIMENT,
            "The active candidate changed")
    require(gate.get("training_authorized") is True and gate.get("new_inference_authorized") is True
            and block in gate.get("authorized_blocks", []),
            "This block requires explicit authorization from Miguel. Only confirmation setup is complete.")
    require(gate.get("authorized_new_runs") == 5*len(gate["authorized_blocks"])
            and len(gate["authorized_blocks"]) == len(set(gate["authorized_blocks"]))
            and set(gate["authorized_blocks"]).issubset(BLOCKS), "Execution authorization scope differs")
    require(gate.get("external_access_authorized") is False and gate.get("final_event_access_authorized") is False,
            "Only local development execution is allowed")


def for_seed(config, seed):
    require(seed in (17,29,43), "Unregistered seed")
    result = copy.deepcopy(config)
    result["training"]["seed"] = seed
    result["profile"]["seed"] = seed
    return result


def resolved_config(config, fold, block):
    seed, condition = BLOCKS[block]
    resolved = legacy.run_config(for_seed(config,seed), fold, "control")
    rid = f"{fold['fold_id']}__{condition}__seed{seed}"
    resolved.update(run_id=rid, condition=condition, manual_block=block,
                    output_root=(OUTPUT/"runs"/rid).relative_to(ROOT).as_posix())
    resolved["training"]["run_name"] = rid
    resolved["phase11_augmentation"] = dict(config["profile"],seed=seed) if condition != "control" else None
    return resolved


def expected_seed_reference(summary, seed):
    result = copy.deepcopy(summary)
    result["training"]["resolved_training_arguments"]["seed"] = seed
    return result


def validate_records(records, rows):
    expected = {r["sample_id"]: r for r in rows if r["future_split"] == "VALIDATION"}
    require(
        len(records) == len(expected) and {r["sample_id"] for r in records} == set(expected),
        "OOF identities differ",
    )
    for sample in records:
        row = expected[sample["sample_id"]]
        require(
            sample["source_file"] == row["source_file"]
            and sample["event"] == row["event"]
            and int(sample["true_class_id"]) == int(row["class_id"]),
            "Prediction metadata differs",
        )
        require("laura" not in (sample["event"] + sample["source_file"]).lower(), "Final event referenced")


def reused_summary(config, fold, seed, condition):
    registration = read_json(OUTPUT / "runtime_registration.json")
    key = f"{fold['fold_id']}__{condition}__seed{seed}"
    record = registration["reused_runs"][key]
    for path, digest in record["artifact_hashes"].items():
        require(sha256(ROOT / path) == digest, "Reused artifact changed: " + path)
    summary = read_json(ROOT / record["summary"])
    require(
        summary["status"] == "PASS"
        and summary["run_id"] == key
        and summary["condition"] == condition
        and summary["checkpoint_epoch"] == 30
        and summary["confidence_threshold"] == 0.5
        and not summary["checkpoint_selected_on_validation"]
        and not summary["threshold_selected_on_validation"]
        and all(summary["checks"].values()),
        "Reused endpoint differs",
    )
    training = summary["training"]
    require(
        training["status"] == "PASS"
        and training["epochs_completed"] == 30
        and len(training["timing"]["train_epoch_seconds"]) == 30
        and training["optimizer"] == "AdamW"
        and training["resolved_training_arguments"]["seed"] == seed,
        "Incomplete or differently seeded reference",
    )
    require(training["zero_augmentation"] is (condition == "control"), "Reference treatment differs")
    profile = training["registered_augmentation_profile"]
    require(
        profile == (dict(config["profile"], seed=seed) if condition != "control" else None),
        "Reused profile differs",
    )
    shared.normalized_results(Path(training["results_csv"]), 30)
    records = qa.load_prediction_records(Path(summary["prediction_record"]))
    validate_records(records, qa.read_csv(ROOT / fold["materialized_manifest"]))
    expected = dict(summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"])
    expected["dangerous_false_negative_count"] = summary["dangerous_false_negative_count"]
    qa.compare_metrics(qa.independently_compute_metrics(records), expected, key)
    return summary


def control_reference(config, fold, seed, schedules):
    if seed in (17,29):
        return reused_summary(config,fold,seed,"control")
    resolved = resolved_config(config,fold,"control43")
    training = verify_training(resolved,schedules[(43,fold["fold_id"])])
    return evaluate_run(config,fold,resolved,training,cached_only=True)


def preflight(config, guard=lambda: None):
    require(
        subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
        == "miguel/uav-preprocessing",
        "Expected working branch is inactive",
    )
    validate_config(config)
    h = read_json(HANDOFF)
    require(
        h["current_candidate"]["candidate_id"] == EXPERIMENT
        and h["current_review_gate"]["candidate"] == EXPERIMENT,
        "Active candidate differs",
    )
    registration = read_json(OUTPUT / "runtime_registration.json")
    require(registration["config_sha256"] == sha256(CONFIG), "Preparation config changed")
    for path, digest in registration["source_hashes"].items():
        guard()
        require(sha256(ROOT / path) == digest, "Registered source/evidence changed: " + path)
    visual = read_json(OUTPUT / "geometry_visual_audit.json")
    require(
        visual["status"] == "PASS"
        and visual["assistant_visual_review"]["status"] == "PASS"
        and visual["transform_checks"] == 19452
        and visual["parameter_draws_checked"] == 194520,
        "Both-seed geometry and visual audit required",
    )
    require(
        sha256(OUTPUT / "geometry_visual_audit.json") == registration["visual_audit_sha256"],
        "Visual record changed",
    )
    for sheet in visual["sheets"]:
        require(sha256(ROOT / sheet["path"]) == sheet["sha256"], "Representative sheet changed")
    old, prep = read_json(ROOT / config["reference_config"]), read_json(ROOT / config["reference_preparation"])
    shared.validate_environment(config, shared.environment_record(config))
    require(
        sha256(ROOT / config["weights"]["local_path"]) == config["weights"]["sha256"], "Initialization changed"
    )
    _, isolation = qa.validate_split(old, prep)
    require(len(prep["folds"]) == 5, "Five complete source folds required")
    allowed_root = (ROOT / old["base_r160_manifest"]).parent.resolve()
    assets, schedules, references, checks = {}, {}, {}, []
    targets = 0
    for fold in prep["folds"]:
        fid = fold["fold_id"]
        guard()
        logger.info("Checking data and both seeds: " + fid, extra={"flush": True})
        manifest = ROOT / fold["materialized_manifest"]
        require(sha256(manifest) == fold["materialized_manifest_sha256"], "Fold manifest changed")
        rows = qa.read_csv(manifest)
        for row in rows:
            require("laura" not in (row["event"] + row["source_file"]).lower(), "Final event referenced")
            for field, digest_key in (
                ("image_path", "image_file_sha256"),
                ("label_path", "label_sha256"),
                ("validity_path", "validity_sha256"),
            ):
                path = (manifest.parent / row[field]).resolve()
                require(path.is_relative_to(allowed_root), "Input outside approved R160")
                if path not in assets:
                    assets[path] = sha256(path)
                require(assets[path] == row[digest_key], "Input changed")
        require(sha256(ROOT / fold["dataset_yaml"]) == fold["dataset_yaml_sha256"], "Dataset YAML changed")
        target_root = ROOT / fold["fold_root"] / 'evaluation_targets'
        require(
            read_json(target_root / 'summary.json') == fold["evaluation_target_summary"],
            "Target summary changed",
        )
        for target in fold["evaluation_target_summary"]["records"]:
            require(
                sha256(target_root / (target['sample_id'] + '.png')) == target['mask_sha256'],
                "Original target changed",
            )
            targets += 1
        base = reused_summary(config, fold, 17, "control")
        original_shadow = reused_summary(config, fold, 17, "shadow10_25")
        control29 = reused_summary(config, fold, 29, "control")
        assert_control_arguments(
            original_shadow["training"]["resolved_training_arguments"],
            base["training"]["resolved_training_arguments"],
        )
        assert_control_arguments(
            control29["training"]["resolved_training_arguments"],
            expected_seed_reference(base, 29)["training"]["resolved_training_arguments"],
        )
        for seed in (29, 43):
            reference = control29 if seed == 29 else expected_seed_reference(base, 43)
            schedule, check = loader_audit(for_seed(config, seed), fold, reference)
            if seed == 29:
                trace = read_json(Path(control29["training"]["results_csv"]).parents[2] / 'runtime_trace.json')
                require(
                    trace['sample_stream_sha256']
                    == sequence_hash(s for epoch in schedule.epochs for s in epoch),
                    "Reused seed29 stream differs",
                )
                budget = planned_budget(len(schedule.sample_ids))
                require(
                    trace['optimizer_updates'] == budget['planned_optimizer_updates']
                    and trace['optimizer_step_indices_sha256'] == budget['optimizer_step_indices_sha256'],
                    "Reused control update schedule differs",
                )
            schedules[(seed, fid)], references[(seed, fid)] = schedule, reference
            checks.append(
                {
                    'seed': seed,
                    'fold_id': fid,
                    'loader': check,
                    'budget': planned_budget(len(schedule.sample_ids)),
                    'control_is_actual_completed_run': seed == 29,
                    'seed43_reference_is_argument_template_only': seed == 43,
                }
            )
        gc.collect()
    require(shutil.disk_usage(OUTPUT).free >= 5 * 1024**3, "At least5 GB local disk required")
    result = {
        'status': 'PASS',
        'config_sha256': sha256(CONFIG),
        'registration_sha256': sha256(OUTPUT / 'runtime_registration.json'),
        'folds': checks,
        'isolation': isolation,
        'unique_input_files_verified': len(assets),
        'original_target_masks_verified': targets,
        'models_loaded': 0,
        'epochs_started': 0,
        'new_inference_calls': 0,
        'external_accesses': 0,
        'final_event_source_reads': 0,
    }
    path = OUTPUT / 'execution_preflight.json'
    if path.exists():
        require(read_json(path) == result, "Preflight provenance changed")
    else:
        write_json(path, result)
    return prep, schedules, references, result

def verify_training(resolved, schedule):
    output = ROOT / resolved["output_root"]
    completion = read_json(output / "training_complete.json")
    require(
        completion["status"] == "PASS" and completion["run_id"] == resolved["run_id"],
        "Training completion differs",
    )
    require(completion["execution_config_sha256"] == sha256(CONFIG), "Training config differs")
    require(
        completion["registered_augmentation_profile"] == resolved["phase11_augmentation"]
        and completion["zero_augmentation"] is (resolved["phase11_augmentation"] is None)
        and completion["sampler"] == VERSION,
        "Completed training treatment differs",
    )
    run_dir = output / "training" / resolved["run_id"]
    require(Path(completion["run_directory"]).resolve() == run_dir.resolve(), "Training directory differs")
    require(sha256(Path(completion["results_csv"])) == completion["results_csv_sha256"], "Training log changed")
    shared.normalized_results(Path(completion["results_csv"]), 30)
    require(
        set(completion["checkpoint_hashes"]) == {f"epoch{i}.pt" for i in range(30)} | {"last.pt", "best.pt"},
        "All 30 epoch checkpoints are required",
    )
    for name, digest in completion["checkpoint_hashes"].items():
        require(sha256(run_dir / "weights" / name) == digest, "Checkpoint changed")
    trace = read_json(output / "runtime_trace.json")
    require(
        sha256(output / "runtime_trace.json") == completion["runtime_trace_sha256"], "Runtime trace changed"
    )
    require(
        trace["status"] == "PASS"
        and trace["sample_stream_sha256"] == sequence_hash(s for e in schedule.epochs for s in e),
        "Training stream differs",
    )
    budget = planned_budget(len(schedule.sample_ids))
    require(
        trace["batches"] == budget["total_batches"]
        and trace["presentations"] == budget["total_presentations"]
        and trace["optimizer_updates"] == budget["planned_optimizer_updates"]
        and trace["optimizer_step_indices_sha256"] == budget["optimizer_step_indices_sha256"],
        "Optimizer/batch budget differs",
    )
    require(len(completion["timing"]["train_epoch_seconds"]) == 30, "Incomplete or replayed epochs")
    require(
        completion["resolved_training_arguments"]["seed"] == resolved["training"]["seed"],
        "Paired seed training required",
    )
    return completion


def run_training(resolved, schedule, reference, input_audit, guard=lambda: None):
    require_execution(resolved["manual_block"])
    from ultralytics import YOLO, settings

    guard()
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
    for event in ("on_train_batch_start", "on_val_batch_start", "on_train_epoch_start"):
        model.add_callback(event, lambda trainer: guard())
    started = time.perf_counter()
    model.add_callback("on_train_epoch_start", set_phase11_dataset_epoch)
    model.train(
        trainer=trainer_class(
            resolved["phase11_augmentation"], reference["training"]["resolved_training_arguments"]
        ),
        **shared.training_arguments(resolved, output),
    )
    seconds = time.perf_counter() - started
    trainer = model.trainer
    require(Path(trainer.save_dir).resolve() == run_dir.resolve(), "Unexpected output directory")
    trace = trainer.shadow_trace.finish()
    write_json(output / "runtime_trace.json", trace)
    args = shared.serializable(vars(trainer.args))
    assert_control_arguments(args, reference["training"]["resolved_training_arguments"])
    results = run_dir / "results.csv"
    shared.normalized_results(results, 30)
    checkpoints = shared.expected_checkpoints(run_dir, 30) + [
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
        "checkpoint_hashes": {p.name: sha256(p) for p in checkpoints},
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
        "zero_augmentation": resolved["phase11_augmentation"] is None,
        "registered_augmentation_profile": resolved["phase11_augmentation"],
        "model_metrics_extracted": True,
        "alpha_validity_loss_adapter": "MaskedV8SegmentationLoss",
        "sampler": VERSION,
        "runtime_trace_sha256": sha256(output / "runtime_trace.json"),
        "execution_config_sha256": sha256(CONFIG),
    }
    write_json(output / "training_complete.json", completion)
    del model, trainer
    gc.collect()
    return verify_training(resolved, schedule)


def evaluate_run(config, fold, resolved, training, *, cached_only=False):
    output = ROOT / resolved["output_root"]
    if not cached_only:
        require_execution(resolved["manual_block"])
    if cached_only:
        require(
            all(
                (output / name).is_file()
                for name in (
                    "fixed_evaluation_summary.json",
                    "evaluation_integrity.json",
                    "evaluation_intent.json",
                    "predictions/epoch30_fixed.jsonl.gz",
                )
            ),
            "Completed evaluation artifacts missing; do not silently regenerate",
        )
    intent = {
        "config_sha256": sha256(CONFIG),
        "checkpoint_sha256": training["checkpoint_hashes"]["epoch29.pt"],
        "manifest_sha256": sha256(ROOT / fold["materialized_manifest"]),
        "run_id": resolved["run_id"],
    }
    intent_path = output / "evaluation_intent.json"
    if intent_path.exists():
        require(read_json(intent_path) == intent, "Evaluation provenance changed")
    else:
        require(
            not (output / "predictions").exists() and not (output / "fixed_evaluation_summary.json").exists(),
            "Unregistered evaluation artifacts",
        )
        write_json(intent_path, intent)
    summary = legacy.evaluate_fixed_run(config, fold, resolved, training)
    require(
        summary["run_id"] == resolved["run_id"]
        and summary["condition"] == resolved["condition"]
        and summary["training"] == training
        and summary["checkpoint_epoch"] == 30
        and summary["confidence_threshold"] == 0.5
        and all(summary["checks"].values()),
        "Fixed evaluation differs",
    )
    require(
        sha256(Path(summary["checkpoint_path"]))
        == summary["checkpoint_sha256"]
        == training["checkpoint_hashes"]["epoch29.pt"],
        "Wrong fixed checkpoint",
    )
    records = qa.load_prediction_records(Path(summary["prediction_record"]))
    validate_records(records, qa.read_csv(ROOT / fold["materialized_manifest"]))
    expected = dict(summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"])
    expected["dangerous_false_negative_count"] = summary["dangerous_false_negative_count"]
    qa.compare_metrics(qa.independently_compute_metrics(records), expected, resolved["run_id"])
    integrity = {
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "prediction_sha256": sha256(Path(summary["prediction_record"])),
        "summary_sha256": sha256(output / "fixed_evaluation_summary.json"),
    }
    path = output / "evaluation_integrity.json"
    if path.exists():
        require(read_json(path) == integrity, "Completed evaluation files changed")
    else:
        write_json(path, integrity)
    return summary
