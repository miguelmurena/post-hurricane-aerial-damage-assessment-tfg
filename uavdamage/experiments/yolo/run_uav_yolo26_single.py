"""Exactly one manually launched YOLO26 fold, paired with its cached YOLOv8 fold."""
from __future__ import annotations

import argparse
import csv
import math
import os
import signal
import sys
import time

from uavdamage._logging import get_logger

logger = get_logger(__name__)

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

from uavdamage import _platform
from uavdamage.experiments.classification import uav_native_instance_screen as native
from uavdamage.experiments.classification import run_uav_native_instance_screen as engine

ROOT, STATE = native.ROOT, native.STATE
CONFIG = ROOT / "configs/uav_yolo26_single_kennedy_seed17.json"
OUT = ROOT / "outputs/local_context/uav_yolo26_single_kennedy_seed17"
read_json, write_json, sha256, require = native.read_json, native.write_json, native.sha256, native.require


def load_spec():
    spec = read_json(CONFIG)
    require(
        spec["model_id"] == "yolo26n" and spec["fold_id"] == "fold_01_kennedy_green",
        "Only the registered YOLO26/Kennedy pair is prepared",
    )
    require((spec["epochs"], spec["seed"], spec["checkpoint_epoch"]) == (30, 17, 30), "Fixed seed17/epoch30 required")
    require(
        (spec["train_crops"], spec["validation_crops"], spec["new_scientific_trainings"]) == (2254, 988, 1),
        "Exactly one frozen fold required",
    )
    require(spec["confidence_threshold"] == spec["mask_match_iou"] == .5, "Paired evaluation thresholds changed")
    require(sha256(ROOT / spec["parent_config"]) == spec["parent_config_sha256"], "Parent scientific recipe changed")
    require(
        spec["authorization"]["manual_terminal_only"] and not spec["authorization"]["assistant_scientific_execution"],
        "Manual execution scope required",
    )
    require(
        not any(
            spec["authorization"][k]
            for k in (
                "new_yolo8_inference",
                "other_models",
                "other_folds",
                "later_seeds",
                "downloads",
                "installations",
                "partial_retry_resume",
                "automatic_winner_or_keep",
                "final_event",
            )
        ),
        "Unapproved extra action",
    )
    return spec, native.load_config()


def source_pins():
    paths = [
        CONFIG,
        ROOT / "uavdamage/experiments/yolo/run_uav_yolo26_single.py",
        ROOT / "scripts/run_uav_yolo26_single.sh",
        ROOT / "tests/test_uav_yolo26_single.py",
        native.OUT / "registration.json",
        native.OUT / "yolo26n_weight_check.json",
        native.OUT / "timing/yolo26n/timing.json",
        _platform.protocol_packages(ROOT) / "ultralytics/models/yolo/segment/val.py",
    ]
    return {**native.source_pins(), **{p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}}


def selected_fold(spec, folds):
    chosen = [f for f in folds if f["info"]["fold_id"] == spec["fold_id"]]
    require(len(chosen) == 1, "Selected fold absent or repeated")
    fold = chosen[0]
    require(fold["info"]["held_out_source"] == spec["held_out_source"], "Held-out source changed")
    require(
        len(fold["train"]) == spec["train_crops"] and len(fold["val"]) == spec["validation_crops"],
        "Selected population changed",
    )
    require(
        {r["source_file"] for r in fold["val"]} == {spec["held_out_source"]},
        "Evaluation includes another source",
    )
    require(
        spec["held_out_source"] not in {r["source_file"] for r in fold["train"]},
        "Evaluation source leaked into TRAIN",
    )
    return fold


def paired_reference(c, folds, fold):
    config = c
    records, _ = native.common.historical_yolo(config, folds, verify_checkpoints=True)
    ids = {r["sample_id"] for r in fold["val"]}
    paired = [r for r in records if r["sample_id"] in ids]
    native.common.validate_records(paired, fold["val"])
    require({r["source_file"] for r in paired} == {fold["info"]["held_out_source"]}, "Unpaired reference source")
    return paired, native.common.grouped_metrics(paired, config)


def prepare(spec, c):
    config = c
    native.registration_check(config)
    native.technical_receipt_check(config, "yolo26n")
    folds, _, audit, _ = native.common.data_and_targets(config, assets=True)
    fold = selected_fold(spec, folds)
    records, metrics = paired_reference(config, folds, fold)
    OUT.mkdir(parents=True, exist_ok=True)
    reference = OUT / "reference_predictions.json"
    reference_metrics = OUT / "reference_metrics.json"
    if reference.exists():
        require(
            read_json(reference) == records and read_json(reference_metrics) == metrics,
            "Prepared paired reference changed",
        )
    else:
        write_json(reference, records)
        write_json(reference_metrics, metrics)
    ids = sorted({r["sample_id"] for r in fold["val"]})
    representatives = sorted(set(audit["representative_sample_ids"]) & set(ids))
    prepared = {
        "status": "PREPARED_SINGLE_FOLD_MANUAL_ONLY",
        "sources": source_pins(),
        "paired_reference_sha256": sha256(reference),
        "paired_metrics_sha256": sha256(reference_metrics),
        "validation_ids": ids,
        "representative_ids": representatives,
    }
    path = OUT / "registration.json"
    if path.exists():
        require(
            read_json(path) == prepared, "Single-fold preparation changed; preserve registration for review"
        )
    else:
        write_json(path, prepared)
    write_json(
        OUT / "preparation_audit.json",
        {
            **audit,
            "selected_fold": spec["fold_id"],
            "single_train_count": len(fold["train"]),
            "single_validation_count": len(ids),
            "single_validation_class_counts": fold["info"]["validation_class_counts"],
            "reference_is_same_fold_only": True,
            "representative_ids": representatives,
            "scientific_runs_during_preparation": 0,
            "new_inference_during_preparation": 0,
            "claim_boundary": spec["claim_boundary"],
        },
    )
    return prepared


def registration_check(c):
    config = c
    native.registration_check(config)
    native.technical_receipt_check(config, "yolo26n")
    r = read_json(OUT / "registration.json")
    require(r["sources"] == source_pins(), "Single-fold implementation/provenance changed")
    require(
        sha256(OUT / "reference_predictions.json") == r["paired_reference_sha256"],
        "Paired reference predictions changed",
    )
    require(
        sha256(OUT / "reference_metrics.json") == r["paired_metrics_sha256"], "Paired reference metrics changed"
    )
    return r


def authorization(spec, state=None):
    state = read_json(STATE) if state is None else state
    gate = state.get("native_instance_single_seed17", {})
    require(state["current_candidate"]["candidate_id"] == spec["experiment_id"], "Another candidate is current")
    require(
        gate.get("status") == "READY_MANUAL_ONE_RUN" and not gate.get("authorization_consumed"),
        "Run already started/completed or requires review",
    )
    require(
        gate.get("authorized_new_runs") == 1
        and gate.get("authorized_model") == "yolo26n"
        and gate.get("authorized_fold") == spec["fold_id"],
        "Exactly this one model/fold needs authorization",
    )
    require(
        gate.get("manual_terminal_execution_only") is True
        and gate.get("assistant_scientific_execution_authorized") is False,
        "Manual-only gate missing",
    )
    require(
        gate.get("training_authorized") is True and gate.get("new_inference_authorized") is True,
        "Training/evaluation permission missing",
    )
    require(
        gate.get("final_event_access_authorized") is False
        and gate.get("partial_retry_resume_authorized") is False,
        "Final-event/retry guard missing",
    )
    require(
        gate.get("authorization_evidence") and gate.get("authorization_date"),
        "Explicit owner consent record missing",
    )
    return gate


def progress(spec, status, **details):
    state = read_json(STATE)
    gate = state["native_instance_single_seed17"]
    gate.update(
        status=status,
        authorization_consumed=True,
        authorized_new_runs=0,
        training_authorized=False,
        new_inference_authorized=False,
    )
    state["status"] = "NATIVE_SINGLE_" + status
    state["current_candidate"].update(
        status=status,
        new_training_authorized=False,
        new_inference_authorized=False,
        current_run="yolo26n" if status == "STARTED" else None,
    )
    state["current_review_gate"].update(
        status=status,
        training_authorized=False,
        new_inference_authorized=False,
        authorized_new_runs=0,
        authorized_blocks=[],
        required_action="Review this exact single-fold result or partial failure before any new model/seed/fold/retry.",
    )
    record = {
        "status": status,
        "model": "yolo26n",
        "fold_id": spec["fold_id"],
        "updated_on": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **details,
    }
    gate["progress"] = record
    write_json(STATE, state)
    write_json(OUT / "status.json", record)


def native_loss_history(path, epochs):
    """YOLO26 reports L1/semantic losses instead of the historical DFL schema."""
    components = ("box", "seg", "cls", "l1", "sem")
    with path.open(newline="") as handle:
        raw = list(csv.DictReader(handle))
    require(len(raw) == epochs, "Incomplete native epoch history")
    history = []
    for expected, row in enumerate(raw, 1):
        row = {k.strip(): v for k, v in row.items()}
        require(int(row["epoch"]) == expected, "Native epoch order differs")
        values = {f"{role}/{part}_loss": float(row[f"{role}/{part}_loss"])
                  for role in ("train", "val") for part in components}
        require(all(math.isfinite(v) for v in values.values()), "Nonfinite native loss history")
        history.append({"epoch": expected, **values})
    return history


def save_loss_curves(history, path):
    import matplotlib.pyplot as plt
    components = ("box", "seg", "cls", "l1", "sem")
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    for axis, name in zip(axes.flat, (*components, "sum"), strict=True):
        for role in ("train", "val"):
            values = [sum(r[f"{role}/{p}_loss"] for p in components) if name == "sum"
                      else r[f"{role}/{name}_loss"] for r in history]
            axis.plot(epochs, values, label=role)
        axis.set(title=f"{name} loss", xlabel="Epoch", ylabel="Loss")
        axis.legend()
    fig.suptitle("YOLO26 native losses; fixed final epoch, no checkpoint selection")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fit_single(c, fold, folder):
    config = c
    import torch
    from ultralytics import YOLO
    from uavdamage.experiments.yolo.run_yolov8_uav_phase9_baseline import RuntimeMonitor

    torch.set_num_threads(config["training"]["threads"])
    model = YOLO(str(native.verified_weight(config, "yolo26n")), task="segment")
    monitor = RuntimeMonitor()
    for name in (
        "on_train_epoch_start",
        "on_train_batch_end",
        "on_train_epoch_end",
        "on_val_start",
        "on_val_batch_end",
        "on_val_end",
    ):
        model.add_callback(name, getattr(monitor, name))
    started = time.perf_counter()
    model.train(trainer=engine.trainer_class(), **native.training_arguments(config, fold, "yolo26n", folder))
    seconds = time.perf_counter() - started
    trainer = model.trainer
    run_dir = folder / "training/yolo26n"
    require(trainer.save_dir.resolve() == run_dir.resolve(), "Unexpected single-run training directory")
    require(type(trainer.optimizer).__name__ == "AdamW", "Paired optimizer changed")
    epochs = config["training"]["epochs"]
    history = native_loss_history(run_dir / "results.csv", epochs)
    checkpoints = [run_dir / "weights" / f"epoch{k}.pt" for k in range(epochs)]
    require(all(p.is_file() for p in checkpoints), "An epoch checkpoint is missing")
    require(
        len(monitor.train_seconds) == epochs and len(monitor.validation_seconds) == epochs,
        "Training/validation coverage incomplete",
    )
    runtime = {
        "training_seconds": seconds,
        "peak_rss_bytes": monitor.peak_rss_bytes,
        "optimizer": "AdamW",
        "resolved_arguments": vars(trainer.args),
        "native_transfer": trainer.pretrained_transfer,
        "train_epoch_seconds": monitor.train_seconds,
        "validation_seconds": monitor.validation_seconds,
        "epochs_completed": epochs,
        "checkpoint_epoch": epochs,
        "starting_weight_sha256": sha256(native.verified_weight(config, "yolo26n")),
    }
    write_json(folder / "training_summary.json", runtime)
    write_json(folder / "loss_history.json", history)
    save_loss_curves(history, folder / "loss_curves.png")
    return runtime, YOLO(str(checkpoints[-1]), task="segment")


def verify_result(spec, c, fold, targets):
    config = c
    folder = OUT / "run"
    receipt = read_json(folder / "complete.json")
    require(
        receipt["sources"] == source_pins() and receipt["config_sha256"] == sha256(CONFIG),
        "Single-run result provenance changed",
    )
    require(
        receipt["fold_id"] == spec["fold_id"]
        and receipt["new_trainings"] == 1
        and receipt["checkpoint_epoch"] == 30,
        "Result scope differs",
    )
    for name, digest in receipt["artifacts"].items():
        require(sha256(folder / name) == digest, f"Single-run artifact changed: {name}")
    stored = read_json(folder / "predictions.json")
    recomputed = []
    for row in fold["val"]:
        instances = native.common.load_instances(folder / "masks" / f"{row['sample_id']}.npz")
        _, target, valid = native.common.load_supervision(row, fold["manifest"], targets[row["sample_id"]])
        recomputed.append(native.common.evaluate_instances(row, instances, target, valid))
    cleaned = [
        {**r, "predictions": [{k: v for k, v in p.items() if k != "native_box_iou"} for p in r["predictions"]]}
        for r in stored
    ]
    require(recomputed == cleaned, "Saved single-fold masks fail to reproduce evaluation")
    native.common.validate_records(recomputed, fold["val"])
    metrics = native.common.grouped_metrics(recomputed, config)
    require(metrics == read_json(folder / "metrics.json"), "Single-fold metrics changed")
    return metrics


def write_comparison(spec, c, metrics, runtime):
    config = c
    reference = read_json(OUT / "reference_metrics.json")
    report = {
        "models": {"yolov8n": reference, "yolo26n": metrics},
        "guardrails": native.common.safeguards(reference, metrics, config),
        "candidate_runtime": runtime,
        "fold_id": spec["fold_id"],
        "validation_count": spec["validation_crops"],
        "claim_boundary": spec["claim_boundary"],
        "scientific_decision": "PENDING",
        "automatic_winner": None,
        "reference_masks_archived": False,
        "new_yolo8_inference": False,
    }
    write_json(OUT / "comparison.json", report)
    lines = [
        "# YOLO26n-seg frente a YOLOv8n-seg: un entrenamiento",
        "",
        "Mismos 988 edificios de Kennedy Green; mismo entrenamiento, semilla17 y evaluación final fija.",
        "",
        "| Modelo | Macro F1 | Recall grave | Graves omitidos | Falsas alertas | Cobertura | IoU edificio | Dice |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, value in report["models"].items():
        p = value["pooled"]
        lines.append(
            f"| {name} | {p['macro_f1']:.4f} | {p['combined_major_destroyed_recall']:.4f} | "
            f"{p['dangerous_false_negative_count']} | {p['severe_false_positive_alerts_total']} | "
            f"{p['building_coverage']:.4f} | {p['ignore_aware_foreground_mean_iou']:.4f} | "
            f"{p['ignore_aware_dice']:.4f} |"
        )
    lines += [
        "",
        f"Tiempo de entrenamiento YOLO26: {runtime['training_seconds'] / 60:.1f} minutos.",
        f"Memoria residente máxima observada: {runtime['peak_rss_bytes'] / 1_000_000:.0f} MB.",
        "comparison.json incluye todas las clases, matrices, fuentes/eventos/modalidad, AP, calibración "
        "y salvaguardas.",
        "Una fuente y una semilla: comparación preliminar, sin ganador automático ni adopción "
        "definitiva. Laura sigue aislado.",
        "Las imágenes muestran máscaras de YOLO26; las máscaras de la referencia histórica no se archivaron.",
        "Se reutilizan las métricas de máscara originales de YOLOv8; no se inventa su máscara ni se "
        "repite su inferencia.",
        "",
    ]
    (OUT / "resultado_es.md").write_text("\n".join(lines))


def run_one(spec, c):
    config = c
    folder = OUT / "run"
    if (folder / "complete.json").is_file():
        folds, targets, _, _ = native.common.data_and_targets(config, assets=True)
        fold = selected_fold(spec, folds)
        metrics = verify_result(spec, config, fold, targets)
        write_comparison(spec, config, metrics, read_json(folder / "runtime.json"))
        logger.info(f"COMPLETE RESULT VERIFIED. No rerun. Report: {OUT / 'resultado_es.md'}")
        return
    authorization(spec)
    require(
        not folder.exists(), "Partial result. Do not retry or resume without review and separate authorization"
    )
    folds, targets, _, _ = native.common.data_and_targets(config, assets=True)
    fold = selected_fold(spec, folds)
    registration = read_json(OUT / "registration.json")
    require(
        sorted(r["sample_id"] for r in fold["val"]) == registration["validation_ids"],
        "Prepared evaluation population changed",
    )
    folder.mkdir()
    progress(spec, "STARTED", planned_trainings=1, epochs=30)
    try:
        # Exactly one fit call, fresh official weights. No loop over folds/models.
        runtime, model = fit_single(config, fold, folder)
        records = native.evaluate_yolo(
            config, model, fold["val"], fold, targets, folder, registration["representative_ids"], "yolo26n"
        )
        del model
        native.common.validate_records(records, fold["val"])
        metrics = native.common.grouped_metrics(records, config)
        write_json(folder / "metrics.json", metrics)
        write_json(folder / "runtime.json", runtime)
        artifacts = {p.relative_to(folder).as_posix(): sha256(p) for p in folder.rglob("*") if p.is_file()}
        write_json(
            folder / "complete.json",
            {
                "config_sha256": sha256(CONFIG),
                "sources": source_pins(),
                "artifacts": artifacts,
                "fold_id": spec["fold_id"],
                "new_trainings": 1,
                "checkpoint_epoch": 30,
            },
        )
        verify_result(spec, config, fold, targets)
        write_comparison(spec, config, metrics, runtime)
        progress(spec, "COMPLETED", trainings=1, evaluations=1, epochs=30, validation_cases=len(records))
    except BaseException:
        progress(spec, "PARTIAL_REQUIRES_REVIEW")
        raise
    logger.info(f"COMPLETE: one 30-epoch YOLO26 training run. Report: {OUT / 'resultado_es.md'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare one YOLO26 run with YOLOv8 on the same split")
    parser.add_argument("action", choices=("prepare", "verify", "run"), nargs="?", default="run")
    args = parser.parse_args(argv)
    native.shared.metrics.branch_check()
    spec, config = load_spec()
    native.environment_check(config)
    with engine.exclusive_lock(), engine.offline_execution():
        if args.action == "prepare":
            prepare(spec, config)
            logger.info("READY: one manual training run, 2,254 TRAIN / 988 VALIDATION. No models run.")
        elif args.action == "verify":
            registration_check(config)
            logger.info("Setup verified for one training run. No model was run.")
        else:
            registration_check(config)
            run_one(spec, config)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, engine.terminate)
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        logger.error(f"STOPPED: {exc}", extra={"stderr": True})
        sys.exit(130 if isinstance(exc, KeyboardInterrupt) else 1)
