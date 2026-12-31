"""Exactly one manually launched YOLO11 fold, paired with its cached YOLOv8 fold."""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import signal
import ssl
import sys
import time
import urllib.request

from uavdamage._logging import get_logger

logger = get_logger(__name__)

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

from uavdamage import _platform
from uavdamage.experiments.classification import uav_native_instance_screen as native
from uavdamage.experiments.classification import run_uav_native_instance_screen as engine
from uavdamage.experiments.yolo import run_uav_yolo26_single as prior

ROOT, STATE = native.ROOT, native.STATE
CONFIG = ROOT / "configs/uav_yolo11_single_kennedy_seed17.json"
OUT = ROOT / "outputs/local_context/uav_yolo11_single_kennedy_seed17"
read_json, write_json, sha256, require = native.read_json, native.write_json, native.sha256, native.require


def load_spec():
    spec = read_json(CONFIG)
    require(
        spec["model_id"] == "yolo11n" and spec["fold_id"] == "fold_01_kennedy_green",
        "Only the registered YOLO11/Kennedy pair is prepared",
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
        spec["authorization"]["manual_weight_check"]
        and spec["authorization"]["download_requires_explicit_terminal_consent"],
        "Manual technical/download gates required",
    )
    require(
        spec["authorization"]["new_trainings"] == 1 and spec["authorization"]["new_yolo8_trainings"] == 0,
        "Exactly one new model fit is authorized",
    )
    require(spec["technical_timing_epochs"] == 0, "No additional training is prepared")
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
        ROOT / "uavdamage/experiments/yolo/run_uav_yolo11_single.py",
        ROOT / "scripts/run_uav_yolo11_single.sh",
        ROOT / "tests/test_uav_yolo11_single.py",
        prior.OUT / "run/complete.json",
        prior.OUT / "run/predictions.json",
        prior.OUT / "run/metrics.json",
        _platform.protocol_packages(ROOT) / "ultralytics/models/yolo/segment/val.py",
    ]
    return {**prior.source_pins(), **{p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}}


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
    prior.registration_check(config)
    folds, targets, audit, _ = native.common.data_and_targets(config, assets=True)
    fold = selected_fold(spec, folds)
    records, metrics = paired_reference(config, folds, fold)
    previous_spec, _ = prior.load_spec()
    previous_metrics = prior.verify_result(previous_spec, config, fold, targets)
    metrics = {"yolov8n": metrics, "yolo26n": previous_metrics}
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
            "baseline_models": ["yolov8n", "yolo26n"],
            "new_reference_inference": 0,
            "weight_status": "LOCAL_VERIFIED"
            if native.weight_path(config, "yolo11n").is_file()
            else "MANUAL_DOWNLOAD_CONSENT_REQUIRED",
            "claim_boundary": spec["claim_boundary"],
        },
    )
    return prepared


def completed_reference_check(c):
    config = c
    prior.registration_check(config)
    prior_receipt = read_json(prior.OUT / "run/complete.json")
    require(prior_receipt["sources"] == prior.source_pins(), "Completed YOLO26 provenance changed")
    for name, digest in prior_receipt["artifacts"].items():
        require(sha256(prior.OUT / "run" / name) == digest, f"Completed YOLO26 reference changed: {name}")


def registration_check(c):
    config = c
    completed_reference_check(config)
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
    gate = state.get("native_instance_yolo11_single_seed17", {})
    require(state["current_candidate"]["candidate_id"] == spec["experiment_id"], "Another candidate is current")
    require(
        gate.get("status") == "READY_MANUAL_ONE_RUN" and not gate.get("authorization_consumed"),
        "Run already started/completed or requires review",
    )
    require(
        gate.get("authorized_new_runs") == 1
        and gate.get("authorized_model") == "yolo11n"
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
        gate.get("final_event_access_authorized") is False and gate.get("partial_retry_resume_authorized") is False,
        "Final-event/retry guard missing",
    )
    require(gate.get("manual_weight_check_authorized") is True, "Manual compatibility-check scope missing")
    require(
        all(
            gate.get(k) is False
            for k in (
                "other_models_authorized",
                "other_folds_authorized",
                "later_seeds_authorized",
                "download_authorized",
                "installation_authorized",
                "keep_allowed",
            )
        ),
        "Extra scope cannot be enabled",
    )
    require(
        gate.get("authorization_evidence") and gate.get("authorization_date"), "Explicit owner consent record missing"
    )
    return gate


def acquire_weight(c, consent):
    """One bounded official download, only after explicit manual terminal consent."""
    config = c
    require(consent == "DESCARGAR", "Download not authorized. Type DESCARGAR in Terminal for this file")
    spec = config["models"]["yolo11n"]
    path = native.weight_path(config, "yolo11n")
    partial = path.with_suffix(".pt.partial")
    require(
        not path.exists() and not partial.exists(),
        "Existing or partial file. Keep the output and request review",
    )
    attempt = OUT / "download_attempt.json"
    require(not attempt.exists(), "Download already attempted. No automatic retry")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        attempt,
        {
            "status": "STARTED",
            "manual_input": consent,
            "model": "yolo11n",
            "url": spec["weight_url"],
            "sha256": spec["weight_sha256"],
            "maximum_bytes": spec["maximum_download_bytes"],
            "sources": source_pins(),
            "authorized_on": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    )
    import certifi

    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(spec["weight_url"], context=context, timeout=30) as response:
        require(response.geturl().startswith("https://"), "Only HTTPS release assets are allowed")
        declared = response.headers.get("Content-Length")
        if declared:
            require(
                0 < int(declared) <= spec["maximum_download_bytes"], "Official response exceeds registered size"
            )
        with partial.open("xb") as handle:
            while True:
                chunk = response.read(min(64 * 1024, spec["maximum_download_bytes"] - size + 1))
                if not chunk:
                    break
                size += len(chunk)
                require(size <= spec["maximum_download_bytes"], "Download exceeds registered size")
                handle.write(chunk)
                digest.update(chunk)
    require(
        size > 0 and digest.hexdigest() == spec["weight_sha256"],
        "Downloaded weight SHA-256 differs; preserve partial for review",
    )
    partial.replace(path)
    write_json(
        OUT / "download_receipt.json",
        {
            "status": "PASS",
            "manual_input": consent,
            "model": "yolo11n",
            "url": spec["weight_url"],
            "bytes": size,
            "sha256": digest.hexdigest(),
            "completed_on": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    )
    return native.verified_weight(config, "yolo11n")


def setup_weights(spec, c):
    config = c
    gate = authorization(spec)
    require(
        gate.get("manual_weight_check_authorized") is True,
        "Manual synthetic compatibility check not authorized",
    )
    require(not (OUT / "setup_failure.json").exists(), "Technical check failed previously; review before retry")
    if not native.weight_path(config, "yolo11n").exists():
        require(sys.stdin.isatty(), "Run this command yourself in Terminal to authorize the download")
        logger.info("Official YOLO11n-seg weights are missing (~6 MB).")
        logger.info(
            "Only that public GitHub file will be downloaded to outputs/local_context/. No packages will be installed."
        )
        logger.info("AGENTS.md requires explicit download authorization. Type DESCARGAR to authorize this file.")
        acquire_weight(config, input("Authorization: ").strip())
    native.verified_weight(config, "yolo11n")
    with engine.offline_execution():
        receipt_path = native.OUT / "yolo11n_weight_check.json"
        if receipt_path.exists():
            native.technical_receipt_check(config, "yolo11n")
            receipt = read_json(receipt_path)
        else:
            try:
                receipt = native.check_weights(config, "yolo11n")
            except BaseException:
                write_json(OUT / "setup_failure.json", {"status": "WEIGHT_CHECK_FAILED_REQUIRES_REVIEW"})
                raise
        write_json(OUT / "weight_check.json", receipt)
    logger.info("Weights and compatibility verified. Starting the single 30-epoch training run.")


def progress(spec, status, **details):
    state = read_json(STATE)
    gate = state["native_instance_yolo11_single_seed17"]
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
        current_run="yolo11n" if status == "STARTED" else None,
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
        "model": "yolo11n",
        "fold_id": spec["fold_id"],
        "updated_on": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **details,
    }
    gate["progress"] = record
    write_json(STATE, state)
    write_json(OUT / "status.json", record)


def native_loss_history(path, epochs):
    """YOLO11 uses DFL; its absent auxiliary semantic head logs zero terms."""
    components = ("box", "seg", "cls", "dfl", "sem")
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
        require(values["train/sem_loss"] == values["val/sem_loss"] == 0, "Unexpected semantic head in YOLO11")
        history.append({"epoch": expected, **values})
    return history


def save_loss_curves(history, path):
    import matplotlib.pyplot as plt
    components = ("box", "seg", "cls", "dfl")
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    for axis, name in zip(list(axes.flat)[:5], (*components, "sum"), strict=True):
        for role in ("train", "val"):
            values = [sum(r[f"{role}/{p}_loss"] for p in components) if name == "sum"
                      else r[f"{role}/{name}_loss"] for r in history]
            axis.plot(epochs, values, label=role)
        axis.set(title=f"{name} loss", xlabel="Epoch", ylabel="Loss")
        axis.legend()
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0.05,
        0.7,
        "YOLO11 has no auxiliary semantic head.\nLogged semantic zeros are not computed.\nFinal epoch 30; "
        "confidence 0.50.",
        va="top",
    )
    fig.suptitle("YOLO11 native losses; fixed final epoch, no checkpoint selection")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fit_single(c, fold, folder):
    config = c
    import torch
    from ultralytics import YOLO
    from uavdamage.experiments.yolo.run_yolov8_uav_phase9_baseline import RuntimeMonitor

    torch.set_num_threads(config["training"]["threads"])
    model = YOLO(str(native.verified_weight(config, "yolo11n")), task="segment")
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
    model.train(trainer=engine.trainer_class(), **native.training_arguments(config, fold, "yolo11n", folder))
    seconds = time.perf_counter() - started
    trainer = model.trainer
    run_dir = folder / "training/yolo11n"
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
        "starting_weight_sha256": sha256(native.verified_weight(config, "yolo11n")),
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
    references = read_json(OUT / "reference_metrics.json")
    report = {
        "models": {**references, "yolo11n": metrics},
        "guardrails": native.common.safeguards(references["yolov8n"], metrics, config),
        "diagnostic_guardrails_vs_yolo26": native.common.safeguards(references["yolo26n"], metrics, config),
        "candidate_runtime": runtime,
        "fold_id": spec["fold_id"],
        "validation_count": spec["validation_crops"],
        "claim_boundary": spec["claim_boundary"],
        "scientific_decision": "PENDING",
        "automatic_winner": None,
        "reference_masks_archived": {"yolov8n": False, "yolo26n": True},
        "new_yolo8_inference": False,
        "new_yolo26_inference": False,
    }
    write_json(OUT / "comparison.json", report)
    lines = [
        "# YOLO11n-seg frente a YOLOv8n-seg y YOLO26n-seg: un entrenamiento",
        "",
        "Mismos 988 edificios de Kennedy Green, presupuesto de 30 épocas, semilla 17 y evaluación final fija.",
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
        f"Tiempo de entrenamiento YOLO11: {runtime['training_seconds'] / 60:.1f} minutos.",
        f"Memoria residente máxima observada: {runtime['peak_rss_bytes'] / 1_000_000:.0f} MB.",
        "comparison.json incluye todas las clases, matrices, fuentes/eventos/modalidad, AP, calibración "
        "y salvaguardas.",
        "Una fuente y una semilla: comparación preliminar, sin ganador automático ni adopción "
        "definitiva. Laura sigue aislado.",
        "Las imágenes muestran las mismas muestras de YOLO11 y YOLO26; las máscaras históricas de YOLOv8 "
        "no se archivaron.",
        "Se reutilizan ambos resultados previos; no se repite ningún entrenamiento ni inferencia de las referencias.",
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
    native.technical_receipt_check(config, "yolo11n")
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
        write_json(folder / "starting_weight_check.json", read_json(OUT / "weight_check.json"))
        # Exactly one fit call, fresh official weights. No loop over folds/models.
        runtime, model = fit_single(config, fold, folder)
        records = native.evaluate_yolo(
            config, model, fold["val"], fold, targets, folder, registration["representative_ids"], "yolo11n"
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
    logger.info(f"COMPLETE: one 30-epoch YOLO11 training run. Report: {OUT / 'resultado_es.md'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare one YOLO11 run with YOLOv8 on the same split")
    parser.add_argument("action", choices=("prepare", "verify", "run"), nargs="?", default="run")
    args = parser.parse_args(argv)
    native.shared.metrics.branch_check()
    spec, config = load_spec()
    native.environment_check(config)
    with engine.exclusive_lock():
        if args.action == "prepare":
            with engine.offline_execution():
                prepare(spec, config)
            logger.info("READY: one manual training run, 2,254 TRAIN / 988 VALIDATION. No models run.")
        elif args.action == "verify":
            with engine.offline_execution():
                registration_check(config)
            logger.info("Setup verified for one training run. No model was run.")
        else:
            with engine.offline_execution():
                registration_check(config)
                if not (OUT / "run/complete.json").is_file():
                    authorization(spec)
                    require(not (OUT / "run").exists(), "Partial result. Review before retrying or resuming")
            if not (OUT / "run/complete.json").is_file():
                setup_weights(spec, config)
            with engine.offline_execution():
                run_one(spec, config)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, engine.terminate)
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        logger.error(f"STOPPED: {exc}", extra={"stderr": True})
        sys.exit(130 if isinstance(exc, KeyboardInterrupt) else 1)
