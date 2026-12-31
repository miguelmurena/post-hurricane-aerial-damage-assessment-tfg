"""One explicitly authorized native-model block per manual Terminal launch.

No network/downloader/installer is provided. All scientific gates start closed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
import signal
import sys
import time
from unittest.mock import patch

from uavdamage._logging import get_logger

logger = get_logger(__name__)

# Set these before importing Ultralytics, including direct module invocations.
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

from uavdamage import _platform
from uavdamage.experiments.classification import uav_native_instance_screen as experiment


@contextmanager
def offline_execution():
    def denied(*args, **kwargs):
        raise RuntimeError("External requests are disabled in the experiment launcher")

    with (
        patch("requests.sessions.Session.request", denied),
        patch("urllib.request.urlopen", denied),
        patch("socket.create_connection", denied),
    ):
        yield


@contextmanager
def exclusive_lock():
    experiment.OUT.mkdir(parents=True, exist_ok=True)
    with (experiment.OUT / "execution.lock").open("a") as handle:
        try:
            _platform.lock_exclusive(handle)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is using this block. Do not start a second one.") from exc
        try:
            yield
        finally:
            _platform.unlock(handle)


def progress(model_id, status, **details):
    state = experiment.read_json(experiment.STATE)
    block = state["native_instance_screen_seed17"]
    block["status"] = status
    state["status"] = "NATIVE_INSTANCE_" + status
    record = {
        "model_id": model_id,
        "status": status,
        "updated_on": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **details,
    }
    block.setdefault("model_progress", {})[model_id] = record
    if status == "STARTED":
        block.setdefault("consumed_manual_models", []).append(model_id)
    if status in {"COMPLETED", "PARTIAL_REQUIRES_REVIEW"}:
        block.update(authorized_action=None, authorized_model=None, authorized_new_runs=0)
        state["current_review_gate"].update(
            training_authorized=False,
            new_inference_authorized=False,
            authorized_new_runs=0,
            authorized_blocks=[],
            required_action="Review this model before any new model/seed, retry or resume.",
        )
    state["current_candidate"].update(status=status, current_run=model_id if status == "STARTED" else None)
    experiment.write_json(experiment.STATE, state)
    experiment.write_json(experiment.OUT / "status.json", record)


def trainer_class(*, timing=False):
    from uavdamage.validity.uav_native_instance_validity import NativeValiditySegmentationTrainer

    class FixedEpochTrainer(NativeValiditySegmentationTrainer):
        def final_eval(self):
            # The only final scientific inference uses epoch29.pt (epoch 30).
            # Do not evaluate automatically selected best.pt as a second endpoint.
            return None

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg, weights, verbose)
            experiment.require(weights is not None, "Scientific training requires official pretrained weights")
            self.pretrained_transfer = experiment.transfer_report(model, weights)
            return model

    if timing:
        class TrainingOnlyTimingTrainer(FixedEpochTrainer):
            def validate(self):
                # Ultralytics validates the final epoch even with val=False.
                # This non-scientific sentinel skips the validator entirely.
                return {}, 0.0

        return TrainingOnlyTimingTrainer
    return FixedEpochTrainer


def fit(c, fold, model_id, folder, *, timing=False):
    config = c
    import torch
    from ultralytics import YOLO
    from uavdamage.experiments.yolo.run_yolov8_uav_phase9_baseline import RuntimeMonitor, normalized_results

    args = experiment.training_arguments(config, fold, model_id, folder, timing=timing)
    torch.set_num_threads(config["training"]["threads"])
    model = YOLO(str(experiment.verified_weight(config, model_id)), task="segment")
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
    model.train(trainer=trainer_class(timing=timing), **args)
    elapsed = time.perf_counter() - started
    trainer = model.trainer
    run_dir = folder / "training" / model_id
    experiment.require(trainer.save_dir.resolve() == run_dir.resolve(), "Unexpected output folder")
    result = {
        "training_seconds": elapsed,
        "peak_rss_bytes": monitor.peak_rss_bytes,
        "optimizer": type(trainer.optimizer).__name__,
        "resolved_arguments": vars(trainer.args),
        "native_transfer": trainer.pretrained_transfer,
    }
    experiment.require(result["optimizer"] == "AdamW", "Optimizer differs from matched reference")
    if timing:
        # No result CSV, validation accuracy or checkpoint scores are consumed.
        result.update(
            status="TIMING_ONLY_QUALITY_METRICS_PROHIBITED",
            projected_30_epoch_training_seconds=elapsed * 30,
            excludes_validation_and_final_inference=True,
            quality_metrics_read=False,
        )
        return result
    history = normalized_results(run_dir / "results.csv", 30)
    checkpoints = [run_dir / "weights" / f"epoch{i}.pt" for i in range(30)]
    experiment.require(
        len(history) == 30 and all(p.is_file() for p in checkpoints), "Incomplete 30-epoch training"
    )
    experiment.write_json(folder / "training_summary.json", result)
    # Losses are diagnostic; the epoch is never chosen using the held-out source.
    from uavdamage.experiments.yolo.run_yolov8_uav_phase9_baseline import create_training_curves

    create_training_curves(history, folder / "loss_curves.png", f"{model_id}/{fold['info']['fold_id']}")
    checkpoint = checkpoints[-1]
    return result, YOLO(str(checkpoint), task="segment")


def timing(c, model_id):
    config = c
    experiment.authorization(config, model_id, "timing")
    experiment.technical_receipt_check(config, model_id)
    folder = experiment.OUT / "timing" / model_id
    experiment.require(not folder.exists(), "Timing already attempted; no automatic retry")
    folds, _, _, _ = experiment.common.data_and_targets(config, assets=True)
    folder.mkdir(parents=True)
    try:
        result = fit(config, folds[0], model_id, folder, timing=True)
    except BaseException:
        state = experiment.read_json(experiment.STATE)
        state["native_instance_screen_seed17"].update(
            status="TIMING_PARTIAL_REQUIRES_REVIEW",
            authorized_action=None,
            authorized_model=None,
            authorized_new_runs=0,
        )
        experiment.write_json(experiment.STATE, state)
        raise
    result.update(
        config_sha256=experiment.sha256(experiment.CONFIG), sources=experiment.source_pins(), model_id=model_id
    )
    experiment.write_json(folder / "timing.json", result)
    state = experiment.read_json(experiment.STATE)
    state["native_instance_screen_seed17"].update(
        authorized_action=None, authorized_model=None, authorized_new_runs=0
    )
    experiment.write_json(experiment.STATE, state)
    logger.info("Timing complete. Review the projection before authorizing the five training runs.")


def scientific_run(c, model_id):
    config = c
    folder = experiment.OUT / "models" / model_id
    if (folder / "complete.json").is_file():
        experiment.verify_result(config, model_id)
        logger.info("Completed result verified. Training and inference will not repeat.")
        return
    gate = experiment.authorization(config, model_id, "run")
    experiment.require(
        gate.get("authorized_new_runs") == 5, "Exactly five folds require explicit authorization"
    )
    experiment.technical_receipt_check(config, model_id)
    receipt = experiment.read_json(experiment.OUT / "timing" / model_id / "timing.json")
    experiment.require(
        receipt["config_sha256"] == experiment.sha256(experiment.CONFIG)
        and receipt["sources"] == experiment.source_pins(),
        "Timing absent or stale",
    )
    experiment.require(not folder.exists(), "Partial result exists; no automatic retry/resume")
    folds, targets, audit, _ = experiment.common.data_and_targets(config, assets=True)
    progress(model_id, "STARTED", planned_trainings=5, epochs=150)
    folder.mkdir(parents=True)
    records, training = [], []
    try:
        for fold in folds:
            target = folder / fold["info"]["fold_id"]
            target.mkdir()
            info, model = fit(config, fold, model_id, target)
            training.append(info)
            records.extend(
                experiment.evaluate_yolo(
                    config, model, fold["val"], fold, targets, target, audit["representative_sample_ids"], model_id
                )
            )
            del model
        experiment.common.validate_records(records, folds[0]["rows"])
        experiment.write_json(folder / "predictions.json", records)
        experiment.write_json(folder / "metrics.json", experiment.common.grouped_metrics(records, config))
        experiment.write_json(
            folder / "runtime.json",
            {"folds": training, "total_training_seconds": sum(r["training_seconds"] for r in training)},
        )
        artifacts = {p.relative_to(folder).as_posix(): experiment.sha256(p) for p in folder.rglob("*") if p.is_file()}
        experiment.write_json(
            folder / "complete.json",
            {
                "config_sha256": experiment.sha256(experiment.CONFIG),
                "sources": experiment.source_pins(),
                "artifacts": artifacts,
                "fixed_epoch": 30,
                "seed": 17,
            },
        )
        experiment.verify_result(config, model_id)
        progress(model_id, "COMPLETED", trainings=5, evaluations=5, epochs=150)
    except BaseException:
        progress(model_id, "PARTIAL_REQUIRES_REVIEW")
        raise
    logger.info(
        f"COMPLETE: {model_id}. {experiment.comparison(config)}\nReview the result before starting another "
        f"model or seed."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare native segmentation and damage models locally")
    parser.add_argument("action", choices=["prepare", "verify", "check-weights", "timing", "run", "compare"])
    parser.add_argument("model", choices=experiment.MODELS, nargs="?")
    args = parser.parse_args(argv)
    experiment_config = experiment.load_config()
    experiment.shared.metrics.branch_check()
    experiment.environment_check(experiment_config)
    if args.action == "prepare":
        with exclusive_lock():
            audit = experiment.prepare(experiment_config)
        logger.info(
            f"READY: 3,242 buildings / 5 folds. Laura: {audit['final_event_asset_reads']} reads. New training runs: 0."
        )
        return
    experiment.registration_check(experiment_config)
    if args.action == "verify":
        logger.info("Preparation and all fingerprints verified. No model was run.")
        return
    with exclusive_lock(), offline_execution():
        if args.action == "compare":
            logger.info(experiment.comparison(experiment_config))
            return
        experiment.require(args.model is not None, "Specify a model")
        if args.action == "check-weights":
            experiment.authorization(experiment_config, args.model, "check-weights")
            logger.info(experiment.check_weights(experiment_config, args.model))
        elif args.action == "timing":
            timing(experiment_config, args.model)
        else:
            scientific_run(experiment_config, args.model)


def terminate(_signum, _frame):
    raise KeyboardInterrupt("Interrupted; keep partial artifacts for review")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        logger.error(f"STOPPED: {exc}", extra={"stderr": True})
        sys.exit(130 if isinstance(exc, KeyboardInterrupt) else 1)
