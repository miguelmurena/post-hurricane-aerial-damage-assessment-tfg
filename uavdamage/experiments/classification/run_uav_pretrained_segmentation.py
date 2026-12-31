"""Individual manual segmentation+damage launches with explicit external consent."""
from __future__ import annotations

import argparse
import signal
import sys
import time
from contextlib import contextmanager

from uavdamage._logging import get_logger
from uavdamage.experiments.classification import run_uav_pretrained_model_screen as infrastructure
from uavdamage.experiments.classification import uav_pretrained_model_screen as model_screen
from uavdamage.experiments.classification import uav_pretrained_segmentation as experiment

logger = get_logger(__name__)

shared = model_screen  # Historical module alias.


@contextmanager
def execution_workspace():
    # Reuse the audited installer/downloader without changing any legacy file,
    # config or cache. Constants are redirected only in this Python process.
    previous_output, previous_config = model_screen.OUT, model_screen.CONFIG
    model_screen.OUT, model_screen.CONFIG = experiment.OUT, experiment.CONFIG
    try:
        yield
    finally:
        model_screen.OUT, model_screen.CONFIG = previous_output, previous_config


def progress(model_id, status, **details):
    value = {
        "model_id": model_id,
        "status": status,
        "updated_on": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **details,
    }
    experiment.write_json(experiment.OUT / "status.json", value)
    state = experiment.read_json(experiment.STATE)
    block = state["pretrained_segmentation_seed17"]
    block.setdefault("model_progress", {})[model_id] = value
    if status == "STARTED":
        block.setdefault("consumed_manual_models", []).append(model_id)
        block["status"] = "RUNNING_MANUAL"
        state["current_candidate"].update(status="RUNNING_MANUAL", current_run=model_id)
    block["completed_models"] = [
        k for k in experiment.MODELS if block["model_progress"].get(k, {}).get("status") == "COMPLETED"
    ]
    block["completed_new_runs"] = 5 * len(block["completed_models"])
    if status == "STOPPED_PARTIAL":
        block["status"] = "PARTIAL_REQUIRES_REVIEW"
        state["status"] = "PRETRAINED_SEGMENTATION_PARTIAL_REQUIRES_REVIEW"
        state["current_review_gate"].update(
            training_authorized=False,
            new_inference_authorized=False,
            required_action="Review partial run before any retry, resume or next model.",
        )
    elif len(block["completed_models"]) == 3:
        block["status"] = "COMPLETED_REVIEW_PENDING"
        state["status"] = "PRETRAINED_SEGMENTATION_COMPLETED_REVIEW_PENDING"
        state["current_candidate"].update(status="COMPLETED_REVIEW_PENDING", current_run=None)
        state["current_review_gate"].update(
            training_authorized=False,
            new_inference_authorized=False,
            authorized_new_runs=0,
            authorized_blocks=[],
            required_action="Review same-endpoint results; further seeds/methods require separate authorization.",
        )
    elif status == "COMPLETED":
        block["status"] = "PREPARED_REMAINING_MANUAL_MODELS"
        state["current_candidate"].update(status="PREPARED_REMAINING_MANUAL_MODELS", current_run=None)
    experiment.write_json(experiment.STATE, state)


def assert_new_launch_allowed(c, model_id):
    config = c
    experiment.require(model_id in config["authorization"]["manual_models"], "Model outside manual scope")
    block = experiment.read_json(experiment.STATE)["pretrained_segmentation_seed17"]
    experiment.require(
        block["status"] != "PARTIAL_REQUIRES_REVIEW",
        "A partial experiment exists. Review the error before continuing, repeating or resuming.",
    )
    experiment.require(
        model_id not in block.get("consumed_manual_models", []), "This manual model scope was already consumed"
    )
    experiment.require(
        not (experiment.OUT / "models" / model_id).exists(), "Partial experiment; do not overwrite/retry"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare three segmentation and damage systems with YOLOv8n-seg."
    )
    parser.add_argument("action", choices=["prepare", "setup", *experiment.MODELS, "compare"])
    args = parser.parse_args(argv)
    experiment_config = experiment.load_config()
    model_screen.metrics.branch_check()
    model_screen.environment_check(experiment_config)
    if args.action == "prepare":
        folds, targets, audit, target_pins = experiment.data_and_targets(experiment_config, assets=True)
        yolo_records, reference_pins = experiment.historical_yolo(
            experiment_config, folds, verify_checkpoints=True
        )
        with execution_workspace():
            model_screen.make_visual_audit(experiment_config, folds, audit)
        experiment.write_json(experiment.OUT / "preparation_audit.json", audit)
        experiment.write_json(
            experiment.OUT / "preparation_reference_pins.json", {**target_pins, **reference_pins}
        )
        experiment.write_json(
            experiment.OUT / "historical_yolo_recomputed.json",
            experiment.grouped_metrics(yolo_records, experiment_config),
        )
        experiment.save_target_audit(experiment_config, folds, targets, audit)
        logger.info(f"Offline preparation: {len(targets)} exact masks. YOLO recomputed without new training.")
        return
    experiment.registration_check(experiment_config)
    with execution_workspace(), infrastructure.exclusive_lock():
        if args.action == "compare":
            report = experiment.comparison(experiment_config)
            logger.info(f"Comparison report: {report}")
            return
        infrastructure.vendor_path()
        if args.action == "setup":
            infrastructure.setup(experiment_config)
            for model_id in experiment.MODELS:
                encoder = model_screen.build_encoder(experiment_config, model_id, synthetic=True)
                maps = experiment.spatial_features(encoder, model_id, __import__("torch").zeros(2, 3, 160, 160))
                logger.info(f"{model_id}: spatial maps {tuple(maps.shape)}, segmentation: OK")
                del encoder
            return
        model_id = args.action
        infrastructure.verify_vendor(experiment_config)
        folder = experiment.OUT / "models" / model_id
        if (folder / "complete.json").exists():
            experiment.verify_candidate(experiment_config, model_id)
            logger.info("Completed result verified. Training and extraction will not repeat.")
        else:
            assert_new_launch_allowed(experiment_config, model_id)
            experiment.data_and_targets(experiment_config, assets=True)
            weights = infrastructure.acquire_weight(experiment_config, model_id)
            logs = experiment.OUT / "logs"
            logs.mkdir(exist_ok=True)
            with (logs / f"{model_id}_{time.strftime('%Y%m%d_%H%M%S')}.log").open("a") as log:
                previous_out, previous_err = sys.stdout, sys.stderr
                sys.stdout, sys.stderr = (
                    infrastructure.Tee(previous_out, log),
                    infrastructure.Tee(previous_err, log),
                )
                try:
                    experiment.run_candidate(
                        experiment_config,
                        model_id,
                        weights,
                        lambda status, **details: progress(model_id, status, **details),
                    )
                finally:
                    sys.stdout, sys.stderr = previous_out, previous_err
        report = experiment.comparison(experiment_config)
        logger.info(
            f"COMPLETE: {model_id}, 5/5 segmentation and damage models, epoch 30.\nReport: {report}\n"
            "Run the next command only after verifying that this one succeeded."
        )


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, infrastructure.terminate)
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        logger.error(
            f"\nSTOPPED: {exc}\nKeep the files. Review any partial experiment before continuing.",
            extra={"stderr": True},
        )
        sys.exit(130 if isinstance(exc, KeyboardInterrupt) else 1)
