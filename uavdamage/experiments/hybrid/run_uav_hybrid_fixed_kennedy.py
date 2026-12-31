"""One manual historical 4+1 repeat; stop on errors, never resume automatically."""
from __future__ import annotations

import argparse
from datetime import datetime
import signal
import sys
import time
from zoneinfo import ZoneInfo

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.hybrid import uav_hybrid_fixed_kennedy as experiment
from uavdamage.experiments.hybrid.run_uav_hybrid_single import offline_execution

logger = get_logger(__name__)


def now():
    return datetime.now(ZoneInfo("Europe/Madrid")).isoformat()


def state_gate(c, *, running=False):
    config = c
    state = experiment.read_json(experiment.STATE)
    gate = state.get(experiment.NAMESPACE, {})
    experiment.require(
        state["current_candidate"]["candidate_id"] == config["experiment_id"]
        and gate.get("preparation_authorized") is True,
        "This is not the current prepared block.",
    )
    experiment.require(
        gate.get("assistant_scientific_execution_authorized") is False
        and gate.get("final_event_access_authorized") is False,
        "Manual/final-event scope changed",
    )
    experiment.require(
        gate.get("config_sha256") == experiment.sha256(experiment.CONFIG), "Launch configuration changed"
    )
    experiment.require(
        gate.get("status") == ("RUNNING_MANUAL" if running else "PREPARED_NOT_STARTED"),
        "Previous or partial launch found. Keep the files for review.",
    )
    if not running:
        experiment.require(gate.get("manual_launch_available") is True, "Manual launch consumed")
    return state


def progress(status, **details):
    state = experiment.read_json(experiment.STATE)
    gate = state[experiment.NAMESPACE]
    gate.update(status=status, updated_on=now(), manual_launch_available=False)
    gate.setdefault("progress", []).append({"status": status, "updated_on": now(), **details})
    next_action = (
        "Review saved fixed Kennedy results; no further seed/model/fold is authorized."
        if status == "COMPLETED_REVIEW_PENDING"
        else "Review partial outputs; no automatic retry/resume."
        if status == "PARTIAL_REQUIRES_REVIEW"
        else "Continue only this manual two-classifier fixed30 batch."
    )
    gate["next_action"] = next_action
    state["status"] = "HYBRID_FIXED_KENNEDY_" + status
    state["current_candidate"]["status"] = state["current_review_gate"]["status"] = status
    state["current_review_gate"]["required_action"] = next_action
    experiment.write_json(experiment.STATE, state)
    experiment.write_json(experiment.OUT / "status.json", {"status": status, "updated_on": now(), **details})
    for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
        path = experiment.STATE.parent / name
        path.write_text(
            f"## Fixed Kennedy 4+1 progress — {now()}\n\n{status}: {details}\n{next_action} Decision PENDING; "
            f"Laura sealed.\n\n"
            + path.read_text()
        )


def preflight(c, folds):
    config = c
    state_gate(config)
    experiment.require(not (experiment.OUT / "launch_all.json").exists()
                       and not (experiment.OUT / "logs/all.log").exists()
                       and not (experiment.OUT / "models").exists(), "Previous/partial files; no overwrite or resume")
    experiment.require(len(folds) == 1, "One fixed source only")
    with experiment.historical_runtime():
        for model in experiment.ft.MODELS:
            experiment.ft.space_check(config, model, 1)


def verify_completed(c, folds, targets):
    config = c
    receipt = experiment.read_json(experiment.OUT / "batch_complete.json")
    experiment.require(
        receipt["config_sha256"] == experiment.sha256(experiment.CONFIG), "Completed config changed"
    )
    fid = folds[0]["info"]["fold_id"]
    for model in experiment.ft.MODELS:
        path = experiment.OUT / "models" / model / fid / "complete.json"
        experiment.require(
            receipt["model_receipts"][model] == experiment.sha256(path), "Completed model receipt changed"
        )
    experiment.require(
        receipt["segmentation_receipt_sha256"]
        == experiment.sha256(experiment.OUT / "segmentation_complete.json"),
        "Shared segmentation receipt changed",
    )
    with experiment.historical_runtime(), experiment.no_model_execution():
        experiment.ft.verify_all_caches(config, folds, targets)
    return experiment.comparison(config, folds, targets)


def run_all(c, folds, targets):
    config = c
    preflight(config, folds)
    experiment.write_json(
        experiment.OUT / "launch_all.json",
        {
            "launched_on": now(),
            "config_sha256": experiment.sha256(experiment.CONFIG),
            "authorization_evidence": config["authorization"]["evidence"],
            "method": "MANUAL_COMMAND_NO_CONFIRMATION",
            "assistant_execution": False,
            "protocol": experiment.PROTOCOL,
        },
    )
    from uavdamage.experiments.classification.run_uav_pretrained_model_screen import Tee

    logs = experiment.OUT / "logs"
    logs.mkdir(exist_ok=True)
    started = time.perf_counter()
    with (logs / "all.log").open("x") as log:
        previous = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
        try:
            progress("RUNNING_MANUAL", stage="verify_shared_masks")
            logger.info(
                "Fixed 4+1: 2,254 training buildings and 988 Kennedy evaluation buildings. MobileNet → "
                "DINO, 30 epochs each, final epoch only. Reusing saved YOLO outputs and masks.",
                extra={"flush": True}            )
            fid = folds[0]["info"]["fold_id"]
            with experiment.historical_runtime(), experiment.no_model_execution():
                experiment.ft.segment(config, folds, targets, lambda *args, **kwargs: None)
            for model in experiment.ft.MODELS:
                state_gate(config, running=True)
                experiment.registration_check(config)
                progress("RUNNING_MANUAL", stage=model)
                with experiment.historical_runtime():
                    experiment.ft.run_fold(config, model, folds[0], targets, lambda: state_gate(config, running=True))
            report = experiment.comparison(config, folds, targets)
            experiment.write_json(
                experiment.OUT / "batch_complete.json",
                {
                    "completed_on": now(),
                    "config_sha256": experiment.sha256(experiment.CONFIG),
                    "model_receipts": {
                        m: experiment.sha256(experiment.OUT / "models" / m / fid / "complete.json")
                        for m in experiment.ft.MODELS
                    },
                    "segmentation_receipt_sha256": experiment.sha256(
                        experiment.OUT / "segmentation_complete.json"
                    ),
                    "new_classifier_trainings": 2,
                    "classifier_epochs": 60,
                    "new_yolo_training_or_inference": 0,
                    "wall_seconds": time.perf_counter() - started,
                    "report": str(report),
                    "scientific_decision": "PENDING",
                },
            )
            verify_completed(config, folds, targets)
            progress("COMPLETED_REVIEW_PENDING", report=str(report), wall_seconds=time.perf_counter() - started)
            logger.info(f"COMPLETE: 4+1 comparison. Report: {report}", extra={"flush": True})
        except BaseException as error:
            progress("PARTIAL_REQUIRES_REVIEW", error=f"{type(error).__name__}: {error}")
            logger.error(
                f"STOPPED: {error}. Keep the files and share the message. Do not repeat the command.",
                extra={"flush": True},
            )
            raise
        finally:
            sys.stdout, sys.stderr = previous


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train on four orthomosaics and evaluate on Kennedy at epoch 30")
    parser.add_argument("action", choices=("prepare", "verify", "all"))
    action = parser.parse_args(argv).action
    experiment_config = experiment.load_config()
    experiment.ft.classifier.branch_check()
    experiment.OUT.mkdir(parents=True, exist_ok=True)
    with (experiment.OUT / "execution.lock").open("a+") as lock, offline_execution():
        try:
            _platform.lock_exclusive(lock)
        except BlockingIOError:
            raise RuntimeError("The experiment is already running.") from None
        if action == "prepare":
            experiment.prepare(experiment_config)
            logger.info("READY: fixed 4+1. No training or inference. Previous results preserved.")
            return
        folds, targets, _ = experiment.registration_check(experiment_config)
        if (experiment.OUT / "batch_complete.json").exists():
            report = verify_completed(experiment_config, folds, targets)
            logger.info(f"ALREADY COMPLETE: offline review only. No retraining. Report: {report}")
        elif action == "all":
            run_all(experiment_config, folds, targets)
        else:
            logger.info("VERIFIED: 4+1 setup and historical masks. No models run.")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("Interrupted. Keep the files.")))
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        logger.error(f"STOPPED: {error}\nKeep the files for review.", extra={"stderr": True})
        sys.exit(1)
