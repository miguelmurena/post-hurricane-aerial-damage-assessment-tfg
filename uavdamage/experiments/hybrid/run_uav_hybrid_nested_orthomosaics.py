"""Manual, local-only nested comparison; one launch, no automatic retry."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import sys
import time
from zoneinfo import ZoneInfo

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.hybrid import uav_hybrid_nested_orthomosaics as experiment
from uavdamage.experiments.hybrid.run_uav_hybrid_single import offline_execution

logger = get_logger(__name__)


def now():
    return datetime.now(ZoneInfo("Europe/Madrid")).isoformat()


@contextmanager
def exclusive_lock():
    experiment.OUT.mkdir(parents=True, exist_ok=True)
    with (experiment.OUT / "execution.lock").open("a+") as handle:
        try:
            _platform.lock_exclusive(handle)
        except BlockingIOError:
            raise RuntimeError("A comparison is running. Wait for it to finish.") from None
        yield


def state_gate(c, *, running=False):
    config = c
    state = experiment.read_json(experiment.STATE)
    gate = state.get("hybrid_nested_orthomosaics_seed17", {})
    experiment.require(
        state["current_candidate"]["candidate_id"] == config["experiment_id"]
        and gate.get("preparation_authorized") is True,
        "This is not the current prepared experiment.",
    )
    experiment.require(
        gate.get("assistant_scientific_execution_authorized") is False
        and gate.get("final_event_access_authorized") is False,
        "Manual/final-event scope changed",
    )
    experiment.require(
        gate.get("config_sha256") == experiment.sha256(experiment.CONFIG), "Registered launch config changed"
    )
    experiment.require(
        gate.get("status") == ("RUNNING_MANUAL" if running else "PREPARED_NOT_STARTED"),
        "Partial results or an existing launch found. Keep the files for review.",
    )
    if not running:
        experiment.require(gate.get("manual_launch_available") is True, "Manual launch already consumed")
    return state


def progress(status, **details):
    state = experiment.read_json(experiment.STATE)
    gate = state["hybrid_nested_orthomosaics_seed17"]
    gate.update(status=status, updated_on=now(), manual_launch_available=False)
    gate.setdefault("progress", []).append({"status": status, "updated_on": now(), **details})
    state["status"] = "HYBRID_NESTED_" + status
    state["current_candidate"]["status"] = state["current_review_gate"]["status"] = status
    next_action = (
        "Review saved five-source results; no additional seed/model/refit is authorized."
        if status == "COMPLETED_REVIEW_PENDING"
        else "Review partial outputs/error; no automatic retry/resume."
        if status == "PARTIAL_REQUIRES_REVIEW"
        else "Continue only this manually launched five-fold comparison; stop on any error."
    )
    gate["next_action"] = state["current_review_gate"]["required_action"] = next_action
    experiment.write_json(experiment.STATE, state)
    experiment.write_json(experiment.OUT / "status.json", {"status": status, "updated_on": now(), **details})
    for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
        path = experiment.STATE.parent / name
        path.write_text(
            f"## Nested five-source comparison — {now()}\n\n{status}: {details}\n{next_action} Scientific "
            f"decision PENDING; Laura sealed.\n\n"
            + path.read_text()
        )


def preflight(c, folds):
    config = c
    state_gate(config)
    experiment.space_check(config)
    experiment.require(
        not (experiment.OUT / "launch_all.json").exists() and not (experiment.OUT / "logs/all.log").exists(),
        "Previous launch preserved; no repeat/resume",
    )
    for f in folds:
        folder = experiment.OUT / "folds" / f["info"]["fold_id"]
        experiment.require(
            set(p.name for p in folder.iterdir()) == {"population.json"},
            "A fold has partial/complete files; no overwrite",
        )


def run_all(c, folds, targets):
    config = c
    preflight(config, folds)
    experiment.write_json(
        experiment.OUT / "launch_all.json",
        {
            "launched_on": now(),
            "config_sha256": experiment.sha256(experiment.CONFIG),
            "method": "MANUAL_COMMAND_NO_CONFIRMATION",
            "scope": config["planned_budget"],
            "assistant_execution": False,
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
            progress("RUNNING_MANUAL", planned_trainings=15, maximum_epochs=450)
            logger.info(
                "Five orthomosaics: new YOLO → MobileNet → DINO. INNER selection and OUTER evaluation at "
                "the end of each fold. Stop after five epochs without improvement, up to 30. No "
                "downloads.",
                extra={"flush": True},
            )

            def guard():
                state_gate(config, running=True)

            def update(fold, model, stage):
                progress("RUNNING_MANUAL", fold=fold, model=model, stage=stage)

            for f in folds:
                guard()
                experiment.registration_check(config)
                experiment.run_fold(config, f, targets, guard, update)
            report = experiment.comparison(config, folds, targets)
            experiment.write_json(
                experiment.OUT / "batch_complete.json",
                {
                    "completed_on": now(),
                    "config_sha256": experiment.sha256(experiment.CONFIG),
                    "wall_seconds": time.perf_counter() - started,
                    "trainings": 15,
                    "report": str(report),
                    "fold_receipts": {
                        f["info"]["fold_id"]: experiment.sha256(
                            experiment.OUT / "folds" / f["info"]["fold_id"] / "complete.json"
                        )
                        for f in folds
                    },
                    "comparison_sha256": experiment.sha256(experiment.OUT / "comparison.json"),
                    "scientific_decision": "PENDING",
                },
            )
            progress(
                "COMPLETED_REVIEW_PENDING",
                report=str(report),
                trainings=15,
                wall_seconds=time.perf_counter() - started,
            )
            logger.info(
                f"COMPLETE: 3,242 buildings, five orthomosaics, three systems. Report: {report}",
                extra={"flush": True},
            )
        except BaseException as error:
            progress("PARTIAL_REQUIRES_REVIEW", error=f"{type(error).__name__}: {error}")
            logger.error(
                f"STOPPED: {error}. Keep the files and share the message. Do not run the command again.",
                extra={"flush": True},
            )
            raise
        finally:
            sys.stdout, sys.stderr = previous


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare five orthomosaics locally with overfitting controls")
    parser.add_argument("action", choices=("prepare", "verify", "all"))
    action = parser.parse_args(argv).action
    experiment_config = experiment.load_config()
    experiment.ft.classifier.branch_check()
    with exclusive_lock(), offline_execution():
        experiment.environment_check(experiment_config)
        if action == "prepare":
            experiment.prepare(experiment_config)
            logger.info("READY: five folds, 3,242 buildings. No training, inference or Laura reads.")
            return
        folds, targets = experiment.registration_check(experiment_config)
        if action == "all":
            if (experiment.OUT / "batch_complete.json").exists():
                receipt = experiment.read_json(experiment.OUT / "batch_complete.json")
                experiment.require(
                    receipt["config_sha256"] == experiment.sha256(experiment.CONFIG),
                    "Completed batch config changed",
                )
                for f in folds:
                    experiment.require(
                        receipt["fold_receipts"][f["info"]["fold_id"]]
                        == experiment.sha256(experiment.OUT / "folds" / f["info"]["fold_id"] / "complete.json"),
                        "Completed receipt changed",
                    )
                experiment.comparison(experiment_config, folds, targets)
                logger.info("ALREADY COMPLETE: results verified. Training and inference will not repeat.")
            else:
                run_all(experiment_config, folds, targets)
        else:
            complete = [
                f for f in folds if (experiment.OUT / "folds" / f["info"]["fold_id"] / "complete.json").exists()
            ]
            for f in complete:
                experiment.verify_fold(experiment_config, f, targets)
            logger.info(f"VERIFIED: setup and {len(complete)}/5 folds complete. No new training or inference.")


if __name__ == "__main__":
    main()
