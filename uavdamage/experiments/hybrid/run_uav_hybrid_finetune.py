"""Direct manual full-training commands, with immutable and partial-stage guards."""
from __future__ import annotations

import argparse
from datetime import datetime
import signal
import sys
import time
from zoneinfo import ZoneInfo

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.hybrid import uav_hybrid_finetune as experiment
from uavdamage.experiments.hybrid.run_uav_hybrid_single import offline_execution

logger = get_logger(__name__)

STAGES = ("segment", "mobilenet", "dinov3")


def now():
    return datetime.now(ZoneInfo("Europe/Madrid")).isoformat()


def state_gate(c, action, *, running=False):
    config = c
    state = experiment.read_json(experiment.STATE)
    gate = state.get("hybrid_finetune_seed17", {})
    experiment.require(
        state["current_candidate"]["candidate_id"] == config["experiment_id"]
        and gate.get("preparation_authorized") is True,
        "This is not the current prepared block.",
    )
    experiment.require(
        gate.get("assistant_scientific_execution_authorized") is False
        and gate.get("final_event_access_authorized") is False,
        "Manual/final-event guard changed",
    )
    experiment.require(
        gate.get("status") != "PARTIAL_REQUIRES_REVIEW", "A partial stage exists. Keep the files for review."
    )
    policy = gate.get("launch_policy", {})
    experiment.require(
        policy.get("mode") == "MANUAL_COMMAND_NO_CONFIRMATION"
        and policy.get("confirmation_required") is False
        and policy.get("config_sha256") == experiment.sha256(experiment.CONFIG),
        "Direct-command preference changed",
    )
    if not running:
        experiment.require(
            gate.get("status") != "RUNNING_MANUAL" and action not in gate.get("consumed_stages", []),
            "Stage running/consumed; do not repeat",
        )
        experiment.require(
            not (experiment.OUT / f"launch_{action}.json").exists(),
            "Previous launch receipt preserved; review before repetition",
        )
    return state


def progress(action, status, **details):
    state = experiment.read_json(experiment.STATE)
    gate = state["hybrid_finetune_seed17"]
    consumed = gate.setdefault("consumed_stages", [])
    if action not in consumed:
        consumed.append(action)
    gate.setdefault("progress", {})[action] = {"status": status, "updated_on": now(), **details}
    gate["status"] = (
        "PARTIAL_REQUIRES_REVIEW"
        if status == "PARTIAL_REQUIRES_REVIEW"
        else "RUNNING_MANUAL"
        if status == "RUNNING"
        else "PREPARED_REMAINING_STAGES"
    )
    if all(
        gate.get("progress", {}).get(v, {}).get("status") == "COMPLETED"
        for v in ("segment", "mobilenet", "dinov3")
    ):
        gate["status"] = "COMPLETED_REVIEW_PENDING"
    state["status"] = "HYBRID_FINETUNE_" + gate["status"]
    state["current_candidate"]["status"] = state["current_review_gate"]["status"] = gate["status"]
    batch_running = gate.get("batch_progress", {}).get("status") == "RUNNING"
    gate["next_action"] = (
        "Review partial stage; no automatic retry/resume."
        if status == "PARTIAL_REQUIRES_REVIEW"
        else "Review the complete batch; no automatic extra experiment."
        if gate["status"] == "COMPLETED_REVIEW_PENDING"
        else "Continue the explicitly authorized segment → mobilenet → dinov3 batch after saved-result checks."
        if batch_running
        else "Review the completed result before the next named manual stage; no extra confirmation word."
    )
    state["current_review_gate"]["required_action"] = gate["next_action"]
    experiment.write_json(experiment.STATE, state)
    experiment.write_json(
        experiment.OUT / "status.json", {"action": action, "status": status, "updated_on": now(), **details}
    )
    for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
        p = experiment.STATE.parent / name
        continuation = (
            "Only the explicitly authorized batch may continue to its next named stage."
            if batch_running
            else "No automatic next model."
        )
        p.write_text(
            f"## Full-training hybrid progress — {now()}\n\nStage {action}: {status}. {details}\nDecision "
            f"PENDING; {continuation} See hybrid_finetune_seed17.\n\n"
            + p.read_text()
        )


def complete_action(c, action, folds):
    if action == "segment":
        return (experiment.OUT / "segmentation_complete.json").exists()
    return all((experiment.OUT / "models" / action / f["info"]["fold_id"] / "complete.json").exists() for f in folds)


def preflight_action(c, action, folds, targets, *, future_masks=False):
    config = c
    state_gate(config, action)
    experiment.require(
        not (experiment.OUT / "logs" / f"{action}.log").exists(),
        "Existing registration. Keep the files for review.",
    )
    if action != "segment":
        if not future_masks:
            experiment.require(
                (experiment.OUT / "segmentation_complete.json").exists(),
                "Run the segment stage first. YOLO does not start automatically.",
            )
            experiment.verify_all_caches(config, folds, targets)
        experiment.require(
            not (experiment.OUT / "models" / action).exists(),
            "Partial directory found. Do not overwrite or resume.",
        )
    else:
        for fold in folds:
            spec = next(v for v in config['folds'] if v['fold_id'] == fold['info']['fold_id'])
            experiment.require(
                spec.get('reuse_cache') or not (experiment.cache_root(config, fold) / 'segmentation').exists(),
                "The masks are partial. Keep the files for review.",
            )
    experiment.space_check(config, None if action == "segment" else action, len(folds))


def execute_action(c, action, folds, targets, *, batch=False):
    config = c
    if action == "verify" or complete_action(config, action, folds):
        if (experiment.OUT / "segmentation_complete.json").exists():
            experiment.verify_all_caches(config, folds, targets)
        report = experiment.comparison(config, folds, targets)
        logger.info(
            f"OFFLINE REVIEW: no model run. Completed stages will not repeat. Report: {report}", extra={"flush": True}
        )
        return report
    preflight_action(config, action, folds, targets)
    authorization = batch_gate(config) if batch else None
    experiment.write_json(
        experiment.OUT / f"launch_{action}.json",
        {
            "action": action,
            "launched_on": now(),
            "authorization_method": "MANUAL_BATCH_NO_CONFIRMATION"
            if batch
            else "MANUAL_COMMAND_NO_CONFIRMATION",
            "authorization_evidence": authorization["evidence"] if batch else config["authorization"]["evidence"],
            "no_confirmation_evidence": "haz que no tenga que escribir ninguna autorizacion",
            "config_sha256": experiment.sha256(experiment.CONFIG),
            "folds": len(folds),
            "assistant_execution": False,
        },
    )
    logger.info(
        f"Direct start: {action}. Sources: {len(folds)}. All classifier layers are fine-tuned for 30 epochs per "
        f"source, seed 17. No YOLO training, download, installation or Laura access.",
        extra={"flush": True},
    )
    logs = experiment.OUT / "logs"
    logs.mkdir(exist_ok=True)
    from uavdamage.experiments.classification.run_uav_pretrained_model_screen import Tee

    with (logs / f"{action}.log").open("x") as log:
        previous = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
        try:
            progress(action, "RUNNING")
            if action == "segment":
                experiment.segment(config, folds, targets, progress)
            else:
                experiment.train_model(
                    config, action, folds, targets, lambda: state_gate(config, action, running=True), progress
                )
            report = experiment.comparison(config, folds, targets)
            progress(action, "COMPLETED")
        except BaseException as exc:
            log.write(f"\nSTOPPED: {type(exc).__name__}: {exc}\n")
            log.flush()
            progress(action, "PARTIAL_REQUIRES_REVIEW")
            raise
        finally:
            sys.stdout, sys.stderr = previous
    logger.info(f"COMPLETE: {action}. Report: {report}", extra={"flush": True})
    logger.info(
        "Continuing the batch after verifying saved results."
        if batch
        else "Review the result before starting another stage.",
        extra={"flush": True},
    )
    return report


def batch_gate(c):
    config = c
    state = experiment.read_json(experiment.STATE)
    gate = state.get("hybrid_finetune_seed17", {})
    experiment.require(
        state["current_candidate"]["candidate_id"] == config["experiment_id"]
        and gate.get("preparation_authorized") is True,
        "This is not the current prepared block.",
    )
    experiment.require(
        gate.get("status") != "PARTIAL_REQUIRES_REVIEW", "A partial stage exists. Keep the files for review."
    )
    experiment.require(
        gate.get("assistant_scientific_execution_authorized") is False
        and gate.get("final_event_access_authorized") is False,
        "Manual/final-event guard changed",
    )
    authorization = gate.get("batch_authorization", {})
    experiment.require(
        authorization.get("authorized") is True
        and authorization.get("stages") == list(STAGES)
        and authorization.get("config_sha256") == experiment.sha256(experiment.CONFIG)
        and authorization.get("confirmation_required") is False
        and authorization.get("stop_on_error") is True,
        "The overnight batch does not match the authorized sequence.",
    )
    return authorization


def batch_progress(status, **details):
    state = experiment.read_json(experiment.STATE)
    gate = state["hybrid_finetune_seed17"]
    gate["batch_progress"] = {"status": status, "updated_on": now(), **details}
    gate["next_action"] = (
        "Review failed/partial batch; no automatic retry/resume."
        if status == "PARTIAL_REQUIRES_REVIEW"
        else "Review all saved results; no further experiment."
        if status == "COMPLETED"
        else "Continue only the explicitly authorized three-stage sequence."
    )
    if status == "PARTIAL_REQUIRES_REVIEW":
        gate["status"] = "PARTIAL_REQUIRES_REVIEW"
        state["status"] = "HYBRID_FINETUNE_PARTIAL_REQUIRES_REVIEW"
        state["current_candidate"]["status"] = state["current_review_gate"]["status"] = gate["status"]
    state["current_review_gate"]["required_action"] = gate["next_action"]
    experiment.write_json(experiment.STATE, state)
    experiment.write_json(experiment.OUT / "batch_status.json", gate["batch_progress"])
    for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
        p = experiment.STATE.parent / name
        p.write_text(
            f"## Authorized overnight batch — {now()}\n\nBatch: {status}. {details}\nDecision PENDING. "
            f"{gate['next_action']}\n\n"
            + p.read_text()
        )


def execute_all(c, folds, targets):
    config = c
    authorization = batch_gate(config)
    pending = [stage for stage in STAGES if not complete_action(config, stage, folds)]
    if not pending:
        report = execute_action(config, "verify", folds, targets)
        logger.info(f"BATCH ALREADY COMPLETE: offline review only. Report: {report}", extra={"flush": True})
        return
    experiment.require(
        not (experiment.OUT / "launch_all.json").exists(),
        "Previous batch incomplete. No automatic retry or resume.",
    )
    experiment.require(
        not (experiment.OUT / "logs/all.log").exists(),
        "Previous batch registration found. Keep the files for review.",
    )
    for stage in pending:
        preflight_action(config, stage, folds, targets, future_masks=(stage != "segment" and "segment" in pending))
    # Validate already complete stages before beginning any new work.
    for stage in STAGES:
        if stage not in pending:
            execute_action(config, stage, folds, targets)
    experiment.write_json(
        experiment.OUT / "launch_all.json",
        {
            "action": "all",
            "launched_on": now(),
            "authorization_method": "MANUAL_BATCH_NO_CONFIRMATION",
            "authorization_evidence": authorization["evidence"],
            "config_sha256": experiment.sha256(experiment.CONFIG),
            "stages": list(STAGES),
            "pending_stages": pending,
            "folds": len(folds),
            "assistant_execution": False,
        },
    )
    logs = experiment.OUT / "logs"
    logs.mkdir(exist_ok=True)
    from uavdamage.experiments.classification.run_uav_pretrained_model_screen import Tee

    started = time.perf_counter()
    with (logs / "all.log").open("x") as log:
        previous = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
        try:
            batch_progress("RUNNING", stages=list(STAGES))
            logger.info(
                "OVERNIGHT BATCH: masks → full MobileNet → full DINOv3. No prompts. Stops on any error.",
                extra={"flush": True},
            )
            for stage in pending:
                experiment.registration_check(config)
                execute_action(config, stage, folds, targets, batch=True)
            experiment.require(
                all(complete_action(config, stage, folds) for stage in STAGES),
                "The batch did not complete every stage.",
            )
            # Each stage reconstructs its saved results before its completion.
            receipts = {"segmentation": experiment.sha256(experiment.OUT / "segmentation_complete.json")}
            for model in experiment.MODELS:
                for fold in folds:
                    fid = fold["info"]["fold_id"]
                    receipts[f"{model}/{fid}"] = experiment.sha256(
                        experiment.OUT / "models" / model / fid / "complete.json"
                    )
            elapsed = time.perf_counter() - started
            experiment.write_json(
                experiment.OUT / "batch_complete.json",
                {
                    "config_sha256": experiment.sha256(experiment.CONFIG),
                    "completed_on": now(),
                    "stages": list(STAGES),
                    "wall_seconds": elapsed,
                    "completion_receipts": receipts,
                    "scientific_decision": "PENDING",
                    "report": str(experiment.OUT / "resultado_es.md"),
                },
            )
            batch_progress("COMPLETED", wall_seconds=elapsed)
            logger.info(
                f"COMPLETE: all. All three stages finished. Report: {experiment.OUT / 'resultado_es.md'}",
                extra={"flush": True},
            )
        except BaseException as exc:
            log.write(f"\nBATCH STOPPED: {type(exc).__name__}: {exc}\n")
            log.flush()
            batch_progress(
                "PARTIAL_REQUIRES_REVIEW", error=str(exc), wall_seconds=time.perf_counter() - started
            )
            raise
        finally:
            sys.stdout, sys.stderr = previous


def main(argv=None):
    parser = argparse.ArgumentParser(description="YOLO → MobileNet/DINOv3 with full fine-tuning, seed 17, 30 epochs.")
    parser.add_argument("action", choices=["prepare", "segment", "mobilenet", "dinov3", "verify", "all"])
    action = parser.parse_args(argv).action
    experiment_config = experiment.load_config()
    experiment.classifier.branch_check()
    experiment.OUT.mkdir(parents=True, exist_ok=True)
    with (experiment.OUT / "execution.lock").open("a+") as lock, offline_execution():
        try: _platform.lock_exclusive(lock)
        except BlockingIOError: raise RuntimeError("A hybrid stage is already running.") from None
        if action == "prepare": experiment.prepare(experiment_config); return
        experiment.registration_check(experiment_config)
        folds, targets, _, _ = experiment.data(experiment_config)
        if action == "all": execute_all(experiment_config, folds, targets)
        else: execute_action(experiment_config, action, folds, targets)


if __name__=="__main__":
    signal.signal(
        signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt("Interrupted. Keep the files."))
    )
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        logger.error(
            f"STOPPED: {exc}\nKeep the files. Do not repeat a partial stage without review.", extra={"stderr": True}
        )
        sys.exit(1)
