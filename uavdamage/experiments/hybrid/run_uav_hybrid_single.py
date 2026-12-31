"""Named manual stages start directly; completed/partial results remain protected."""
from __future__ import annotations

import argparse
import signal
import sys
from contextlib import contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.hybrid import uav_hybrid_single as experiment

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
            raise RuntimeError("A hybrid stage is already running. Wait for it to finish.") from None
        yield


@contextmanager
def offline_execution():
    from unittest.mock import patch
    def denied(*args, **kwargs):
        raise RuntimeError("This experiment uses local files only. External access blocked.")
    with patch("requests.sessions.Session.request", denied), patch("urllib.request.urlopen", denied), \
            patch("socket.create_connection", denied):
        yield


def state_gate(c, action):
    config = c
    state = experiment.read_json(experiment.STATE)
    gate = state.get("hybrid_single_seed17", {})
    experiment.require(
        state["current_candidate"]["candidate_id"] == config["experiment_id"]
        and gate.get("preparation_authorized") is True,
        "This experiment is not the current prepared block.",
    )
    experiment.require(
        gate.get("final_event_access_authorized") is False
        and gate.get("assistant_scientific_execution_authorized") is False,
        "Manual/final-event guard changed",
    )
    experiment.require(
        gate.get("status") not in ("PARTIAL_REQUIRES_REVIEW", "RUNNING_MANUAL"),
        "A stage is partial or still running. Review it before continuing.",
    )
    experiment.require(
        action not in gate.get("consumed_stages", []), "This stage has already used its authorization."
    )
    experiment.require(
        not (experiment.OUT / action.replace("segment", "segmentation")).exists(),
        "Some files are partial. No overwrite or automatic resume.",
    )
    return state


def command_launch_policy(c, state):
    """Miguel's explicit preference supersedes the original typed-consent UI."""
    policy = state["hybrid_single_seed17"].get("launch_policy", {})
    experiment.require(policy.get("mode") == "MANUAL_COMMAND_NO_CONFIRMATION"
                       and policy.get("confirmation_required") is False
                       and policy.get("config_sha256") == experiment.sha256(experiment.CONFIG),
                       "Direct start does not apply to this prepared experiment.")
    return policy


def record_launch(c, action):
    config = c
    state = state_gate(config, action)
    policy = command_launch_policy(config, state)
    if action == "segment":
        description = ("The local YOLOv8n-seg checkpoint (epoch 30, seed 17) will predict exactly "
                       "3,242 development crops (2,254 TRAIN and 988 VALIDATION). No YOLO training. "
                       "Masks and proposals will be saved locally for both classifiers and checked "
                       "against the historical control. Runtime has not been measured yet.")
    else:
        description = (f"Features will be extracted with a frozen {config['models'][action]['display_name']} encoder, "
                       "from saved YOLO proposals. A single linear layer will be trained for "
                       "30 epochs with seed 17. Evaluation covers the same 988 buildings, including misses. "
                       "Runtime is unknown. The encoder stays frozen and the other classifier will not run.")
    logger.info(description + "\nThis command starts directly without further confirmation.\n"
          "No downloads, installations or image uploads. Hurricane Laura remains isolated.", extra={"flush": True})
    experiment.require(not (experiment.OUT / f"consent_{action}.json").exists(),
                       "An existing launch record will be kept for review before any retry.")
    experiment.write_json(experiment.OUT / f"consent_{action}.json", {
        "action": action, "authorization_method": "MANUAL_COMMAND_NO_CONFIRMATION",
        "authorization_evidence": policy["authorization_evidence"], "authorized_by": policy["authorized_by"],
        "authorized_on": policy["authorized_on"], "launched_on": now(),
        "config_sha256": experiment.sha256(experiment.CONFIG), "scope": description,
        "downloads": False, "installations": False, "final_event": False, "assistant_execution": False})


def reviewed_retry_check(c):
    """Only the separately reviewed second failure with no saved masks is eligible."""
    config = c
    state = experiment.read_json(experiment.STATE)
    gate = state["hybrid_single_seed17"]
    experiment.require(
        state["current_candidate"]["candidate_id"] == config["experiment_id"]
        and gate["status"] == "PARTIAL_REQUIRES_REVIEW"
        and gate.get("consumed_stages") == ["segment"],
        "The state does not match the reviewed path error.",
    )
    experiment.require(
        gate.get("final_event_access_authorized") is False
        and gate.get("assistant_scientific_execution_authorized") is False,
        "Scope guard changed",
    )
    review_path = experiment.OUT / "source_path_failure_review.json"
    experiment.require(
        gate.get("segmentation_retry_review_sha256") == experiment.sha256(review_path),
        "The review of this attempt does not match the local state.",
    )
    review = experiment.read_json(review_path)
    experiment.require(
        review["status"] == "FIX_VERIFIED_NO_SAVED_MASKS_PENDING_RETRY_CONSENT"
        and review["cause_id"] == "ULTRALYTICS_LIST_SOURCE_LOSES_PATHS"
        and review["saved_masks"] == review["scientific_training_epochs"] == 0
        and review["uav_inference_attempted"] is True
        and review["config_sha256"] == experiment.sha256(experiment.CONFIG),
        "The review for this specific failure is missing.",
    )
    experiment.require(
        review["registration_sha256"] == experiment.sha256(experiment.OUT / "registration.json"),
        "The registered fix changed after review.",
    )
    folder = experiment.OUT / "segmentation"
    experiment.require(
        folder.is_dir() and not list(folder.iterdir()),
        "Partial scientific results exist. This authorization does not allow reruns.",
    )
    experiment.require(
        not any((experiment.OUT / name).exists() for name in experiment.MODELS),
        "A classifier already exists. Review it before continuing.",
    )
    for name, digest in review["failure_artifacts"].items():
        experiment.require(
            experiment.sha256(experiment.OUT / name) == digest, "The failed attempt changed after review."
        )
    for name, digest in review["prior_attempt_artifacts"].items():
        experiment.require(
            experiment.sha256(experiment.OUT / name) == digest, "The history of the first attempt changed."
        )
    experiment.require(
        not (experiment.OUT / "failed_attempts/segment_source_path_failure_20261006").exists(),
        "Recovery authorization already used. A new interruption requires a separate review.",
    )
    return state, review


def authorize_reviewed_retry(c):
    """A reviewed named command preserves failed evidence; no typed confirmation."""
    config = c
    state, review = reviewed_retry_check(config)
    policy = command_launch_policy(config, state)
    logger.info("The second attempt ran YOLO but lost the paths. It saved no masks and did not train.\n"
          "The input fix was tested on synthetic images using full paths and batches of 16.\n"
          "Both attempts will be preserved. The failure will be archived without deleting files.\n"
          "This command starts one new attempt with the same local YOLO and the same 3,242 crops.\n"
          "No YOLO training, downloads, installation, other models or Laura access.\n"
          "The reviewed attempt starts directly without further confirmation.", extra={"flush": True})
    # Recheck reviewed evidence immediately before any mutation.
    state, review = reviewed_retry_check(config)
    archive = experiment.OUT / "failed_attempts/segment_source_path_failure_20261006"
    archive.mkdir(parents=True)
    experiment.write_json(archive / "state_at_failure.json", state)
    experiment.write_json(archive / "failure_review.json", review)
    for name in ("segmentation", "consent_segment.json", "status.json", "logs/segment.log"):
        source = experiment.OUT / name
        destination = archive / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)
    receipt = {"action": "retry-segment", "authorization_method": "MANUAL_COMMAND_NO_CONFIRMATION",
               "authorization_evidence": policy["authorization_evidence"], "authorized_by": policy["authorized_by"],
               "authorized_on": policy["authorized_on"], "launched_on": now(),
               "config_sha256": experiment.sha256(experiment.CONFIG), "original_failure_preserved": str(archive),
               "review_sha256": experiment.sha256(experiment.OUT / "source_path_failure_review.json"),
               "inference_cases": 3242, "new_yolo_trainings": 0, "assistant_execution": False,
               "downloads": False, "installations": False, "final_event": False}
    experiment.write_json(experiment.OUT / "consent_segment.json", receipt)
    gate = state["hybrid_single_seed17"]
    gate.setdefault("failed_attempts", []).append({"action": "segment", "archive": str(archive),
        "uav_inference_attempted": True, "inference_cases_verified": None,
        "saved_masks": 0, "scientific_training_epochs": 0})
    gate["consumed_stages"] = []
    gate["status"] = "RETRY_MANUALLY_AUTHORIZED"
    gate["source_path_retry_authorization"] = {**receipt, "consumed": True}
    experiment.write_json(experiment.STATE, state)


def progress(action, status):
    state = experiment.read_json(experiment.STATE)
    gate = state["hybrid_single_seed17"]
    value = {"action": action, "status": status, "updated_on": now()}
    gate.setdefault("progress", {})[action] = value
    if status == "STARTED":
        gate.setdefault("consumed_stages", []).append(action)
        gate["status"] = "RUNNING_MANUAL"
        state["current_candidate"].update(status="RUNNING_MANUAL", current_run=action)
    elif status == "COMPLETED":
        gate["status"] = (
            "COMPLETED_REVIEW_PENDING"
            if all(
                gate["progress"].get(k, {}).get("status") == "COMPLETED"
                for k in ("segment", *experiment.MODELS)
            )
            else "PREPARED_REMAINING_STAGES"
        )
        state["current_candidate"].update(status=gate["status"], current_run=None)
    else:
        gate["status"] = "PARTIAL_REQUIRES_REVIEW"
        state["current_candidate"].update(status="PARTIAL_REQUIRES_REVIEW", current_run=None)
    gate.update(
        new_training_authorized=False,
        new_inference_authorized=False,
        authorized_new_runs=0,
        authorized_blocks=[],
        scientific_decision="PENDING",
    )
    gate["next_action_requiring_consent"] = (
        "Review partial stage before retry/resume/another stage; no typed confirmation after review."
        if status == "PARTIAL_REQUIRES_REVIEW"
        else (
            "Run each remaining prepared stage by its named command without confirmation; review its result "
            "before the next stage. Extra scope remains separately controlled."
        )
    )
    state["status"] = "HYBRID_SINGLE_" + gate["status"]
    state["current_review_gate"].update(
        status=gate["status"],
        training_authorized=False,
        new_inference_authorized=False,
        authorized_blocks=[],
        authorized_new_runs=0,
        required_action=gate["next_action_requiring_consent"],
    )
    experiment.write_json(experiment.STATE, state)
    experiment.write_json(experiment.OUT / "status.json", value)
    for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
        path = experiment.ROOT / "outputs/local_context" / name
        note = (
            f"## Hybrid manual progress — {now()}\n\n"
            f"Stage {action}: {status}. Scientific decision PENDING. No automatic next stage.\n"
            f"See uav_hybrid_single_kennedy_seed17/status.json and hybrid_single_seed17 in candidate state.\n"
            f"Next: {gate['next_action_requiring_consent']}\n\n"
        )
        path.write_text(note + path.read_text())


def terminate(signum, frame):
    raise KeyboardInterrupt("Interrupted. Keep the files for review.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="YOLOv8 → MobileNet / DINOv3, one source and one seed.")
    parser.add_argument(
        "action", choices=["prepare", "segment", "retry-segment", *experiment.MODELS, "compare", "verify"]
    )
    args = parser.parse_args(argv)
    experiment_config = experiment.load_config()
    experiment.shared.metrics.branch_check()
    with exclusive_lock(), offline_execution():
        if args.action == "prepare":
            experiment.prepare(experiment_config)
            return
        experiment.registration_check(experiment_config)
        _, fold, targets, _, _ = experiment.data(experiment_config)
        if args.action in ("compare", "verify"):
            if (experiment.OUT / "segmentation/complete.json").exists():
                experiment.verify_segmentation(experiment_config, fold, targets)
            report = experiment.comparison(experiment_config, fold, targets)
            logger.info(f"OFFLINE REVIEW: no model run. Report: {report}")
            return
        action = "segment" if args.action == "retry-segment" else args.action
        folder = experiment.OUT / ("segmentation" if action == "segment" else action)
        if (folder / "complete.json").exists():
            experiment.verify_segmentation(experiment_config, fold, targets)
            if action != "segment":
                experiment.verify_classifier(experiment_config, action, fold, targets)
            logger.info("VERIFIED COMPLETE. This stage will not repeat.")
            return
        associations = None
        if action in experiment.MODELS:
            associations = experiment.verify_segmentation(experiment_config, fold, targets)
        if args.action == "retry-segment":
            authorize_reviewed_retry(experiment_config)
        else:
            record_launch(experiment_config, action)
        logs = experiment.OUT / "logs"
        logs.mkdir(exist_ok=True)
        from uavdamage.experiments.classification.run_uav_pretrained_model_screen import Tee

        with (logs / f"{action}.log").open("x") as log:
            previous = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
            try:
                if action == "segment":
                    experiment.segment(experiment_config, fold, targets, progress)
                else:
                    experiment.classifier(experiment_config, action, fold, targets, associations, progress)
                report = experiment.comparison(experiment_config, fold, targets)
            except BaseException as exc:
                log.write(f"\nSTOPPED: {type(exc).__name__}: {exc}\n")
                log.flush()
                progress(action, "PARTIAL_REQUIRES_REVIEW")
                raise
            finally:
                sys.stdout, sys.stderr = previous
        logger.info(f"COMPLETE: {args.action}. Report: {report}\nReview the result before running another stage.")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        logger.error(
            f"STOPPED: {exc}\nKeep the files. Do not repeat or resume a partial stage without review.",
            extra={"stderr": True},
        )
        sys.exit(130 if isinstance(exc, KeyboardInterrupt) else 1)
