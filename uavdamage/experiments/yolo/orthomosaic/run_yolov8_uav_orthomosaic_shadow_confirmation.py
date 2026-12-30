#!/usr/bin/env python3
"""One explicitly authorized five-fold shadow replication block per manual launch."""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
import time
from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.orthomosaic.run_yolov8_uav_orthomosaic_shadow_seed17 import (
    Deadline, BlockWindowEnd, next_run_action, supervise,
    HARD_LIMIT_SECONDS, STOP_RESERVE_SECONDS,
)

logger = get_logger(__name__)

OUTPUT = ROOT / "outputs/local_context/yolov8_uav_orthomosaic_shadow_confirmation"
CONFIG = ROOT / "configs/yolov8_uav_orthomosaic_shadow_confirmation.json"
STATE = OUTPUT / "execution_state.json"


def validate_dependency(block, state):
    if block == "shadow43" and state["blocks"]["control43"] != "COMPLETE":
        raise ValueError("Complete and verify the five actual controls for seed 43 first.")


def synchronize(state):
    from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_shadow_confirmation_runtime as rt

    handoff = rt.read_json(rt.HANDOFF)
    rt.require(handoff["current_candidate"]["candidate_id"] == rt.EXPERIMENT, "Active candidate changed")
    statuses = list(state["runs"].values())
    trained = sum(v in ("TRAINED", "EVALUATING", "COMPLETE") for v in statuses)
    evaluated = statuses.count("COMPLETE")
    handoff["status"] = "SHADOW_MULTISEED_" + state["status"]
    handoff["current_candidate"].update(status=state["status"], current_run=state.get("active_run"))
    handoff["orthomosaic_shadow_confirmation"].update(
        status=state["status"],
        trainings_verified=trained,
        evaluations_verified=evaluated,
        scientific_epochs_completed=30 * trained,
        blocks=state["blocks"],
        new_trainings_started=sum(v != "NOT_STARTED" for v in statuses),
        last_error=state.get("error"),
    )
    action = (
        "REVIEW_COMPLETED_THREE_SEED_RESULTS_NO_AUTOMATIC_KEEP_OR_NEXT_CANDIDATE"
        if all(v == "COMPLETE" for v in state["blocks"].values())
        else "REVIEW_PARTIAL_TRAINING_NO_AUTOMATIC_RETRY"
        if "TRAINING" in statuses
        else "MANUALLY_SELECT_NEXT_EXPLICITLY_AUTHORIZED_BLOCK"
    )
    handoff["current_review_gate"].update(status=state["status"], required_action=action)
    if "TRAINING" in statuses and state["status"] != "IN_PROGRESS":
        handoff["current_review_gate"].update(training_authorized=False, new_inference_authorized=False)
    if all(v == "COMPLETE" for v in state["blocks"].values()):
        handoff["current_review_gate"].update(
            training_authorized=False, new_inference_authorized=False, authorization_consumed=True
        )
    rt.write_json(rt.HANDOFF, handoff)
    note = (
        "<!-- SHADOW-MULTISEED-LIVE:START -->\n"
        f"Status: {state['status']}; new trainings {trained}/15, fixed evaluations {evaluated}/15.\n"
        f"Next action: {action}. One named authorized block per invocation; Laura sealed.\n"
        "<!-- SHADOW-MULTISEED-LIVE:END -->"
    )
    for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
        path = rt.HANDOFF.parent / name
        text = path.read_text()
        start, end = "<!-- SHADOW-MULTISEED-LIVE:START -->", "<!-- SHADOW-MULTISEED-LIVE:END -->"
        if start in text:
            before, rest = text.split(start, 1)
            _, after = rest.split(end, 1)
            text = before + note + after
        else:
            text = note + "\n\n" + text
        path.write_text(text)
    lines = [
        "# Estado de confirmación de sombras",
        "",
        f"Estado: **{state['status']}**.",
        "",
        f"Entrenamientos nuevos verificados: {trained}/15; evaluaciones: {evaluated}/15.",
        "",
        "| Ejecución | Estado |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in state["runs"].items()]
    lines += [
        "",
        "No se inicia otro bloque automáticamente. Los entrenamientos parciales quedan bloqueados para revisión.",
    ]
    if state.get("error"):
        lines += ["", state["error"]]
    (OUTPUT / "estado_es.md").write_text("\n".join(lines) + "\n")


def execute(config, prep, schedules, references, checked, block, deadline):
    from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_shadow_confirmation_runtime as rt
    from uavdamage.reporting import report_yolov8_uav_orthomosaic_shadow_confirmation as report

    rt.require_execution(block)
    expected = {rt.resolved_config(config, f, b)["run_id"] for b in rt.BLOCKS for f in prep["folds"]}
    if STATE.exists():
        state = rt.read_json(STATE)
        rt.require(state["config_sha256"] == rt.sha256(CONFIG), "Execution config changed")
    else:
        state = {
            "status": "READY",
            "config_sha256": rt.sha256(CONFIG),
            "runs": {r: "NOT_STARTED" for r in sorted(expected)},
            "blocks": {b: "NOT_STARTED" for b in rt.BLOCKS},
            "invocations": 0,
        }
    rt.require(set(state["runs"]) == expected and set(state["blocks"]) == set(rt.BLOCKS), "Run scope changed")
    validate_dependency(block, state)
    if state["blocks"][block] == "COMPLETE":
        for fold in prep["folds"]:
            resolved = rt.resolved_config(config, fold, block)
            seed, _ = rt.BLOCKS[block]
            training = rt.verify_training(resolved, schedules[(seed, fold["fold_id"])])
            rt.evaluate_run(config, fold, resolved, training, cached_only=True)
        report.verify_report(block)
        if all(v == "COMPLETE" for v in state["blocks"].values()):
            report.verify_report("summary")
        logger.info(f"{block} already complete and verified. Reports preserved.", extra={"flush": True})
        return 0
    seed, condition = rt.BLOCKS[block]
    state.update(status="IN_PROGRESS", active_run=None, invocations=state["invocations"] + 1)
    state.pop("error", None)
    state["blocks"][block] = "IN_PROGRESS"

    def persist():
        rt.write_json(STATE, state)
        synchronize(state)

    try:
        persist()
        # A seed43 argument template is permitted ONLY to train a new control.
        # A shadow run always requires its own actual completed paired control.
        paired = {
            f["fold_id"]: (
                references[(seed, f["fold_id"])]
                if condition == "control"
                else rt.control_reference(config, f, seed, schedules)
            )
            for f in prep["folds"]
        }
        for fold in prep["folds"]:
            deadline.check()
            fid = fold["fold_id"]
            resolved = rt.resolved_config(config, fold, block)
            output = ROOT / resolved["output_root"]
            key = resolved["run_id"]
            action = next_run_action(state["runs"][key], (output / "training_complete.json").is_file())
            if action == "REUSE_TRAINING":
                training = rt.verify_training(resolved, schedules[(seed, fid)])
                rt.assert_control_arguments(
                    training["resolved_training_arguments"],
                    paired[fid]["training"]["resolved_training_arguments"],
                )
                if state["runs"][key] == "TRAINING":
                    state["runs"][key] = "TRAINED"
                    persist()
                continue
            rt.require(not (output / "training").exists(), "Partial/unregistered training directory; no retry")
            estimate = (
                paired[fid]["training"]["timing"]["total_wall_minutes"]
                * 60
                * config["block_budget"]["training_admission_multiplier"]
                + config["block_budget"]["training_admission_extra_seconds"]
            )
            if not deadline.can_start(estimate):
                break
            rt.require_execution(block)
            state["active_run"], state["runs"][key] = key, "TRAINING"
            persist()
            output.mkdir(parents=True, exist_ok=True)
            rt.write_json(output / "resolved_config.json", resolved)
            logger.info(f"TRAINING {block}: {fid}, final epoch 30", extra={"flush": True})
            rt.run_training(resolved, schedules[(seed, fid)], paired[fid], checked, deadline.check)
            state["runs"][key] = "TRAINED"
            persist()
        for fold in prep["folds"]:
            deadline.check()
            resolved = rt.resolved_config(config, fold, block)
            key = resolved["run_id"]
            status = state["runs"][key]
            if status == "NOT_STARTED":
                continue
            if not deadline.can_start(config["block_budget"]["minimum_seconds_before_evaluation"]):
                raise BlockWindowEnd("Evaluations remain for another invocation of the same authorized block.")
            training = rt.verify_training(resolved, schedules[(seed, fold["fold_id"])])
            if status != "COMPLETE":
                state["active_run"], state["runs"][key] = key, "EVALUATING"
                persist()
            rt.evaluate_run(config, fold, resolved, training, cached_only=status == "COMPLETE")
            state["runs"][key] = "COMPLETE"
            persist()
        if any(
            state["runs"][rt.resolved_config(config, f, block)["run_id"]] != "COMPLETE" for f in prep["folds"]
        ):
            raise BlockWindowEnd("No time for more full runs in this window. Completed runs preserved.")
        if not deadline.can_start(config["block_budget"]["minimum_seconds_before_report"]):
            raise BlockWindowEnd("Report generation from saved predictions is pending.")
        report.block_report(config, prep, schedules, block, deadline.check)
        state["blocks"][block] = "COMPLETE"
        if all(v == "COMPLETE" for v in state["blocks"].values()):
            report.aggregate(config, prep, schedules, deadline.check)
            state["status"] = "COMPLETE"
        else:
            state["status"] = "BLOCK_COMPLETE"
        state["active_run"] = None
        persist()
        logger.info(f"COMPLETE {block}. No other block will start automatically.", extra={"flush": True})
        return 0
    except BlockWindowEnd as exc:
        state.update(status="PAUSED_BUDGET", error=str(exc))
        persist()
        return 75
    except BaseException as exc:
        state.update(status="STOPPED", error=f"{type(exc).__name__}: {exc}")
        persist()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", choices=("shadow29", "control43", "shadow43"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--execute", action="store_true")
    group.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
        != "miguel/uav-preprocessing"
    ):
        raise SystemExit("The active branch must be miguel/uav-preprocessing.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_shadow_confirmation_runtime as rt

    if args.execute or args.worker:
        rt.require_execution(args.block)  # Before preflight, spawning or model loading.
    config = rt.read_json(CONFIG)
    if args.worker:
        expires = float(os.environ.get("UAV_SHADOW_CONFIRMATION_DEADLINE", "0"))
        if not 0 < expires - time.time() <= HARD_LIMIT_SECONDS:
            raise SystemExit("A supervisor with a five-hour window is required.")
        deadline = Deadline(expires)
        _platform.on_termination( lambda *_: (_ for _ in ()).throw(BlockWindowEnd("Supervisor time limit reached."))
        )
        prep, schedules, references, checked = rt.preflight(config, deadline.check)
        return execute(config, prep, schedules, references, checked, args.block, deadline)
    with (OUTPUT / "execution.lock").open("a+") as lock:
        try:
            _platform.lock_exclusive(lock)
        except BlockingIOError:
            raise SystemExit("This confirmation is already running in another terminal.")
        if not args.execute:
            rt.preflight(config)
            logger.info("PASS: setup verified. No new models, training or inference.")
            return 0
        started = time.time()
        env = dict(
            os.environ,
            UAV_SHADOW_CONFIRMATION_DEADLINE=str(started + HARD_LIMIT_SECONDS - STOP_RESERVE_SECONDS),
        )
        try:
            code = supervise(
                [
                    sys.executable,
                    "-m",
                    "uavdamage.experiments.yolo.orthomosaic.run_yolov8_uav_orthomosaic_shadow_confirmation",
                    "--worker",
                    "--block",
                    args.block,
                ],
                env,
            )
        except KeyboardInterrupt:
            code = 130
        rt.write_json(
            OUTPUT / "last_invocation.json",
            {
                "block": args.block,
                "elapsed_seconds": time.time() - started,
                "exit_code": code,
                "next_block_started": False,
            },
        )
        if code and STATE.exists():
            state = rt.read_json(STATE)
            if state["status"] == "IN_PROGRESS":
                state.update(
                    status="STOPPED",
                    error="The supervisor stopped the process. No retries of partial training runs.",
                )
                rt.write_json(STATE, state)
                synchronize(state)
        return code


if __name__ == "__main__":
    raise SystemExit(main())
