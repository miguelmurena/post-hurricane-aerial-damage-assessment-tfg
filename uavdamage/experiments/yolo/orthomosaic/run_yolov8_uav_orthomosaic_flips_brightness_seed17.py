#!/usr/bin/env python3
"""Run five strict-source R160 flips plus mild brightness models within a five-hour window."""
import sys

from uavdamage.experiments.yolo.orthomosaic.orthomosaic_pilot import (
    BRIGHTNESS as PILOT,
    ROOT,
    PilotCommand,
    update_candidate_permissions,
    HARD_LIMIT_SECONDS as HARD_LIMIT_SECONDS,
    STOP_RESERVE_SECONDS as STOP_RESERVE_SECONDS,
    TERMINATION_GRACE_SECONDS as TERMINATION_GRACE_SECONDS,
    BlockWindowEnd as BlockWindowEnd,
    Deadline as Deadline,
    next_run_action as next_run_action,
    supervise as supervise,
    write_json as write_json,
)

OUTPUT = PILOT.output
CONFIG = PILOT.config_path
STATE = OUTPUT / "execution_state.json"


def check_authorization(rt, config, state):
    gate = rt.read_json(ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json")[
        "current_review_gate"
    ]
    rt.require(gate["candidate"] == config["experiment_id"], "Active authorization changed")
    if any(s == "NOT_STARTED" for s in state["runs"].values()):
        rt.require(gate["training_authorized"] is True, "Training authorization is not active")
    if any(s != "COMPLETE" for s in state["runs"].values()):
        rt.require(gate["new_inference_authorized"] is True, "Evaluation authorization is not active")


def update_brightness_state(current, progress, statuses):
    update_candidate_permissions(current, progress)
    consumed = current["current_candidate"]["authorization_consumed"]
    current["current_review_gate"]["authorization_consumed"] = consumed
    progress["scientific_training_authorization_consumed"] = consumed
    progress["next_action"] = current["current_review_gate"]["required_action"]


command = PilotCommand(
    sys.modules[__name__],
    PILOT,
    "uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_brightness_runtime",
    check_authorization,
    update_handoff=update_brightness_state,
)
load_runtime = command.load_runtime
synchronize_local_state = command.synchronize_local_state
write_progress = command.write_progress
save_state = command.save_state
execute = command.execute
main = command.main

if __name__ == "__main__":
    raise SystemExit(main())
