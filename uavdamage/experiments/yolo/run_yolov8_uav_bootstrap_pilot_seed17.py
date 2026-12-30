#!/usr/bin/env python3
"""Run only the five first-block bootstrap members within a five-hour window."""
import sys

from uavdamage.experiments.yolo.orthomosaic.orthomosaic_pilot import (
    BOOTSTRAP as PILOT,
    ROOT as ROOT,
    PilotCommand,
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


def preserve_preparation_counts(current, progress, statuses):
    """Separate the original preparation counters once any training starts."""
    bootstrap = current["stratified_bootstrap"]
    if any(s != "NOT_STARTED" for s in statuses):
        for field in ("new_models_loaded", "scientific_epochs_started", "new_inference_calls"):
            if field in bootstrap:
                bootstrap["preparation_" + field] = bootstrap.pop(field)


command = PilotCommand(sys.modules[__name__], PILOT, "uavdamage.experiments.yolo.yolov8_uav_bootstrap_pilot_runtime",
                       update_handoff=preserve_preparation_counts)
load_runtime = command.load_runtime
synchronize_local_state = command.synchronize_local_state
write_progress = command.write_progress
save_state = command.save_state
execute = command.execute
main = command.main

if __name__ == "__main__":
    raise SystemExit(main())
