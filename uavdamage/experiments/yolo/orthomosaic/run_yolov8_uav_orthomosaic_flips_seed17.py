#!/usr/bin/env python3
"""Run five strict-source R160 H/V flips models within a five-hour window."""
import sys

from uavdamage.experiments.yolo.orthomosaic.orthomosaic_pilot import (
    FLIPS as PILOT, ROOT, PilotCommand,
    HARD_LIMIT_SECONDS, STOP_RESERVE_SECONDS, TERMINATION_GRACE_SECONDS,
    BlockWindowEnd, Deadline, next_run_action, supervise, write_json,
)

OUTPUT = PILOT.output
CONFIG = PILOT.config_path
STATE = OUTPUT / "execution_state.json"

command = PilotCommand(
    sys.modules[__name__], PILOT, "uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_runtime"
)
load_runtime = command.load_runtime
synchronize_local_state = command.synchronize_local_state
write_progress = command.write_progress
save_state = command.save_state
execute = command.execute
main = command.main

if __name__ == "__main__":
    raise SystemExit(main())
