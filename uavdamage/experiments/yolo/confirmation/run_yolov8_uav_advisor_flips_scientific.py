#!/usr/bin/env python3
"""Run one separately authorized 30-epoch advisor H/V-flips experiment."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.confirmation.advisor_experiment import (
    ScientificRun,
    active_branch as active_branch,
    scientific_seed,
    sha256_file as sha256_file,
    validate_inputs,
    write_json,
)
from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import validate_profile

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_advisor_flips_scientific.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
CANDIDATE_ID = "Y8-UAV-A01-FLIPS-HV-R160"
EPOCHS = 30


EXPERIMENT = ScientificRun(
    CANDIDATE_ID, "FLIPS_HV",
    "independent exact horizontal and vertical TRAIN-only flips, probability 0.5 per axis",
    timing_minutes=49.439,
)


run_id = EXPERIMENT.run_id


def authorized_state(config: dict[str, Any]) -> str:
    seed = scientific_seed(config)
    if seed == 17:
        return "ADVISOR_FLIPS_HV_SCIENTIFIC_PREFLIGHT_PASS_READY_FOR_MIGUEL_TERMINAL_EXECUTION"
    return f"ADVISOR_FLIPS_HV_SCIENTIFIC_SEED{seed}_AUTHORIZED_NOT_STARTED"


validate_existing_output_state = EXPERIMENT.validate_existing_output_state
validate_evidence = EXPERIMENT.validate_evidence


def load_candidate(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    return EXPERIMENT.load_candidate(path, STATE_PATH, authorized_state, validate_profile)


build_run_config = EXPERIMENT.build_run_config
validate_run_config = EXPERIMENT.validate_run_config


def validate_only(config: dict[str, Any]) -> dict[str, Any]:
    return validate_inputs(build_run_config(config), timing=False)


def write_state(
    status: str,
    consumed: bool,
    completed: bool,
    result: dict[str, Any] | None = None,
) -> None:
    state = EXPERIMENT.update_status(STATE_PATH, status, consumed, completed)
    current = state["current_candidate"]
    gate = state["current_advisor_preparation_gate"]
    if result is not None:
        current["scientific_result"] = result
        current.setdefault("scientific_results_by_seed", {})[str(result["seed"])] = result
        current["completed_scientific_seeds"] = sorted(
            set(current.get("completed_scientific_seeds", []) + [int(result["seed"])])
        )
        current["next_gate"] = result["next_gate"]
        gate["scientific_result"] = result
        gate.setdefault("scientific_results_by_seed", {})[str(result["seed"])] = result
        gate["required_actions"] = [result["next_gate"]]
    write_json(STATE_PATH, state)


consume_authorization = partial(EXPERIMENT.consume_authorization, write_state=write_state)
complete_authorization = partial(EXPERIMENT.complete_authorization, write_state=write_state)
mark_failed = partial(EXPERIMENT.mark_failed, write_state=write_state)


def run_scientific(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    return EXPERIMENT.run_scientific(config_path, config, validate_only, consume_authorization, complete_authorization)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("validate", "all"), default="validate")
    return parser.parse_args()


def main() -> None:
    EXPERIMENT.command(parse_args(), load_candidate, validate_only, run_scientific, mark_failed)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        failure = {
            "status": "FAIL",
            "candidate_id": CANDIDATE_ID,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "rerun_authorized": False,
            "instruction": "DO_NOT_RERUN_RETURN_THIS_BLOCK",
        }
        logger.error("ADVISOR_FLIPS_HV_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        logger.error(json.dumps(failure, indent=2, sort_keys=True))
        logger.error("ADVISOR_FLIPS_HV_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
