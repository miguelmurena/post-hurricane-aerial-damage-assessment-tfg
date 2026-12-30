#!/usr/bin/env python3
"""Validate or run one separately authorized metric-blind Gaussian timing epoch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.confirmation.advisor_experiment import (
    require, project_path as project_path, sha256_file as sha256_file, write_json, active_branch,
    read_epoch_seconds_without_model_metrics as read_epoch_seconds_without_model_metrics, timing_band as timing_band,
    validate_inputs,
)

from uavdamage.experiments.yolo.confirmation.advisor_timing import Timing
from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import validate_profile

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_advisor_gaussian_timing.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
TIMING_ROOT = (
    ROOT
    / "outputs/local_context/yolov8_uav_advisor_augmentations"
    / "gaussian_timing/repeat_01"
)
SANITIZED_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/timing_epoch.json"
FAILURE_REPORT = (
    ROOT
    / "reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160"
    / "timing_attempt_01_failure.json"
)
CANDIDATE_ID = "Y8-UAV-A07-GAUSSIAN-R160"
RUN_ID = "Y8-UAV-A07-GAUSSIAN-R160__timing__seed17"
PREPARED_STATE = "ADVISOR_GAUSSIAN_TIMING_PREPARED_AWAITING_MIGUEL_AUTHORIZATION"
AUTHORIZED_STATE = "ADVISOR_GAUSSIAN_TIMING_AUTHORIZED_NOT_STARTED"


EXPERIMENT = Timing(
    CANDIDATE_ID, RUN_ID, TIMING_ROOT, SANITIZED_REPORT, FAILURE_REPORT,
    "Gaussian", "registered_gaussian_profile_used",
)


def load_candidate(
    path: Path = DEFAULT_CONFIG, *, require_timing_authorization: bool = False
) -> dict[str, Any]:
    candidate = json.loads(path.read_text(encoding="utf-8"))
    require(active_branch() == "miguel/uav-preprocessing", "Wrong active Git branch")
    EXPERIMENT.validate_scope(candidate)
    require(
        candidate["rot3_disposition"]["decision"] == "NEEDS FULL DATA — INCONCLUSIVE",
        "ROT3 result was rewritten",
    )
    require(
        candidate["rot3_disposition"]["five_seed_confirmation_authorized"] is False,
        "ROT3 five-seed confirmation was authorized",
    )

    authorized = EXPERIMENT.validate_preparation(candidate, require_timing_authorization)
    profile = validate_profile(candidate["profile"])
    require(profile["family"] == "a07_gaussian_noise_r160", "Gaussian family changed")
    require(profile["sigma_uint8"] == 2, "Frozen Gaussian sigma changed")

    static, loader = EXPERIMENT.audit_reports(candidate)
    selection = static["noise_train_only_selection"]
    require(selection["selection_role"] == "TRAIN_ONLY", "Noise selection role changed")
    require(selection["selected_sigma_uint8"] == 2, "Noise selection changed")
    require(selection["train_images_with_estimate"] == 2270, "TRAIN noise audit changed")
    require(selection["validation_images_read_for_selection"] == 0, "VALIDATION selected sigma")
    require(selection["final_event_images_read_for_selection"] == 0, "Final event selected sigma")
    effect = static["geometry_and_alpha"]["noise_epoch0_effect"]
    require(effect["applied_samples"] > 0, "Gaussian audit changed no TRAIN RGB")
    require(effect["changed_samples"] == effect["applied_samples"], "Applied Gaussian samples did not change")
    require(static["geometry_and_alpha"]["invalid_rgb_nonblack_values"] == 0, "Invalid RGB changed")
    require(loader["checks"]["validation_bit_exact_to_r160"] is True, "VALIDATION changed")
    require(loader["checks"]["noise_targets_bit_exact"] is True, "Gaussian targets changed")
    require(
        loader["train_profiles"][CANDIDATE_ID]["status"] == "PASS",
        "Gaussian loader audit changed",
    )

    expected_state = AUTHORIZED_STATE if authorized else PREPARED_STATE
    EXPERIMENT.validate_state(candidate, STATE_PATH, path, authorized, expected_state)
    return candidate


build_timing_config = EXPERIMENT.build_timing_config
validate_timing_config = EXPERIMENT.validate_timing_config


def validate_only(candidate: dict[str, Any]) -> dict[str, Any]:
    return validate_inputs(build_timing_config(candidate), timing=True)


def update_authorization_state(
    config_path: Path,
    candidate: dict[str, Any],
    status: str,
    completed: bool,
    timing_result: dict[str, Any] | None = None,
) -> None:
    EXPERIMENT.update_authorization_state(
        STATE_PATH, config_path, candidate, status, completed, timing_result,
    )


def run_timing(config_path: Path, candidate: dict[str, Any]) -> dict[str, Any]:
    return EXPERIMENT.run_timing(config_path, candidate, validate_only, update_authorization_state)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("validate", "timing"), default="validate")
    return parser.parse_args()


def main() -> None:
    EXPERIMENT.command(parse_args(), load_candidate, validate_only, run_timing)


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
            "metrics_extracted_or_interpreted": False,
            "instruction": "DO_NOT_RERUN_RETURN_THIS_BLOCK",
        }
        try:
            candidate = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            if (
                candidate.get("timing_authorization_consumed") is True
                and candidate.get("timing_epoch_completed") is False
            ):
                write_json(FAILURE_REPORT, failure)
                update_authorization_state(
                    DEFAULT_CONFIG,
                    candidate,
                    "TIMING_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED",
                    False,
                )
        except Exception:
            pass
        logger.error("ADVISOR_GAUSSIAN_TIMING_FAILURE_HANDOFF_BEGIN")
        logger.error(json.dumps(failure, indent=2, sort_keys=True))
        logger.error("ADVISOR_GAUSSIAN_TIMING_FAILURE_HANDOFF_END")
        raise
