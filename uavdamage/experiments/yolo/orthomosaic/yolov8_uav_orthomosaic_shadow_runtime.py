"""Strict-source R160 soft shadows runtime with verified ordinary-control reuse."""
from __future__ import annotations

from functools import partial

from uavdamage.experiments.yolo.orthomosaic.orthomosaic_pilot import (
    SHADOW as PILOT,
    ROOT,
    configure_offline,
    write_json as write_json,
)

OUTPUT = PILOT.output
CONFIG = PILOT.config_path
CONDITION = PILOT.condition
configure_offline(OUTPUT)

from uavdamage.experiments.yolo.orthomosaic import orthomosaic_runtime as runtime
from uavdamage.experiments.yolo.orthomosaic.orthomosaic_runtime import (
    VERSION as VERSION,
    legacy as legacy,
    qa as qa,
    read_json,
    reference_summary as reference_summary,
    require,
    sha256,
    shared as shared,
    validate_records as validate_records,
)
from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_shadow_trainer import loader_audit, trainer_class


def validate_profile(config):
    require(
        sha256(ROOT / config["profile_source"]) == config["profile_source_sha256"],
        "Historical profile source changed",
    )
    source = read_json(ROOT / config["profile_source"])
    require(config["profile_source_candidate"] == "Y8-UAV-A05-SHADOW10-25-R160", "Wrong shadow candidate")
    require(
        config["profile"] == source["candidates"][config["profile_source_candidate"]]["profile"],
        "Historical exact shadow profile changed",
    )


def validate_visual(visual, registration):
    require(visual["status"] == "PASS" and visual["transform_checks"] == 9726
            and visual["parameter_draws_checked"] == 97260
            and visual.get("assistant_visual_review", {}).get("status") == "PASS",
            "Geometry and representative visual review must be complete before training")
    runtime.validate_visual_sheets(ROOT, OUTPUT, visual, registration)


validate_config = partial(runtime.validate_config, PILOT, validate_profile=validate_profile)
resolved_config = partial(runtime.resolved_config, PILOT)


def validate_active_config(config):
    validate_config(config)
    runtime.require_active_candidate(config)


def preflight(config, guard=lambda: None):
    return runtime.preflight(PILOT, config, guard, validate_active_config, validate_visual, loader_audit)


def verify_training(resolved, schedule):
    return runtime.verify_training(ROOT, CONFIG, resolved, schedule)


run_training = partial(
    runtime.run_training, root=ROOT, config_path=CONFIG, trainer_class=trainer_class,
)


def evaluate_run(config, fold, resolved, training, *, cached_only=False):
    return runtime.evaluate_run(
        config, fold, resolved, training,
        pilot=PILOT, root=ROOT, config_path=CONFIG, cached_only=cached_only,
    )
