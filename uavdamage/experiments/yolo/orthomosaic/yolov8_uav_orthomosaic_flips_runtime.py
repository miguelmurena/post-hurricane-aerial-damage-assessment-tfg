"""Strict-source R160 H/V flips runtime with verified ordinary-control reuse."""
from __future__ import annotations

from functools import partial

from uavdamage.experiments.yolo.orthomosaic.orthomosaic_pilot import (
    FLIPS as PILOT,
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
    sha256 as sha256,
    shared as shared,
    validate_records as validate_records,
)
from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_trainer import loader_audit, trainer_class


def validate_profile(config):
    require(
        config["profile"] == read_json(ROOT / config["profile_source"])["profile"],
        "Historical exact flip profile changed",
    )


validate_visual = runtime.validate_flips_visual


validate_config = partial(runtime.validate_config, PILOT, validate_profile=validate_profile)
resolved_config = partial(runtime.resolved_config, PILOT)


def preflight(config, guard=lambda: None):
    return runtime.preflight(PILOT, config, guard, validate_config, validate_visual, loader_audit)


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
