"""Strict-source R160 flips plus mild brightness runtime with verified ordinary-control reuse."""
from __future__ import annotations

from functools import partial

from pathlib import Path

from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_flips_runtime as _frozen_flips_runtime  # noqa: F401 - keep the original module import and its initialization.
from uavdamage.experiments.yolo.orthomosaic.orthomosaic_pilot import (
    BRIGHTNESS as PILOT,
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
    qa,
    read_json,
    reference_summary as reference_summary,
    require,
    sha256,
    shared as shared,
    validate_records,
)
from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_brightness_trainer import (
    loader_audit,
    trainer_class,
)


def validate_profile(config):
    require(
        sha256(ROOT / config["profile_source"]) == config["profile_source_sha256"],
        "Historical profile source changed",
    )
    source = read_json(ROOT / config["profile_source"])
    from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_brightness_trainer import (
        validate_profile,
    )

    validate_profile(config["profile"])
    require(config["profile"]["flips"] == source["profile"], "Historical exact flip profile changed")


def validate_visual(visual, registration):
    require(visual["status"] == "PASS" and visual["transform_checks"] == 9726
            and visual["parameter_draws_checked"] == 97260
            and visual.get("assistant_visual_review", {}).get("status") == "PASS",
            "Geometry and representative visual review must be complete before training")
    runtime.validate_visual_sheets(ROOT, OUTPUT, visual, registration)


def flips_reference(config, fold, schedule=None):
    """Strict read-only reuse; completed fixed artifacts are mandatory."""
    from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_flips_runtime as frt
    flip_config = read_json(ROOT / config["profile_source"])
    resolved = frt.resolved_config(flip_config, fold)
    output = ROOT / resolved["output_root"]
    if schedule is not None:
        training = frt.verify_training(resolved, schedule)
    else:
        training = read_json(output / "training_complete.json")
    summary_path = output / "fixed_evaluation_summary.json"
    summary = read_json(summary_path)
    integrity = read_json(output / "evaluation_integrity.json")
    require(summary["training"] == training and summary["run_id"] == resolved["run_id"]
            and summary["checkpoint_epoch"] == 30 and summary["confidence_threshold"] == .5
            and all(summary["checks"].values()), "Flips fixed evaluation changed")
    require(integrity == {"checkpoint_sha256": sha256(Path(summary["checkpoint_path"])),
                         "prediction_sha256": sha256(Path(summary["prediction_record"])),
                         "summary_sha256": sha256(summary_path)}, "Flips artifacts changed")
    require(summary["checkpoint_sha256"] == integrity["checkpoint_sha256"]
            == training["checkpoint_hashes"]["epoch29.pt"], "Flips checkpoint differs")
    records = qa.load_prediction_records(Path(summary["prediction_record"]))
    validate_records(records, qa.read_csv(ROOT / fold["materialized_manifest"]))
    expected = dict(summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"])
    expected["dangerous_false_negative_count"] = summary["dangerous_false_negative_count"]
    qa.compare_metrics(qa.independently_compute_metrics(records), expected, fold["fold_id"] + " flips")
    return summary


validate_config = partial(runtime.validate_config, PILOT, validate_profile=validate_profile)
resolved_config = partial(runtime.resolved_config, PILOT)


def validate_active_config(config):
    validate_config(config)
    runtime.require_active_candidate(config)


def preflight(config, guard=lambda: None):
    return runtime.preflight(PILOT, config, guard, validate_active_config, validate_visual, loader_audit,
                             flips_reference=flips_reference)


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
