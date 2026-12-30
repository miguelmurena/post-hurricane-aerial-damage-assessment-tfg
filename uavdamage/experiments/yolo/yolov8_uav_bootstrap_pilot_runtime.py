"""Frozen first-block inputs, training adapter and fixed-epoch verification.

Training/completion checks follow the independently audited RFS runtime, using
the unchanged alpha-aware model and the new fixed bootstrap TRAIN stream.
Historical implementations and preparation artifacts are never edited here.
"""
from __future__ import annotations

import gzip
import json

from uavdamage.experiments.yolo.orthomosaic.orthomosaic_pilot import (
    ROOT,
    configure_offline,
    write_json as write_json,
    BOOTSTRAP as PILOT,
)

OUTPUT = PILOT.output
CONFIG = PILOT.config_path
configure_offline(OUTPUT)

from uavdamage.experiments.yolo.orthomosaic import orthomosaic_runtime as runtime
from uavdamage.experiments.yolo.orthomosaic.orthomosaic_runtime import (
    legacy,
    qa,
    reference_summary as reference_summary,
    validate_records as validate_records,
)
from uavdamage.experiments.yolo.prepare_yolov8_uav_stratified_bootstrap import audit_index_loader, audit_image_loader
from uavdamage.experiments.yolo.yolov8_uav_stratified_bootstrap import (
    VERSION as VERSION,
    build_schedule,
    require,
    sequence_hash as sequence_hash,
)
from uavdamage.experiments.yolo.yolov8_uav_bootstrap_trainer import trainer_class
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import (
    assert_control_arguments as assert_control_arguments,
)
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import planned_budget

shared = legacy.shared
CONDITION = "stratified_bootstrap"
read_json, sha256 = qa.read_json, qa.sha256_file
MODE = runtime.TrainingMode.BOOTSTRAP


def validate_config(config):
    require(config["experiment_id"] == "Y8-UAV-BOOTSTRAP-PILOT-S17", "Unexpected pilot")
    prep_path = ROOT / config["preparation_config"]
    require(sha256(prep_path) == config["preparation_config_sha256"], "Preparation config changed")
    prep = read_json(prep_path)
    for key in (
        "training",
        "evaluation",
        "sampling",
        "environment",
        "weights",
        "reference_config",
        "reference_config_sha256",
        "reference_preparation",
        "reference_preparation_sha256",
    ):
        require(config[key] == prep[key], f"Frozen {key} changed")
    require(config["local_output_root"] == OUTPUT.relative_to(ROOT).as_posix(), "Unexpected output root")
    auth = config["authorization"]
    for key in (
        "scientific_training_authorized",
        "new_inference_authorized",
        "complete_pending_fixed_evaluation_authorized",
    ):
        require(auth[key] is True, f"Missing authorization: {key}")
    for key in (
        "advance_to_next_block_automatically",
        "retry_partial_training_authorized",
        "resume_partial_training_authorized",
        "external_access_authorized",
        "final_event_access_authorized",
    ):
        require(auth[key] is False, f"This command cannot authorize {key}")
    require(
        auth["authorized_candidate_runs_this_command"] == 5
        and auth["authorized_control_runs_this_command"] == 0
        and auth["member_seed_this_command"] == 17,
        "Only the first five seed17 candidates may run",
    )
    require(
        config["overall_plan"]["new_training_total"] == auth["overall_new_training_plan"] == 25,
        "Overall plan changed",
    )
    rule = config["decision_rule"]
    require(
        rule["status"] == "OWNER_RECOMMENDATION_ACCEPTED_BEFORE_PILOT"
        and rule["primary_metric"] == "pooled_binary_severe_safety_recall"
        and rule["macro_f1_aggregation"] == "equal_orthomosaic_mean",
        "Registered metric definition changed",
    )
    for key in (
        "primary_must_improve",
        "macro_f1_floor_delta",
        "dangerous_false_negatives_must_not_increase",
        "supported_cell_minimum_n",
        "supported_exact_class_recall_drop_guardrail",
        "single_seed_result_provisional",
    ):
        require(rule[key] == prep["decision_rule"][key], f"Scientific safeguard changed: {key}")
    budget = config["block_budget"]
    require(
        budget["maximum_wall_seconds"] == 18000
        and budget["stop_work_reserve_seconds"] == 30
        and budget["termination_grace_seconds"] == 10,
        "Five-hour block limit changed",
    )


def resolved_config(config, fold):
    return runtime.resolved_config(PILOT, config, fold)


def registered_schedule(rows, fold, audited):
    schedule = build_schedule([r for r in rows if r["future_split"] == "TRAIN"], fold["held_out_source"], seed=17)
    member = next(m for m in audited["members"] if m["seed"] == 17)
    require(sha256(ROOT / member["schedule_path"]) == member["schedule_file_sha256"], "Prepared bag changed")
    with gzip.open(ROOT / member["schedule_path"], "rt") as handle:
        frozen = json.load(handle)
    ids = frozen["sample_ids"]
    require(tuple(ids) == schedule.sample_ids
            and tuple(ids[i] for i in frozen["bag_indices"]) == schedule.bag
            and tuple(tuple(ids[i] for i in e) for e in frozen["epoch_indices"]) == schedule.epochs,
            "Prepared schedule differs from registered algorithm")
    return schedule, member


def loader_audit(config, fold, reference, schedule, member):
    index_check = audit_index_loader(schedule)
    image_check = audit_image_loader(config, fold, reference, schedule)
    require(member["schedule"]["budget"] == planned_budget(len(schedule.sample_ids)), "Budget changed")
    return {"index_loader": index_check, "image_loader": image_check}


def preflight(config, guard=lambda: None):
    return runtime.preflight(PILOT, config, guard, validate_config, None, loader_audit,
                             bootstrap_schedule=registered_schedule)


def verify_training(resolved, schedule):
    return runtime.verify_training(ROOT, CONFIG, resolved, schedule, mode=MODE)


def run_training(resolved, schedule, reference, input_audit, guard=lambda: None):
    return runtime.run_training(
        resolved, schedule, reference, input_audit, guard,
        root=ROOT, config_path=CONFIG, trainer_class=trainer_class, mode=MODE,
    )


def evaluate_run(config, fold, resolved, training, *, cached_only=False):
    return runtime.evaluate_run(
        config, fold, resolved, training,
        pilot=PILOT, root=ROOT, config_path=CONFIG, cached_only=cached_only,
    )
