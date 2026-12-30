"""Paired seed29 runtime. Original seed17 evidence and implementations remain frozen."""
from __future__ import annotations

import copy

from uavdamage.experiments.yolo.orthomosaic.orthomosaic_pilot import (
    ROOT,
    configure_offline,
    write_json as write_json,
    FLIPS,
)

OUTPUT = ROOT / "outputs/local_context/yolov8_uav_paired_seed29"
CONFIG = ROOT / "configs/yolov8_uav_paired_seed29.json"
configure_offline(OUTPUT)

from uavdamage.experiments.yolo.orthomosaic import orthomosaic_runtime as runtime
from uavdamage.experiments.yolo.orthomosaic.orthomosaic_runtime import (
    legacy,
    qa,
    reference_summary as reference_summary,
    validate_records as validate_records,
)
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import require, sequence_hash as sequence_hash
from uavdamage.experiments.yolo.yolov8_uav_paired_seed29_trainer import trainer_class, loader_audit
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import (
    assert_control_arguments as assert_control_arguments,
)

shared = legacy.shared
CONDITION = "flips_hv"
VERSION = runtime.VERSION
read_json, sha256 = qa.read_json, qa.sha256_file
MODE = runtime.TrainingMode.PAIRED_29


def validate_config(config):
    require(config["experiment_id"] == "Y8-UAV-PAIRED-S29", "Unexpected experiment")
    original = read_json(ROOT / "configs/yolov8_uav_orthomosaic_flips_seed17.json")
    expected_training = dict(original["training"], seed=29)
    require(config["training"] == expected_training, "Only the scientific seed may change")
    for key in (
        "reference_config",
        "reference_config_sha256",
        "reference_preparation",
        "reference_preparation_sha256",
        "evaluation",
        "environment",
        "weights",
        "sampling",
        "decision_rule",
        "block_budget",
        "profile_source",
    ):
        require(config[key] == original[key], f"Frozen {key} changed")
    require(config["profile"] == dict(original["profile"], seed=29), "Flip treatment changed")
    require(config["local_output_root"] == OUTPUT.relative_to(ROOT).as_posix(), "Unexpected output root")
    require(config["manual_blocks"] == ["control", "flips_hv"], "Two paired blocks required")
    auth = config["authorization"]
    require(
        auth["seed_this_command"] == 29
        and auth["authorized_candidate_runs_this_command"] == 5
        and auth["authorized_control_runs_this_command"] == 5,
        "Exactly ten new runs required",
    )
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
        require(auth[key] is False, f"Not authorized: {key}")
    require(
        config["alert_rule"]
        == {
            "classes": [2, 3],
            "confidence_threshold": 0.5,
            "operator": "OR",
            "decision_uses_ground_truth": False,
            "decision_uses_mask_iou": False,
            "false_alarm_budget": None,
            "keep_allowed": False,
        },
        "Fixed crop-alert endpoint changed",
    )
    gate = read_json(ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json")[
        "current_review_gate"
    ]
    require(
        gate["candidate"] == config["experiment_id"]
        and gate["authorized_seed"] == 29
        and gate["authorized_new_runs"] == 10,
        "Active owner authorization differs",
    )
    require(
        gate["external_access_authorized"] is False and gate["final_event_access_authorized"] is False,
        "Local development scope changed",
    )


def resolved_config(config, fold, condition="flips_hv"):
    require(condition in config["manual_blocks"], "Unknown paired condition")
    resolved = legacy.run_config(config, fold, "control")
    rid = f"{fold['fold_id']}__{condition}__seed29"
    resolved.update(run_id=rid, condition=condition,
                    output_root=(OUTPUT / "runs" / rid).relative_to(ROOT).as_posix())
    resolved["training"]["run_name"] = rid
    resolved["phase11_augmentation"] = dict(config["profile"]) if condition == "flips_hv" else None
    return resolved


def expected_seed29_reference(summary):
    """Argument/timing template only, never counted as a newly trained control."""
    result = copy.deepcopy(summary)
    require(result["training"]["resolved_training_arguments"]["seed"] == 17, "Wrong historical template")
    result["training"]["resolved_training_arguments"]["seed"] = 29
    return result


def preflight(config, guard=lambda: None):
    return runtime.preflight(FLIPS, config, guard, validate_config, runtime.validate_flips_visual, loader_audit,
                             paired_reference=expected_seed29_reference,
                             output=OUTPUT, config_path=CONFIG)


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
        root=ROOT, config_path=CONFIG, cached_only=cached_only,
    )
