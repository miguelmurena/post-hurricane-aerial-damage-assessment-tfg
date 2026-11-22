#!/usr/bin/env python3
"""Run and compare the authorized 30-epoch UAV-P04 v2 seed-17 experiment."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    from scripts import run_yolov8_uav_phase9_baseline as shared
    from scripts.yolov8_uav_phase11_p04_mask import (
        PROTOCOL_VERSION,
        VARIANT_ID,
        apply_masked_building,
        building_mask_from_yolo_label,
        validate_profile,
    )
except ImportError:  # Support ``python scripts/...py``.
    import run_yolov8_uav_phase9_baseline as shared
    from yolov8_uav_phase11_p04_mask import (
        PROTOCOL_VERSION,
        VARIANT_ID,
        apply_masked_building,
        building_mask_from_yolo_label,
        validate_profile,
    )


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p04_mask.json"
BASELINE_CONFIG = ROOT / "configs/yolov8_uav_phase9_baseline.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
BASELINE_VARIABILITY = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/baseline_variability.json"
OUTPUT_ROOT = ROOT / "outputs/yolov8_uav/Y8-UAV-P04-MASK/Y8-UAV-P04-MASK__mask__seed17"
REPORT_ROOT = ROOT / "reports/yolov8_uav/Y8-UAV-P04-MASK"
EVALUATION_IMAGE_ROOT = OUTPUT_ROOT / "evaluation_images"
RUN_ID = "Y8-UAV-P04-MASK__mask__seed17"
BASELINE_TARGET_ROOT = Path(
    "outputs/yolov8_uav/Y8-UAV-B00/"
    "Y8-UAV-B00__baseline_no_augmentation__seed17/evaluation_targets"
)
BASELINE_TARGET_SHA256 = "9e4d41d000ebb19feefbc6b265e19c4bcf1746340b1381c01a576f578a898884"
REQUIRED_EVIDENCE = {
    "no_training_audit.json": "97a307df78cedb2438729b140d4052928d178c42c1dc7193905b3272822f2135",
    "loader_integration_audit.json": "9001a6db0a75994f7d17b4614870fed96bbf81106b646a37f4c3313ed22da858",
    "timing_attempt_01_failure.json": "3d4b2da3341fbf03f12e396942bc585bada3cbc889b38b69d7e75d3a8b997683",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_evidence() -> None:
    for filename, expected_sha256 in REQUIRED_EVIDENCE.items():
        path = REPORT_ROOT / filename
        require(path.is_file(), f"Required P04 evidence is missing: {filename}")
        require(
            sha256_file(path) == expected_sha256,
            f"Required P04 evidence changed: {filename}",
        )
    failure = json.loads(
        (REPORT_ROOT / "timing_attempt_01_failure.json").read_text(encoding="utf-8")
    )
    require(failure["status"] == "BLOCKED_BEFORE_EPOCH", "P04 timing failure status changed")
    require(failure["epoch_started"] is False, "A P04 timing epoch was recorded")
    require(failure["checkpoints_created"] == 0, "A P04 timing checkpoint was recorded")
    require(
        not (REPORT_ROOT / "timing_epoch.json").exists(),
        "A P04 timing result exists despite the authorized timing bypass",
    )


def validate_existing_output_state() -> None:
    comparison = REPORT_ROOT / "comparison_to_b00_seed17.json"
    require(not comparison.exists(), "P04 scientific result already exists; refusing a repeat")
    run_dir = OUTPUT_ROOT / "training" / RUN_ID
    completion_path = OUTPUT_ROOT / "training_complete.json"
    if run_dir.exists():
        require(
            completion_path.is_file(),
            "An incomplete P04 scientific training directory exists; do not rerun",
        )
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        require(completion.get("status") == "PASS", "Existing P04 training did not pass")
        require(completion.get("run_id") == RUN_ID, "Existing P04 training run changed")
        require(completion.get("epochs_completed") == 30, "Existing P04 training is not complete")
        require(
            completion.get("epoch_checkpoint_count") == 30,
            "Existing P04 checkpoint grid is incomplete",
        )
    else:
        require(
            not completion_path.exists(),
            "P04 completion record exists without its training directory",
        )


def load_candidate(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    require(config["candidate_id"] == VARIANT_ID, "Scientific run is restricted to P04")
    require(config["control"] == "Y8-UAV-B00", "P04 control changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(
        config["transform_protocol_version"] == PROTOCOL_VERSION,
        "P04 transform protocol changed",
    )
    require(
        config["status"]
        == "SCIENTIFIC_RUN_SEED17_AUTHORIZED_TIMING_BYPASS_NOT_STARTED",
        "P04 scientific status changed",
    )
    require(config["timing_epoch_completed"] is False, "Unexpected P04 timing completion")
    require(config["timing_epoch_authorized"] is False, "A P04 timing retry entered science")
    require(config["timing_authorization_consumed"] is True, "Timing attempt state changed")
    require(config["scientific_training_authorized"] is True, "Scientific run is not authorized")
    require(
        config["scientific_authorization_consumed"] is False,
        "Scientific authorization was already consumed",
    )
    require(
        config["scientific_candidate_metrics_may_be_viewed"] is True,
        "Scientific metrics remain locked",
    )
    require(config["candidate_metrics_may_be_viewed"] is False, "Timing metrics were unlocked")
    require(
        config["next_candidate_preparation_authorized"] is False,
        "A later candidate entered P04 science",
    )
    authorization = config["scientific_authorization"]
    require(authorization["approved_by"] == "Miguel", "Scientific approver changed")
    require(authorization["approval_date"] == "2026-08-15", "Scientific approval date changed")
    require(authorization["epochs"] == 30, "Scientific epoch authorization changed")
    require(authorization["seed"] == 17, "Scientific seed authorization changed")
    require(authorization["timing_bypass_authorized"] is True, "Timing bypass is not authorized")
    require(authorization["later_seed_authorized"] is False, "A later seed entered P04")
    require(
        authorization["later_p04_candidate_authorized"] is False,
        "A later P04 candidate entered science",
    )
    require(
        authorization["final_event_access_authorized"] is False,
        "Final-event access entered P04",
    )
    require(authorization["one_seed_keep_allowed"] is False, "One seed could produce KEEP")
    current = state["current_candidate"]
    require(current["logical_id"] == VARIANT_ID, "P04 is not current")
    require(
        state["status"]
        == "P04_MASK_V2_SCIENTIFIC_SEED17_AUTHORIZED_TIMING_BYPASS_NOT_STARTED",
        "State P04 status changed",
    )
    require(current["scientific_training_authorized"] is True, "State does not authorize science")
    require(
        current["scientific_authorization_consumed"] is False,
        "State science authorization was consumed",
    )
    require(current["allowed_scientific_epochs"] == 30, "State scientific epochs changed")
    require(current["allowed_scientific_seed"] == 17, "State scientific seed changed")
    require(
        current["scientific_authorization"]["timing_bypass_authorized"] is True,
        "State does not authorize timing bypass",
    )
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate is unlocked")
    validate_profile(config["profile"])
    validate_evidence()
    validate_existing_output_state()
    return config


def build_run_config(candidate: dict[str, Any]) -> dict[str, Any]:
    baseline = shared.load_config(BASELINE_CONFIG)
    run = copy.deepcopy(baseline)
    run.pop("completion", None)
    run.update(
        {
            "experiment_id": VARIANT_ID,
            "run_id": RUN_ID,
            "phase": 11,
            "status": "SCIENTIFIC_RUN_SEED17_TIMING_BYPASS",
            "dataset_summary": candidate["dataset"]["dataset_summary"],
            "materialized_manifest": candidate["dataset"]["materialized_manifest"],
            "dataset_yaml": candidate["dataset"]["dataset_yaml"],
            "expected_dataset_sha256": candidate["dataset"]["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": candidate["dataset"]["expected_effective_assignment_sha256"],
            "expected_materialized_manifest_sha256": candidate["dataset"]["expected_materialized_manifest_sha256"],
            "output_root": str(OUTPUT_ROOT),
            "sanitized_report_root": str(REPORT_ROOT),
            "evaluation_image_root": str(EVALUATION_IMAGE_ROOT),
            "phase11_augmentation": copy.deepcopy(candidate["profile"]),
            "phase11_screen": {
                "candidate_id": VARIANT_ID,
                "family": "UAV-P04",
                "control": "Y8-UAV-B00",
                "changed_variable": "registered deterministic black polygon exterior only",
                "hypothesis": candidate["definition"]["hypothesis"],
                "seed": 17,
                "timing_bypass_authorized": True,
                "decision_label": "PENDING_SCIENTIFIC_EVALUATION",
                "keep_or_definitive_reject_allowed": False,
                "next_candidate_preparation_authorized": False,
            },
        }
    )
    run["training"]["run_name"] = RUN_ID
    validate_run_config(candidate, baseline, run)
    run["evaluation"]["target_rasterization"].update(
        {
            "reference_root": str(BASELINE_TARGET_ROOT),
            "required_combined_mask_sha256": BASELINE_TARGET_SHA256,
        }
    )
    return run


def validate_run_config(
    candidate: dict[str, Any], baseline: dict[str, Any], run: dict[str, Any]
) -> None:
    require(run["experiment_id"] == VARIANT_ID, "Unexpected scientific candidate")
    require(run["phase"] == 11, "Scientific phase changed")
    for key in ("weights", "environment", "evaluation", "final_event_seal"):
        require(run[key] == baseline[key], f"B00 control changed: {key}")
    require(run["expected_counts"] == baseline["expected_counts"], "Population changed")
    require(run["training"]["epochs"] == 30, "Scientific run must use 30 epochs")
    require(run["training"]["imgsz"] == 96, "B00 input size changed")
    require(run["training"]["batch"] == 16, "B00 batch changed")
    require(run["training"]["workers"] == 0, "Worker policy changed")
    require(run["training"]["seed"] == 17, "Scientific seed changed")
    require(run["training"]["amp"] is False, "AMP changed")
    require(run["training"]["deterministic"] is True, "Determinism changed")
    require(run["training"]["patience"] == 0, "Early stopping entered science")
    require(run["training"]["save_period"] == 1, "Checkpoint schedule changed")
    require(
        all(float(value) == 0.0 for value in run["training"]["augmentation"].values()),
        "Unregistered augmentation entered science",
    )
    require(run["phase11_augmentation"] == candidate["profile"], "P04 profile changed")
    require(
        shared.augmentation_profile(run) == candidate["profile"],
        "Shared trainer did not register the exact P04 v2 profile",
    )
    require(run["phase11_screen"]["timing_bypass_authorized"] is True, "Timing bypass changed")
    require(
        run["phase11_screen"]["keep_or_definitive_reject_allowed"] is False,
        "One seed could KEEP",
    )


def validate_inputs(candidate: dict[str, Any]) -> dict[str, Any]:
    run = build_run_config(candidate)
    rows, input_audit = shared.validate_inputs(run)
    environment = shared.environment_record(run)
    shared.validate_environment(run, environment)
    require(input_audit["total"] == 3242, "Full P04 population was not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered science")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final event was read")
    return {"run_config": run, "rows": rows, "input_audit": input_audit, "environment": environment}


def prepare_evaluation_images(
    candidate: dict[str, Any], rows: list[dict[str, str]]
) -> dict[str, Any]:
    validation = sorted(
        (row for row in rows if row["future_split"] == "VALIDATION"),
        key=lambda row: row["sample_id"],
    )
    summary_path = EVALUATION_IMAGE_ROOT / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        require(summary["status"] == "PASS", "Existing P04 evaluation images failed")
        require(summary["samples"] == 972, "P04 evaluation image count changed")
        require(
            summary["transform_protocol_version"] == PROTOCOL_VERSION,
            "Evaluation transform changed",
        )
        require(
            len(list(EVALUATION_IMAGE_ROOT.glob("*.png"))) == 972,
            "A P04 evaluation image is missing",
        )
        return summary
    require(not EVALUATION_IMAGE_ROOT.exists(), "Refusing partial P04 evaluation images")
    EVALUATION_IMAGE_ROOT.mkdir(parents=True)
    phase7_root = ROOT / Path(candidate["dataset"]["materialized_manifest"]).parent
    aggregate = hashlib.sha256()
    changed = 0
    invalid_nonblack = 0
    exterior_nonblack = 0
    building_max_abs_difference = 0
    for row in validation:
        sample_id = row["sample_id"]
        image_path = phase7_root / row["image_path"]
        validity_path = phase7_root / row["validity_path"]
        label_path = phase7_root / row["label_path"]
        require(sha256_file(label_path) == row["label_sha256"], "P04 evaluation label changed")
        with Image.open(image_path) as image:
            b00 = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with Image.open(validity_path) as image:
            valid = np.asarray(image.convert("L"), dtype=np.uint8) > 0
        building = building_mask_from_yolo_label(
            label_path.read_text(encoding="utf-8"), size=b00.shape[0]
        )
        transformed = apply_masked_building(b00, valid, building)
        changed += int(not np.array_equal(transformed, b00))
        invalid_nonblack += int(np.count_nonzero(transformed[~valid]))
        exterior_nonblack += int(np.count_nonzero(transformed[valid & ~building]))
        if np.any(valid & building):
            delta = np.abs(
                transformed[valid & building].astype(np.int16)
                - b00[valid & building].astype(np.int16)
            )
            building_max_abs_difference = max(
                building_max_abs_difference, int(delta.max(initial=0))
            )
        output_path = EVALUATION_IMAGE_ROOT / f"{sample_id}.png"
        Image.fromarray(transformed, mode="RGB").save(
            output_path, format="PNG", compress_level=9
        )
        aggregate.update(sample_id.encode("ascii"))
        aggregate.update(bytes.fromhex(sha256_file(output_path)))
    require(invalid_nonblack == 0, "P04 evaluation invalid RGB is not black")
    require(exterior_nonblack == 0, "P04 evaluation exterior is not black")
    require(building_max_abs_difference == 0, "P04 evaluation building RGB changed")
    summary = {
        "status": "PASS",
        "candidate_id": VARIANT_ID,
        "role": "VALIDATION",
        "samples": len(validation),
        "changed_samples": changed,
        "invalid_rgb_nonblack_values": invalid_nonblack,
        "exterior_nonblack_values": exterior_nonblack,
        "building_rgb_maximum_absolute_difference": building_max_abs_difference,
        "aggregate_image_sha256": aggregate.hexdigest(),
        "transform_protocol_version": PROTOCOL_VERSION,
        "building_support": candidate["profile"]["building_support"],
        "pixel_application_stage": candidate["profile"]["pixel_application_stage"],
        "labels_masks_and_validity_changed": False,
        "final_event_references": 0,
        "final_event_source_reads": 0,
    }
    require(summary["samples"] == 972, "P04 evaluation population changed")
    shared.write_json(summary_path, summary)
    return summary


def candidate_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    pooled = summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"]
    source = {
        name: values["damage_and_ignore_aware_segmentation"]["macro_f1"]
        for name, values in summary["metrics"]["by_source"].items()
    }
    return {
        "equal_source_macro_f1": float(np.mean(list(source.values()))),
        "source_macro_f1": source,
        "pooled_macro_f1": pooled["macro_f1"],
        "pooled_weighted_f1": pooled["weighted_f1"],
        "balanced_accuracy": pooled["balanced_accuracy"],
        "building_coverage": pooled["building_coverage"],
        "missed_building_rate": pooled["missed_building_rate"],
        "combined_major_destroyed_recall": pooled["combined_major_destroyed_recall"],
        "major_recall": pooled["class_metrics"]["major damage"]["recall"],
        "destroyed_recall": pooled["class_metrics"]["destroyed"]["recall"],
        "dangerous_false_negative_count": pooled["dangerous_false_negative_count"],
        "ignore_aware_dice": pooled["ignore_aware_dice"],
        "ignore_aware_foreground_mean_iou": pooled["ignore_aware_foreground_mean_iou"],
        "ignore_aware_mask_map50_95": summary["metrics"]["pooled"]["ignore_aware_mask_detection"]["map50_95"],
        "class_metrics": pooled["class_metrics"],
        "confusion_matrix": pooled["confusion_matrix"],
        "confusion_matrix_columns": pooled["confusion_matrix_columns"],
    }


def compare_to_b00(summary: dict[str, Any], evaluation_images: dict[str, Any]) -> dict[str, Any]:
    variability = json.loads(BASELINE_VARIABILITY.read_text(encoding="utf-8"))
    baseline = variability["seed17_reference"]
    candidate = candidate_metrics(summary)
    source_deltas = {
        source: candidate["source_macro_f1"][source] - baseline["source_macro_f1"][source]
        for source in sorted(baseline["source_macro_f1"])
    }
    deltas = {
        key: candidate[key] - baseline[key]
        for key in (
            "equal_source_macro_f1",
            "pooled_macro_f1",
            "pooled_weighted_f1",
            "balanced_accuracy",
            "building_coverage",
            "combined_major_destroyed_recall",
            "major_recall",
            "destroyed_recall",
            "ignore_aware_dice",
            "ignore_aware_foreground_mean_iou",
            "ignore_aware_mask_map50_95",
        )
    }
    deltas["dangerous_false_negative_count"] = (
        candidate["dangerous_false_negative_count"]
        - baseline["dangerous_false_negative_count"]
    )
    boundary = variability["decision_boundaries"][
        "strong_improvement_equal_source_macro_f1_delta_strictly_greater_than"
    ]
    minimum_sources = variability["decision_boundaries"][
        "minimum_nonnegative_source_count_for_strong_improvement"
    ]
    severe_limit = variability["decision_boundaries"]["maximum_major_recall_drop"]
    all_scientific_checks = (
        all(summary["checks"].values()) and evaluation_images["status"] == "PASS"
    )
    strong_checks = {
        "equal_source_delta_strictly_above_boundary": deltas["equal_source_macro_f1"] > boundary,
        "at_least_three_nonnegative_sources": sum(
            value >= 0.0 for value in source_deltas.values()
        )
        >= minimum_sources,
        "major_recall_drop_within_0p05": deltas["major_recall"] >= -severe_limit,
        "destroyed_recall_drop_within_0p05": deltas["destroyed_recall"] >= -severe_limit,
        "all_scientific_checks_pass": all_scientific_checks,
    }
    reject_checks = {
        "equal_source_delta_strictly_below_negative_boundary": deltas["equal_source_macro_f1"] < -boundary,
        "major_recall_does_not_improve_by_0p05": deltas["major_recall"] < 0.05,
        "destroyed_recall_does_not_improve_by_0p05": deltas["destroyed_recall"] < 0.05,
        "dangerous_false_negatives_do_not_decrease": deltas["dangerous_false_negative_count"] >= 0,
        "all_scientific_checks_pass": all_scientific_checks,
    }
    if all(strong_checks.values()):
        decision = "NEEDS FULL DATA — STRONG IMPROVEMENT"
    elif all(reject_checks.values()):
        decision = "REJECT"
    else:
        decision = "NEEDS FULL DATA — INCONCLUSIVE"
    comparison = {
        "status": "PASS",
        "candidate_id": VARIANT_ID,
        "canonical_alias": "Y8-UAV-P09-BLACK",
        "transform_protocol_version": PROTOCOL_VERSION,
        "control": "Y8-UAV-B00",
        "seed": 17,
        "decision": decision,
        "keep_allowed": False,
        "historical_cnn_decision_preserved": "REJECT",
        "claim_boundary": "within-source development validation only",
        "selected_checkpoint": summary["selected_checkpoint"],
        "candidate_metrics": candidate,
        "baseline_seed17_metrics": baseline,
        "candidate_minus_b00": deltas,
        "source_macro_f1_deltas": source_deltas,
        "decision_boundary": boundary,
        "strong_improvement_checks": strong_checks,
        "large_deterioration_reject_checks": reject_checks,
        "evaluation_preprocessing": evaluation_images,
        "scientific_checks": summary["checks"],
        "timing_bypass": {
            "authorized": True,
            "candidate_specific_timing_result_available": False,
            "failed_attempt_report": "reports/yolov8_uav/Y8-UAV-P04-MASK/timing_attempt_01_failure.json",
        },
        "final_event": {
            "name": "Hurricane Laura",
            "references": 0,
            "source_reads": 0,
            "status": "SEALED",
        },
        "next_candidate_prepared": False,
        "next_gate": "CLOSE_P04_WITH_MIGUEL_BEFORE_ANY_LATER_SEED_OR_CANDIDATE",
    }
    shared.write_json(OUTPUT_ROOT / "comparison_to_b00_seed17.json", comparison)
    sanitized = copy.deepcopy(comparison)
    sanitized["selected_checkpoint"] = {
        "epoch": comparison["selected_checkpoint"]["epoch"],
        "confidence_threshold": comparison["selected_checkpoint"]["confidence_threshold"],
        "sha256": comparison["selected_checkpoint"]["sha256"],
        "ultralytics_best_pt_used_for_selection": comparison["selected_checkpoint"][
            "ultralytics_best_pt_used_for_selection"
        ],
    }
    shared.write_json(REPORT_ROOT / "comparison_to_b00_seed17.json", sanitized)
    return comparison


def run_scientific(candidate: dict[str, Any]) -> dict[str, Any]:
    validated = validate_inputs(candidate)
    run = validated["run_config"]
    rows = validated["rows"]
    input_audit = copy.deepcopy(validated["input_audit"])
    environment = validated["environment"]
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    evaluation_images = prepare_evaluation_images(candidate, rows)
    input_audit["p04_evaluation_preprocessing"] = evaluation_images
    shared.write_json(OUTPUT_ROOT / "authorization_snapshot.json", candidate["scientific_authorization"])
    shared.write_json(OUTPUT_ROOT / "input_audit.json", input_audit)
    shared.write_json(OUTPUT_ROOT / "resolved_scientific_config.json", run)
    shared.write_json(OUTPUT_ROOT / "environment.json", environment)
    training = shared.run_training(run, OUTPUT_ROOT, input_audit)
    summary = shared.run_evaluation(run, OUTPUT_ROOT, rows, input_audit, training)
    comparison = compare_to_b00(summary, evaluation_images)
    report_summary = REPORT_ROOT / "summary.json"
    report_comparison = REPORT_ROOT / "comparison_to_b00_seed17.json"
    deltas = comparison["candidate_minus_b00"]
    return {
        "status": "PASS",
        "candidate_id": VARIANT_ID,
        "canonical_alias": "Y8-UAV-P09-BLACK",
        "transform_protocol_version": PROTOCOL_VERSION,
        "decision": comparison["decision"],
        "scientific_epochs_completed": training["epochs_completed"],
        "selected_epoch": comparison["selected_checkpoint"]["epoch"],
        "selected_confidence_threshold": comparison["selected_checkpoint"]["confidence_threshold"],
        "equal_source_macro_f1": comparison["candidate_metrics"]["equal_source_macro_f1"],
        "equal_source_macro_f1_delta": deltas["equal_source_macro_f1"],
        "pooled_macro_f1": comparison["candidate_metrics"]["pooled_macro_f1"],
        "pooled_macro_f1_delta": deltas["pooled_macro_f1"],
        "major_recall_delta": deltas["major_recall"],
        "destroyed_recall_delta": deltas["destroyed_recall"],
        "dangerous_false_negative_delta": deltas["dangerous_false_negative_count"],
        "nonnegative_source_count": sum(
            value >= 0.0 for value in comparison["source_macro_f1_deltas"].values()
        ),
        "all_scientific_checks_pass": all(comparison["scientific_checks"].values()),
        "timing_bypass_authorized": True,
        "keep_allowed": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "next_candidate_prepared": False,
        "summary_report": str(report_summary.relative_to(ROOT)),
        "summary_report_sha256": sha256_file(report_summary),
        "comparison_report": str(report_comparison.relative_to(ROOT)),
        "comparison_report_sha256": sha256_file(report_comparison),
        "next_gate": "CLOSE_P04_WITH_MIGUEL_BEFORE_ANY_LATER_SEED_OR_CANDIDATE",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("validate", "all"), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidate = load_candidate(args.config)
    if args.stage == "validate":
        validated = validate_inputs(candidate)
        result = {
            "status": "PASS",
            "candidate_id": VARIANT_ID,
            "transform_protocol_version": PROTOCOL_VERSION,
            "samples": validated["input_audit"]["total"],
            "train": validated["input_audit"]["counts"]["TRAIN"],
            "validation": validated["input_audit"]["counts"]["VALIDATION"],
            "epochs_started": 0,
            "model_loaded": False,
            "scientific_epochs_authorized": 30,
            "seed_authorized": 17,
            "timing_bypass_authorized": True,
            "later_seed_authorized": False,
            "next_candidate_preparation_authorized": False,
            "laura_references": 0,
            "laura_source_reads": 0,
        }
        print("P04_SCIENTIFIC_PREFLIGHT_BEGIN")
        print(json.dumps(result, indent=2, sort_keys=True))
        print("P04_SCIENTIFIC_PREFLIGHT_END")
        return
    result = run_scientific(candidate)
    print("P04_SCIENTIFIC_HANDOFF_BEGIN")
    print(json.dumps(result, indent=2, sort_keys=True))
    print("P04_SCIENTIFIC_HANDOFF_END")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        failure = {
            "status": "FAIL",
            "candidate_id": VARIANT_ID,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "rerun_authorized": False,
            "instruction": "DO_NOT_RERUN_RETURN_THIS_BLOCK",
        }
        print("P04_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        print(json.dumps(failure, indent=2, sort_keys=True))
        print("P04_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
