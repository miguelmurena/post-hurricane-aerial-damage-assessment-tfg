#!/usr/bin/env python3
"""Run and compare the authorized 30-epoch UAV-P02 seed-17 experiment."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p02_autocontrast import (
    P02LUTRegistry,
    VARIANT_ID,
    apply_autocontrast_luts,
    validate_profile,
)

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p02_autocontrast.json"
BASELINE_CONFIG = ROOT / "configs/yolov8_uav_phase9_baseline.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
BASELINE_VARIABILITY = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/baseline_variability.json"
OUTPUT_ROOT = ROOT / "outputs/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/Y8-UAV-P02-AUTOCONTRAST__autocontrast__seed17"
REPORT_ROOT = ROOT / "reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST"
EVALUATION_IMAGE_ROOT = OUTPUT_ROOT / "evaluation_images"
RUN_ID = "Y8-UAV-P02-AUTOCONTRAST__autocontrast__seed17"
BASELINE_TARGET_ROOT = Path(
    "outputs/yolov8_uav/Y8-UAV-B00/"
    "Y8-UAV-B00__baseline_no_augmentation__seed17/evaluation_targets"
)
BASELINE_TARGET_SHA256 = "9e4d41d000ebb19feefbc6b265e19c4bcf1746340b1381c01a576f578a898884"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_candidate(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    require(config["candidate_id"] == VARIANT_ID, "Scientific run is restricted to P02")
    require(config["control"] == "Y8-UAV-B00", "P02 control changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["timing_epoch_completed"] is True, "P02 timing gate did not pass")
    require(config["timing_authorization_consumed"] is True, "Timing authorization state changed")
    require(config["scientific_training_authorized"] is True, "Scientific run is not authorized")
    require(
        config["scientific_authorization_consumed"] is False, "Scientific authorization was already consumed"
    )
    require(config["scientific_candidate_metrics_may_be_viewed"] is True, "Scientific metrics remain locked")
    require(config["next_candidate_preparation_authorized"] is False, "Next candidate entered P02")
    require(state["current_candidate"]["logical_id"] == VARIANT_ID, "P02 is not current")
    require(
        state["current_candidate"]["scientific_training_authorized"] is True, "State does not authorize science"
    )
    require(
        state["current_candidate"]["scientific_authorization_consumed"] is False,
        "State science authorization was consumed",
    )
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate is unlocked")
    validate_profile(config["profile"])
    registry = P02LUTRegistry(config["profile"])
    require(
        registry.materialized_manifest_sha256 == config["dataset"]["expected_materialized_manifest_sha256"],
        "P02 LUT population changed",
    )
    require(len(registry) == 3242, "P02 LUT count changed")
    return config


def build_run_config(candidate: dict[str, Any]) -> dict[str, Any]:
    baseline = yolo_baseline.load_config(BASELINE_CONFIG)
    run = copy.deepcopy(baseline)
    run.pop("completion", None)
    run.update(
        {
            "experiment_id": VARIANT_ID,
            "run_id": RUN_ID,
            "phase": 11,
            "status": "SCIENTIFIC_RUN_SEED17",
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
                "family": "UAV-P02",
                "control": "Y8-UAV-B00",
                "changed_variable": "registered deterministic global auto-contrast only",
                "hypothesis": candidate["definition"]["hypothesis"],
                "seed": 17,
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
    require(run["phase11_augmentation"] == candidate["profile"], "P02 profile changed")
    require(run["phase11_screen"]["keep_or_definitive_reject_allowed"] is False, "One seed could KEEP")


def validate_inputs(candidate: dict[str, Any]) -> dict[str, Any]:
    run = build_run_config(candidate)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(input_audit["total"] == 3242, "Full P02 population was not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered science")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final event was read")
    return {"run_config": run, "rows": rows, "input_audit": input_audit, "environment": environment}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        require(summary["status"] == "PASS", "Existing P02 evaluation images failed")
        require(summary["samples"] == 972, "P02 evaluation image count changed")
        require(summary["lut_registry_sha256"] == candidate["profile"]["lut_registry_sha256"], "Evaluation LUT changed")
        require(
            len(list(EVALUATION_IMAGE_ROOT.glob("*.png"))) == 972,
            "A P02 evaluation image is missing",
        )
        return summary
    require(not EVALUATION_IMAGE_ROOT.exists(), "Refusing partial P02 evaluation images")
    EVALUATION_IMAGE_ROOT.mkdir(parents=True)
    registry = P02LUTRegistry(candidate["profile"])
    phase7_root = ROOT / Path(candidate["dataset"]["materialized_manifest"]).parent
    aggregate = hashlib.sha256()
    changed = 0
    invalid_nonblack = 0
    for row in validation:
        sample_id = row["sample_id"]
        image_path = phase7_root / row["image_path"]
        validity_path = phase7_root / row["validity_path"]
        with Image.open(image_path) as image:
            b00 = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with Image.open(validity_path) as image:
            valid = np.asarray(image.convert("L"), dtype=np.uint8) > 0
        transformed = apply_autocontrast_luts(b00, valid, registry.luts_for(sample_id))
        changed += int(not np.array_equal(transformed, b00))
        invalid_nonblack += int(np.count_nonzero(transformed[~valid]))
        output_path = EVALUATION_IMAGE_ROOT / f"{sample_id}.png"
        Image.fromarray(transformed, mode="RGB").save(output_path, format="PNG", compress_level=9)
        aggregate.update(sample_id.encode("ascii"))
        aggregate.update(bytes.fromhex(sha256_file(output_path)))
    require(invalid_nonblack == 0, "P02 evaluation invalid RGB is not black")
    summary = {
        "status": "PASS",
        "candidate_id": VARIANT_ID,
        "role": "VALIDATION",
        "samples": len(validation),
        "changed_samples": changed,
        "invalid_rgb_nonblack_values": invalid_nonblack,
        "aggregate_image_sha256": aggregate.hexdigest(),
        "lut_registry_sha256": candidate["profile"]["lut_registry_sha256"],
        "labels_masks_and_validity_changed": False,
        "final_event_references": 0,
        "final_event_source_reads": 0,
    }
    require(summary["samples"] == 972, "P02 evaluation population changed")
    yolo_baseline.write_json(summary_path, summary)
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
    all_scientific_checks = all(summary["checks"].values()) and evaluation_images["status"] == "PASS"
    strong_checks = {
        "equal_source_delta_strictly_above_boundary": deltas["equal_source_macro_f1"] > boundary,
        "at_least_three_nonnegative_sources": sum(value >= 0.0 for value in source_deltas.values()) >= minimum_sources,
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
        "final_event": {
            "name": "Hurricane Laura",
            "references": 0,
            "source_reads": 0,
            "status": "SEALED",
        },
        "next_candidate_prepared": False,
        "next_gate": "CLOSE_P02_WITH_MIGUEL_BEFORE_ANY_NEXT_CANDIDATE",
    }
    yolo_baseline.write_json(OUTPUT_ROOT / "comparison_to_b00_seed17.json", comparison)
    sanitized = copy.deepcopy(comparison)
    sanitized["selected_checkpoint"] = {
        "epoch": comparison["selected_checkpoint"]["epoch"],
        "confidence_threshold": comparison["selected_checkpoint"]["confidence_threshold"],
        "sha256": comparison["selected_checkpoint"]["sha256"],
        "ultralytics_best_pt_used_for_selection": comparison["selected_checkpoint"][
            "ultralytics_best_pt_used_for_selection"
        ],
    }
    yolo_baseline.write_json(REPORT_ROOT / "comparison_to_b00_seed17.json", sanitized)
    return comparison


def run_scientific(candidate: dict[str, Any]) -> dict[str, Any]:
    validated = validate_inputs(candidate)
    run = validated["run_config"]
    rows = validated["rows"]
    input_audit = validated["input_audit"]
    environment = validated["environment"]
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    evaluation_images = prepare_evaluation_images(candidate, rows)
    input_audit = copy.deepcopy(input_audit)
    input_audit["p02_evaluation_preprocessing"] = evaluation_images
    yolo_baseline.write_json(OUTPUT_ROOT / "authorization_snapshot.json", candidate["scientific_authorization"])
    yolo_baseline.write_json(OUTPUT_ROOT / "input_audit.json", input_audit)
    yolo_baseline.write_json(OUTPUT_ROOT / "resolved_scientific_config.json", run)
    yolo_baseline.write_json(OUTPUT_ROOT / "environment.json", environment)
    training = yolo_baseline.run_training(run, OUTPUT_ROOT, input_audit)
    summary = yolo_baseline.run_evaluation(run, OUTPUT_ROOT, rows, input_audit, training)
    comparison = compare_to_b00(summary, evaluation_images)
    return {
        "status": "PASS",
        "candidate_id": VARIANT_ID,
        "decision": comparison["decision"],
        "selected_epoch": comparison["selected_checkpoint"]["epoch"],
        "selected_confidence_threshold": comparison["selected_checkpoint"]["confidence_threshold"],
        "scientific_epochs_completed": training["epochs_completed"],
        "next_candidate_prepared": False,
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
            "samples": validated["input_audit"]["total"],
            "epochs_started": 0,
            "scientific_epochs_authorized": 30,
        }
    else:
        result = run_scientific(candidate)
    logger.info(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
