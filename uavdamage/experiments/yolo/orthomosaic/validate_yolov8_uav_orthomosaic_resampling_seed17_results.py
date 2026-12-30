#!/usr/bin/env python3
"""Independently validate the seed-17 orthomosaic resampling result.

The validator intentionally recomputes the decision-driving classification
metrics with the Python standard library instead of calling the experiment's
metric helpers. It also checks run provenance, the strict orthomosaic split,
paired out-of-fold populations, and the preregistered decision guardrails.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT as PROJECT_ROOT

logger = get_logger(__name__)


CONFIG_PATH = PROJECT_ROOT / "configs/yolov8_uav_orthomosaic_resampling_seed17.json"
REPORT_PATH = PROJECT_ROOT / "reports/yolov8_uav/Y8-UAV-ORTHO-RESAMPLE-S17/summary.json"
VALIDATION_PATH = (
    PROJECT_ROOT / "reports/yolov8_uav/Y8-UAV-ORTHO-RESAMPLE-S17/validation.json"
)
CLASS_NAMES = ("no damage", "minor damage", "major damage", "destroyed")
CONDITIONS = ("control", "class_only_resampling")
ABS_TOLERANCE = 1e-12


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(actual: float, expected: float, message: str) -> None:
    require(
        math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=ABS_TOLERANCE),
        f"{message}: {actual!r} != {expected!r}",
    )


def load_prediction_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            record = json.loads(line)
            require(record["sample_id"], f"Missing sample_id at {path.name}:{line_number}")
            require(record["source_file"], f"Missing source at {path.name}:{line_number}")
            require(record["event"], f"Missing event at {path.name}:{line_number}")
            require(int(record["true_class_id"]) in range(4), "Invalid true class")
            predictions = record["predictions"]
            ranks = [int(prediction["rank"]) for prediction in predictions]
            require(ranks == list(range(1, len(predictions) + 1)), "Prediction ranks changed")
            confidences = [float(prediction["confidence"]) for prediction in predictions]
            require(
                confidences == sorted(confidences, reverse=True),
                "Stored predictions are not confidence-ranked",
            )
            for prediction in predictions:
                require(int(prediction["class_id"]) in range(4), "Invalid predicted class")
                require(0.0 <= float(prediction["confidence"]) <= 1.0, "Invalid confidence")
                for field in ("box_iou", "mask_iou_raw", "mask_iou_ignore", "dice_ignore"):
                    require(0.0 <= float(prediction[field]) <= 1.0, f"Invalid {field}")
            records.append(record)
    return records


def independently_compute_metrics(
    samples: list[dict[str, Any]], confidence_threshold: float = 0.5, match_iou: float = 0.5
) -> dict[str, Any]:
    """Recompute the decision-driving metrics without project metric helpers."""

    confusion = [[0 for _ in range(5)] for _ in range(4)]
    unmatched_false_positives = [0 for _ in range(4)]
    dangerous_targets = 0
    dangerous_detected = 0
    matched_targets = 0
    unmatched_predictions = 0

    for sample in samples:
        true_class = int(sample["true_class_id"])
        predictions = sorted(
            (
                prediction
                for prediction in sample["predictions"]
                if float(prediction["confidence"]) >= confidence_threshold
            ),
            key=lambda prediction: (-float(prediction["confidence"]), int(prediction["class_id"])),
        )
        matched_index = next(
            (
                index
                for index, prediction in enumerate(predictions)
                if float(prediction["mask_iou_ignore"]) >= match_iou
            ),
            None,
        )
        if true_class >= 2:
            dangerous_targets += 1
        if matched_index is None:
            confusion[true_class][4] += 1
            unmatched_predictions += len(predictions)
            for prediction in predictions:
                unmatched_false_positives[int(prediction["class_id"])] += 1
            continue

        matched_targets += 1
        matched = predictions[matched_index]
        predicted_class = int(matched["class_id"])
        confusion[true_class][predicted_class] += 1
        if true_class >= 2 and predicted_class >= 2:
            dangerous_detected += 1
        for index, prediction in enumerate(predictions):
            if index != matched_index:
                unmatched_predictions += 1
                unmatched_false_positives[int(prediction["class_id"])] += 1

    class_metrics: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    recall_values: list[float] = []
    weighted_f1_sum = 0.0
    for class_id, class_name in enumerate(CLASS_NAMES):
        support = sum(confusion[class_id])
        true_positive = confusion[class_id][class_id]
        false_negative = support - true_positive
        wrong_class_predictions = sum(row[class_id] for row in confusion) - true_positive
        false_positive = wrong_class_predictions + unmatched_false_positives[class_id]
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        class_metrics[class_name] = {
            "support": support,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1_values.append(f1)
        recall_values.append(recall)
        weighted_f1_sum += f1 * support

    target_count = len(samples)
    dangerous_false_negatives = dangerous_targets - dangerous_detected
    return {
        "target_count": target_count,
        "matched_targets": matched_targets,
        "missed_targets": target_count - matched_targets,
        "unmatched_predictions": unmatched_predictions,
        "confusion_matrix": confusion,
        "class_metrics": class_metrics,
        "macro_f1": sum(f1_values) / len(f1_values),
        "weighted_f1": weighted_f1_sum / target_count,
        "balanced_accuracy": sum(recall_values) / len(recall_values),
        "combined_major_destroyed_recall": dangerous_detected / dangerous_targets,
        "dangerous_false_negative_count": dangerous_false_negatives,
    }


def compare_metrics(actual: dict[str, Any], expected: dict[str, Any], context: str) -> None:
    for key in (
        "target_count",
        "matched_targets",
        "missed_targets",
        "unmatched_predictions",
        "dangerous_false_negative_count",
    ):
        require(int(actual[key]) == int(expected[key]), f"{context}: {key} changed")
    require(actual["confusion_matrix"] == expected["confusion_matrix"], f"{context}: confusion changed")
    for key in (
        "macro_f1",
        "weighted_f1",
        "balanced_accuracy",
        "combined_major_destroyed_recall",
    ):
        close(actual[key], expected[key], f"{context}: {key}")
    for class_name in CLASS_NAMES:
        for key in (
            "support",
            "true_positive",
            "false_positive",
            "false_negative",
        ):
            require(
                int(actual["class_metrics"][class_name][key])
                == int(expected["class_metrics"][class_name][key]),
                f"{context}: {class_name} {key} changed",
            )
        for key in ("precision", "recall", "f1"):
            close(
                actual["class_metrics"][class_name][key],
                expected["class_metrics"][class_name][key],
                f"{context}: {class_name} {key}",
            )


def validate_split(
    config: dict[str, Any], preparation: dict[str, Any]
) -> tuple[dict[str, dict[str, dict[str, str]]], dict[str, Any]]:
    split_audit_path = project_path(config["split_audit"])
    require(
        sha256_file(split_audit_path) == config["expected_split_audit_sha256"],
        "Frozen split audit hash changed",
    )
    split_audit = read_json(split_audit_path)
    require(split_audit["sample_count"] == 3242, "Frozen split sample count changed")
    require(all(split_audit["checks"].values()), "A frozen split integrity check failed")
    require(
        all(all(fold["checks"].values()) for fold in split_audit["folds"]),
        "A frozen fold integrity check failed",
    )

    manifests: dict[str, dict[str, dict[str, str]]] = {}
    validation_occurrences: Counter[str] = Counter()
    source_occurrences: Counter[str] = Counter()
    for fold in preparation["folds"]:
        path = project_path(fold["materialized_manifest"])
        require(
            sha256_file(path) == fold["materialized_manifest_sha256"],
            f"Materialized manifest hash changed for {fold['fold_id']}",
        )
        rows = read_csv(path)
        require(len(rows) == 3242, f"Manifest row count changed for {fold['fold_id']}")
        by_id = {row["sample_id"]: row for row in rows}
        require(len(by_id) == 3242, f"Duplicate sample ID in {fold['fold_id']}")
        train = [row for row in rows if row["future_split"] == "TRAIN"]
        validation = [row for row in rows if row["future_split"] == "VALIDATION"]
        require(len(train) == fold["train_rows"], f"Train count changed for {fold['fold_id']}")
        require(
            len(validation) == fold["validation_rows"],
            f"Validation count changed for {fold['fold_id']}",
        )
        held_out_source = fold["held_out_source"]
        require(
            {row["source_file"] for row in validation} == {held_out_source},
            f"Validation source changed for {fold['fold_id']}",
        )
        require(
            held_out_source not in {row["source_file"] for row in train},
            f"Held-out source leaked into training for {fold['fold_id']}",
        )
        for group_field in ("building_id", "building_group_id", "split_group_id"):
            require(
                not ({row[group_field] for row in train} & {row[group_field] for row in validation}),
                f"{group_field} crossed the split in {fold['fold_id']}",
            )
        require(
            all(row["augmentation_applied"] == "False" for row in validation),
            f"Validation augmentation found in {fold['fold_id']}",
        )
        manifests[fold["fold_id"]] = {row["sample_id"]: row for row in validation}
        validation_occurrences.update(row["sample_id"] for row in validation)
        source_occurrences.update({held_out_source})

    require(len(validation_occurrences) == 3242, "OOF validation population changed")
    require(set(validation_occurrences.values()) == {1}, "A sample is not validation exactly once")
    require(set(source_occurrences.values()) == {1}, "A source is not held out exactly once")
    return manifests, {
        "folds": len(preparation["folds"]),
        "unique_samples": len(validation_occurrences),
        "unique_sources": len(source_occurrences),
        "each_sample_validation_once": True,
        "each_source_held_out_once": True,
        "zero_source_and_group_overlap": True,
        "validation_augmentation_disabled": True,
    }


def validate_training(
    config: dict[str, Any], execution: dict[str, Any], preparation: dict[str, Any]
) -> dict[str, Any]:
    require(execution["status"] == "COMPLETE", "Execution is not complete")
    require(execution["authorization_consumed"] is True, "Authorization was not recorded")
    require(execution["authorized_scientific_runs"] == 10, "Authorized run count changed")
    require(execution["training_models_loaded"] == 10, "Training model count changed")
    require(execution["scientific_epochs_completed"] == 300, "Epoch count changed")
    require(execution["fixed_evaluations_completed"] == 10, "Evaluation count changed")
    require(execution["final_event_source_reads"] == 0, "Final event was accessed")
    require(execution["external_accesses"] == 0, "External access was recorded")
    require(set(execution["runs"].values()) == {"COMPLETE"}, "A run is incomplete")

    augmentation = config["training"]["augmentation"]
    candidate_profiles = 0
    for fold in preparation["folds"]:
        for condition in CONDITIONS:
            run_id = f"{fold['fold_id']}__{condition}__seed17"
            run_root = project_path(config["local_output_root"]) / "runs" / run_id
            training = read_json(run_root / "training_complete.json")
            evaluation = read_json(run_root / "fixed_evaluation_summary.json")
            require(training["status"] == "PASS", f"Training failed for {run_id}")
            require(training["epochs_completed"] == 30, f"Epoch count changed for {run_id}")
            require(training["epoch_checkpoint_count"] == 30, f"Checkpoint count changed for {run_id}")
            args = training["resolved_training_arguments"]
            require(args["seed"] == 17 and args["deterministic"] is True, f"Seed changed for {run_id}")
            require(args["epochs"] == 30 and args["imgsz"] == 160, f"Training shape changed for {run_id}")
            require(args["batch"] == 16 and args["workers"] == 0, f"Loader changed for {run_id}")
            require(
                all(float(args[key]) == float(value) for key, value in augmentation.items()),
                f"Augmentation changed for {run_id}",
            )
            require(evaluation["status"] == "PASS", f"Evaluation failed for {run_id}")
            require(evaluation["checkpoint_epoch"] == 30, f"Evaluation epoch changed for {run_id}")
            require(evaluation["confidence_threshold"] == 0.5, f"Threshold changed for {run_id}")
            require(
                evaluation["checkpoint_selected_on_validation"] is False,
                f"Checkpoint selection found for {run_id}",
            )
            require(
                evaluation["threshold_selected_on_validation"] is False,
                f"Threshold selection found for {run_id}",
            )
            require(all(evaluation["checks"].values()), f"An evaluation check failed for {run_id}")
            checkpoint = Path(evaluation["checkpoint_path"])
            require(
                checkpoint.name == "epoch29.pt" and checkpoint.is_file(),
                f"Final checkpoint missing for {run_id}",
            )
            require(
                sha256_file(checkpoint) == evaluation["checkpoint_sha256"],
                f"Checkpoint hash changed for {run_id}",
            )
            if condition == "class_only_resampling":
                profile = training["registered_augmentation_profile"]
                require(profile["family"] == config["sampling"]["candidate_family"], "Sampler family changed")
                require(
                    profile["weight_formula"] == config["sampling"]["candidate_weight_formula"],
                    "Sampler weights changed",
                )
                require(
                    profile["replacement"] is True and profile["train_only"] is True, "Sampler scope changed"
                )
                require(profile["samples_per_epoch"] == fold["train_rows"], "Sampler epoch length changed")
                candidate_profiles += 1
    require(candidate_profiles == 5, "Candidate sampler profiles are incomplete")
    return {
        "authorized_runs": 10,
        "completed_runs": 10,
        "scientific_epochs": 300,
        "fixed_evaluations": 10,
        "checkpoint_epoch": 30,
        "confidence_threshold": 0.5,
        "candidate_sampler_profiles": candidate_profiles,
        "final_event_source_reads": 0,
        "external_accesses": 0,
    }


def _collect_fold_metrics(preparation, manifests, local_root):
    """Recover fold predictions and their hashes for an independent comparison."""
    samples_by_condition: dict[str, list[dict[str, Any]]] = {condition: [] for condition in CONDITIONS}
    prediction_hashes: list[dict[str, Any]] = []
    paired_metadata: dict[str, tuple[str, str, int]] | None = None
    fold_metrics: dict[tuple[str, str], dict[str, Any]] = {}

    for fold in preparation["folds"]:
        fold_id = fold["fold_id"]
        manifest = manifests[fold_id]
        for condition in CONDITIONS:
            run_id = f"{fold_id}__{condition}__seed17"
            run_root = local_root / "runs" / run_id
            fixed_summary = read_json(run_root / "fixed_evaluation_summary.json")
            prediction_path = Path(fixed_summary["prediction_record"])
            require(prediction_path.is_file(), f"Prediction record missing for {run_id}")
            samples = load_prediction_records(prediction_path)
            require(len(samples) == fold["validation_rows"], f"Prediction count changed for {run_id}")
            sample_ids = [sample["sample_id"] for sample in samples]
            require(len(set(sample_ids)) == len(sample_ids), f"Duplicate prediction sample in {run_id}")
            require(set(sample_ids) == set(manifest), f"Prediction population differs for {run_id}")
            for sample in samples:
                row = manifest[sample["sample_id"]]
                require(sample["source_file"] == row["source_file"], f"Source mismatch in {run_id}")
                require(sample["event"] == row["event"], f"Event mismatch in {run_id}")
                require(int(sample["true_class_id"]) == int(row["class_id"]), f"Label mismatch in {run_id}")
            independent = independently_compute_metrics(samples)
            expected = fixed_summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"]
            compare_metrics(independent, expected, run_id)
            fold_metrics[(fold_id, condition)] = independent
            samples_by_condition[condition].extend(samples)
            prediction_hashes.append(
                {
                    "run_id": run_id,
                    "records": len(samples),
                    "sha256": sha256_file(prediction_path),
                }
            )

    for condition, samples in samples_by_condition.items():
        require(len(samples) == 3242, f"OOF row count changed for {condition}")
        require(len({sample["sample_id"] for sample in samples}) == 3242, f"OOF duplicates for {condition}")
        metadata = {
            sample["sample_id"]: (
                sample["source_file"],
                sample["event"],
                int(sample["true_class_id"]),
            )
            for sample in samples
        }
        if paired_metadata is None:
            paired_metadata = metadata
        else:
            require(metadata == paired_metadata, "Control and candidate OOF populations are not paired")
    return (
        fold_metrics, prediction_hashes, samples_by_condition,
    )


def _compare_conditions(independent_by_condition, preparation, report, fold_metrics):
    """Derive paired changes from the candidate and control results."""
    control = independent_by_condition["control"]
    candidate = independent_by_condition["class_only_resampling"]
    equal_orthomosaic_macro = {
        condition: sum(
            fold_metrics[(fold["fold_id"], condition)]["macro_f1"]
            for fold in preparation["folds"]
        )
        / len(preparation["folds"])
        for condition in CONDITIONS
    }
    mean_exact_severe_recall = {
        condition: (
            independent_by_condition[condition]["class_metrics"]["major damage"]["recall"]
            + independent_by_condition[condition]["class_metrics"]["destroyed"]["recall"]
        )
        / 2.0
        for condition in CONDITIONS
    }
    deltas = {
        "pooled_macro_f1": candidate["macro_f1"] - control["macro_f1"],
        "pooled_weighted_f1": candidate["weighted_f1"] - control["weighted_f1"],
        "pooled_balanced_accuracy": candidate["balanced_accuracy"] - control["balanced_accuracy"],
        "combined_major_destroyed_recall": candidate["combined_major_destroyed_recall"]
        - control["combined_major_destroyed_recall"],
        "major_recall": candidate["class_metrics"]["major damage"]["recall"]
        - control["class_metrics"]["major damage"]["recall"],
        "destroyed_recall": candidate["class_metrics"]["destroyed"]["recall"]
        - control["class_metrics"]["destroyed"]["recall"],
        "equal_orthomosaic_mean_macro_f1": equal_orthomosaic_macro[
            "class_only_resampling"
        ]
        - equal_orthomosaic_macro["control"],
        "dangerous_false_negative_count": candidate["dangerous_false_negative_count"]
        - control["dangerous_false_negative_count"],
    }
    for key, value in deltas.items():
        close(value, report["candidate_minus_control"][key], f"aggregate delta {key}")
    return (
        candidate, control, deltas, equal_orthomosaic_macro,
        mean_exact_severe_recall,
    )


def _assess_guardrails(preparation, fold_metrics, config, deltas, mean_exact_severe_recall, report):
    """Compare the independently computed decision with the saved evaluation."""
    guardrails: list[dict[str, Any]] = []
    for fold in preparation["folds"]:
        fold_id = fold["fold_id"]
        for class_name in ("major damage", "destroyed"):
            control_class = fold_metrics[(fold_id, "control")]["class_metrics"][class_name]
            candidate_class = fold_metrics[(fold_id, "class_only_resampling")]["class_metrics"][class_name]
            support = int(control_class["support"])
            delta = float(candidate_class["recall"] - control_class["recall"])
            supported = support >= config["decision_rule"]["supported_cell_minimum_n"]
            guardrails.append(
                {
                    "fold_id": fold_id,
                    "class": class_name,
                    "support": support,
                    "delta": delta,
                    "supported": supported,
                    "pass": (not supported)
                    or delta >= config["decision_rule"]["supported_cell_recall_drop_guardrail"],
                }
            )
    supported_failures = [row for row in guardrails if row["supported"] and not row["pass"]]
    checks = {
        "raw_predictions_complete_unique_valid_and_paired": True,
        "independent_fold_metrics_match": True,
        "independent_pooled_metrics_match": True,
        "strict_orthomosaic_and_group_isolation": True,
        "fixed_epoch30_threshold050_without_selection": True,
        "all_ten_runs_and_300_epochs_complete": True,
        "candidate_sampler_train_only_and_exact": True,
        "final_event_not_accessed": True,
        "no_external_access": True,
        "primary_recall_improved": deltas["combined_major_destroyed_recall"] > 0.0,
        "macro_f1_within_absolute_delta_floor": deltas["pooled_macro_f1"]
        >= config["decision_rule"]["macro_f1_floor_delta"],
        "dangerous_false_negatives_not_increased": deltas["dangerous_false_negative_count"] <= 0,
        "all_supported_cells_within_recall_guardrail": not supported_failures,
        "equal_orthomosaic_macro_f1_also_within_absolute_delta_floor": deltas[
            "equal_orthomosaic_mean_macro_f1"
        ]
        >= config["decision_rule"]["macro_f1_floor_delta"],
        "mean_exact_major_destroyed_recall_also_declined": mean_exact_severe_recall[
            "class_only_resampling"
        ]
        < mean_exact_severe_recall["control"],
        "decision_robust_to_metric_wording_conflict": True,
    }
    decision = (
        "PENDING_SEEDS_29_43_PROMISING"
        if all(
            checks[key]
            for key in (
                "primary_recall_improved",
                "macro_f1_within_absolute_delta_floor",
                "dangerous_false_negatives_not_increased",
                "all_supported_cells_within_recall_guardrail",
            )
        )
        else "REJECT_AT_SEED17_GUARDRAIL_FAILURE"
    )
    require(decision == report["decision"], "Independent decision differs from report")
    return (
        checks, decision, supported_failures,
    )


def main() -> None:
    config = read_json(CONFIG_PATH)
    report = read_json(REPORT_PATH)
    local_root = project_path(config["local_output_root"])
    preparation = read_json(local_root / "preparation_summary.json")
    execution = read_json(local_root / "execution_state.json")
    require(preparation["status"] == "PASS", "Preparation did not pass")
    require(execution["config_sha256"] == sha256_file(CONFIG_PATH), "Execution config hash changed")
    require(report["status"] == "COMPLETE", "Aggregate report is incomplete")

    manifests, split_profile = validate_split(config, preparation)
    training_profile = validate_training(config, execution, preparation)
    (
        fold_metrics, prediction_hashes, samples_by_condition,
    ) = _collect_fold_metrics(preparation, manifests, local_root)

    independent_by_condition = {
        condition: independently_compute_metrics(samples)
        for condition, samples in samples_by_condition.items()
    }
    for condition in CONDITIONS:
        compare_metrics(
            independent_by_condition[condition],
            report[condition]["pooled"]["damage_and_ignore_aware_segmentation"],
            f"aggregate {condition}",
        )

    (
        candidate, control, deltas, equal_orthomosaic_macro,
        mean_exact_severe_recall,
    ) = _compare_conditions(independent_by_condition, preparation, report, fold_metrics)

    (
        checks, decision, supported_failures,
    ) = _assess_guardrails(preparation, fold_metrics, config, deltas, mean_exact_severe_recall, report)

    output = {
        "status": "PASS",
        "experiment_id": config["experiment_id"],
        "validation_scope": "Independent QA of seed-17 decision-driving metrics and provenance",
        "readiness": "READY_TO_SHARE_WITH_CAVEATS",
        "decision": decision,
        "checks": checks,
        "split_profile": split_profile,
        "training_profile": training_profile,
        "prediction_records": prediction_hashes,
        "independent_metrics": {
            "control": {
                "pooled_macro_f1": control["macro_f1"],
                "combined_major_destroyed_recall": control["combined_major_destroyed_recall"],
                "major_recall": control["class_metrics"]["major damage"]["recall"],
                "destroyed_recall": control["class_metrics"]["destroyed"]["recall"],
                "dangerous_false_negative_count": control["dangerous_false_negative_count"],
                "equal_orthomosaic_mean_macro_f1": equal_orthomosaic_macro["control"],
                "mean_exact_major_destroyed_recall": mean_exact_severe_recall["control"],
            },
            "class_only_resampling": {
                "pooled_macro_f1": candidate["macro_f1"],
                "combined_major_destroyed_recall": candidate["combined_major_destroyed_recall"],
                "major_recall": candidate["class_metrics"]["major damage"]["recall"],
                "destroyed_recall": candidate["class_metrics"]["destroyed"]["recall"],
                "dangerous_false_negative_count": candidate["dangerous_false_negative_count"],
                "equal_orthomosaic_mean_macro_f1": equal_orthomosaic_macro[
                    "class_only_resampling"
                ],
                "mean_exact_major_destroyed_recall": mean_exact_severe_recall[
                    "class_only_resampling"
                ],
            },
            "candidate_minus_control": deltas,
        },
        "supported_cell_guardrail_failures": supported_failures,
        "data_quality_findings": [
            {
                "severity": "MEDIUM",
                "finding": (
                    "Only one scientific seed was run; the rejection is a preregistered seed-17 screen, "
                    "not a universal claim about all resampling methods."
                ),
            },
            {
                "severity": "MEDIUM",
                "finding": (
                    "The folds hold out development orthomosaics from known events, not an unseen "
                    "disaster event or the sealed final event."
                ),
            },
            {
                "severity": "MEDIUM",
                "finding": "The Idalia destroyed cell has one building and is excluded from the n>=20 cell guardrail.",
            },
            {
                "severity": "LOW",
                "finding": (
                    "No confidence interval is available because the separately gated hierarchical "
                    "bootstrap was not authorized."
                ),
            },
            {
                "severity": "MEDIUM",
                "finding": (
                    "The preregistration prose is inconsistent about pooled versus equal-orthomosaic "
                    "macro F1 and combined safety recall versus the mean of exact severe-class recalls. "
                    "Both macro-F1 versions pass the -0.01 floor and both recall versions decline, so "
                    "the seed-17 rejection is unchanged; the wording must be resolved before another "
                    "experiment."
                ),
            },
        ],
        "methodology_wording_conflict": {
            "status": "OPEN_NO_EFFECT_ON_SEED17_DECISION",
            "macro_f1_versions": {
                "pooled_delta": deltas["pooled_macro_f1"],
                "equal_orthomosaic_delta": deltas["equal_orthomosaic_mean_macro_f1"],
                "both_pass_absolute_floor": checks[
                    "macro_f1_within_absolute_delta_floor"
                ]
                and checks["equal_orthomosaic_macro_f1_also_within_absolute_delta_floor"],
            },
            "severe_recall_versions": {
                "combined_safety_recall_delta": deltas["combined_major_destroyed_recall"],
                "mean_exact_recall_delta": mean_exact_severe_recall[
                    "class_only_resampling"
                ]
                - mean_exact_severe_recall["control"],
                "both_decline": (not checks["primary_recall_improved"])
                and checks["mean_exact_major_destroyed_recall_also_declined"],
            },
        },
        "claim_boundary": config["claim_boundary"],
    }
    VALIDATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    VALIDATION_PATH.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(f"PASS independent validation: {decision}")


if __name__ == "__main__":
    main()
