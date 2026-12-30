#!/usr/bin/env python3
"""Pure metric helpers for the YOLOv8 UAV phase-9 baseline evaluation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np


CLASS_NAMES = {
    0: "no damage",
    1: "minor damage",
    2: "major damage",
    3: "destroyed",
}
MISSED_COLUMN = 4


def safe_divide(numerator: float, denominator: float) -> float:
    """Return a ratio, using zero for an empty denominator."""
    return float(numerator / denominator) if denominator else 0.0


def _eligible_predictions(sample: dict[str, Any], confidence_threshold: float) -> list[dict[str, Any]]:
    """Keep detections at or above the threshold, breaking confidence ties by class ID."""
    return sorted(
        (
            prediction
            for prediction in sample["predictions"]
            if float(prediction["confidence"]) >= confidence_threshold
        ),
        key=lambda prediction: (-float(prediction["confidence"]), int(prediction["class_id"])),
    )


def _greedy_target_match(
    predictions: list[dict[str, Any]], iou_field: str, match_iou: float
) -> int | None:
    """Match the one target to the first confidence-ranked qualifying prediction."""

    for index, prediction in enumerate(predictions):
        if float(prediction[iou_field]) >= match_iou:
            return index
    return None


def _summarize_classes(confusion, true_counts, false_positives, per_class_foreground, samples):
    """Compute per-class scores, macro and weighted F1, support and balanced accuracy.

    Include unmatched predictions in false positives and weight F1 by true class counts."""
    class_metrics: dict[str, dict[str, float | int]] = {}
    f1_values = []
    recalls = []
    weighted_f1_numerator = 0.0
    for class_id, class_name in CLASS_NAMES.items():
        true_positive = int(confusion[class_id, class_id])
        false_negative = int(true_counts[class_id] - true_positive)
        wrong_class_predictions = int(confusion[:, class_id].sum() - true_positive)
        false_positive = wrong_class_predictions + int(false_positives[class_id])
        precision = safe_divide(true_positive, true_positive + false_positive)
        recall = safe_divide(true_positive, true_positive + false_negative)
        f1 = safe_divide(2.0 * precision * recall, precision + recall)
        support = int(true_counts[class_id])
        class_metrics[class_name] = {
            "class_id": class_id,
            "support": support,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "ignore_aware_foreground_iou": float(
                np.mean(per_class_foreground[class_id]) if per_class_foreground[class_id] else 0.0
            ),
        }
        f1_values.append(f1)
        recalls.append(recall)
        weighted_f1_numerator += f1 * support

    target_count = len(samples)
    macro_f1 = float(np.mean(f1_values)) if f1_values else 0.0
    weighted_f1 = safe_divide(weighted_f1_numerator, int(true_counts.sum()))
    balanced_accuracy = float(np.mean(recalls)) if recalls else 0.0
    return (
        balanced_accuracy, class_metrics, macro_f1, target_count,
        weighted_f1,
    )


def threshold_metrics(
    samples: list[dict[str, Any]],
    confidence_threshold: float,
    match_iou: float = 0.5,
    iou_field: str = "mask_iou_ignore",
) -> dict[str, Any]:
    """Compute integrated building coverage and four-class damage metrics."""

    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES) + 1), dtype=np.int64)
    true_counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    false_positives = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    matched_targets = 0
    unmatched_predictions = 0
    dangerous_targets = 0
    dangerous_detected_as_dangerous = 0
    dangerous_false_negatives: list[dict[str, Any]] = []
    foreground_ious: list[float] = []
    mean_ious: list[float] = []
    dice_scores: list[float] = []
    per_class_foreground: dict[int, list[float]] = defaultdict(list)

    for sample in samples:
        true_class = int(sample["true_class_id"])
        true_counts[true_class] += 1
        if true_class >= 2:
            dangerous_targets += 1
        predictions = _eligible_predictions(sample, confidence_threshold)
        matched_index = _greedy_target_match(predictions, iou_field, match_iou)
        matched_prediction = predictions[matched_index] if matched_index is not None else None

        if matched_prediction is None:
            confusion[true_class, MISSED_COLUMN] += 1
            unmatched_predictions += len(predictions)
            for prediction in predictions:
                false_positives[int(prediction["class_id"])] += 1
            foreground_iou = 0.0
            background_iou = float(sample["empty_background_iou_ignore"])
            dice = 0.0
        else:
            matched_targets += 1
            predicted_class = int(matched_prediction["class_id"])
            confusion[true_class, predicted_class] += 1
            foreground_iou = float(matched_prediction["mask_iou_ignore"])
            background_iou = float(matched_prediction["background_iou_ignore"])
            dice = float(matched_prediction["dice_ignore"])
            for index, prediction in enumerate(predictions):
                if index == matched_index:
                    continue
                unmatched_predictions += 1
                false_positives[int(prediction["class_id"])] += 1

        foreground_ious.append(foreground_iou)
        mean_ious.append((foreground_iou + background_iou) / 2.0)
        dice_scores.append(dice)
        per_class_foreground[true_class].append(foreground_iou)

        if true_class >= 2:
            is_dangerous_prediction = (
                matched_prediction is not None and int(matched_prediction["class_id"]) >= 2
            )
            if is_dangerous_prediction:
                dangerous_detected_as_dangerous += 1
            else:
                dangerous_false_negatives.append(
                    {
                        "sample_id": sample["sample_id"],
                        "source_file": sample["source_file"],
                        "event": sample["event"],
                        "true_class_id": true_class,
                        "true_label": CLASS_NAMES[true_class],
                        "outcome": "missed" if matched_prediction is None else "predicted_safe",
                        "predicted_class_id": (
                            None if matched_prediction is None else int(matched_prediction["class_id"])
                        ),
                        "predicted_label": (
                            "missed"
                            if matched_prediction is None
                            else CLASS_NAMES[int(matched_prediction["class_id"])]
                        ),
                        "confidence": (
                            None
                            if matched_prediction is None
                            else float(matched_prediction["confidence"])
                        ),
                        "mask_iou_ignore": (
                            0.0
                            if matched_prediction is None
                            else float(matched_prediction["mask_iou_ignore"])
                        ),
                    }
                )

    (
        balanced_accuracy, class_metrics, macro_f1, target_count,
        weighted_f1,
    ) = _summarize_classes(confusion, true_counts, false_positives, per_class_foreground, samples)
    return {
        "confidence_threshold": float(confidence_threshold),
        "target_count": target_count,
        "matched_targets": matched_targets,
        "missed_targets": target_count - matched_targets,
        "unmatched_predictions": unmatched_predictions,
        "building_coverage": safe_divide(matched_targets, target_count),
        "missed_building_rate": safe_divide(target_count - matched_targets, target_count),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_accuracy,
        "combined_major_destroyed_recall": safe_divide(
            dangerous_detected_as_dangerous, dangerous_targets
        ),
        "minimum_major_destroyed_recall": min(
            float(class_metrics["major damage"]["recall"]),
            float(class_metrics["destroyed"]["recall"]),
        ),
        "ignore_aware_mean_iou": float(np.mean(mean_ious)) if mean_ious else 0.0,
        "ignore_aware_foreground_mean_iou": (
            float(np.mean(foreground_ious)) if foreground_ious else 0.0
        ),
        "ignore_aware_dice": float(np.mean(dice_scores)) if dice_scores else 0.0,
        "class_metrics": class_metrics,
        "confusion_matrix": confusion.tolist(),
        "confusion_matrix_columns": [*CLASS_NAMES.values(), "missed"],
        "dangerous_false_negative_count": len(dangerous_false_negatives),
        "dangerous_false_negatives": dangerous_false_negatives,
    }


def _interpolated_average_precision(tp_flags: list[int], fp_flags: list[int], gt_count: int) -> float:
    """Average the precision envelope at 101 recall levels, returning zero for empty inputs."""
    if gt_count == 0:
        return 0.0
    if not tp_flags:
        return 0.0
    true_positive = np.cumsum(np.asarray(tp_flags, dtype=np.float64))
    false_positive = np.cumsum(np.asarray(fp_flags, dtype=np.float64))
    recall = true_positive / gt_count
    precision = true_positive / np.maximum(true_positive + false_positive, 1.0)
    values = []
    for recall_level in np.linspace(0.0, 1.0, 101):
        candidates = precision[recall >= recall_level]
        values.append(float(candidates.max()) if candidates.size else 0.0)
    return float(np.mean(values))


def average_precision_metrics(
    samples: list[dict[str, Any]],
    iou_field: str,
    iou_thresholds: Iterable[float],
) -> dict[str, Any]:
    """Calculate class-aware 101-point interpolated AP for one IoU definition."""

    thresholds = [float(value) for value in iou_thresholds]
    per_class: dict[str, dict[str, Any]] = {}
    for class_id, class_name in CLASS_NAMES.items():
        gt_count = sum(int(sample["true_class_id"]) == class_id for sample in samples)
        detections = []
        for sample in samples:
            for prediction in sample["predictions"]:
                if int(prediction["class_id"]) == class_id:
                    detections.append((float(prediction["confidence"]), sample, prediction))
        detections.sort(key=lambda item: (-item[0], item[1]["sample_id"]))
        aps: dict[str, float] = {}
        for threshold in thresholds:
            matched_samples: set[str] = set()
            tp_flags: list[int] = []
            fp_flags: list[int] = []
            for _, sample, prediction in detections:
                sample_id = str(sample["sample_id"])
                is_match = (
                    int(sample["true_class_id"]) == class_id
                    and sample_id not in matched_samples
                    and float(prediction[iou_field]) >= threshold
                )
                tp_flags.append(int(is_match))
                fp_flags.append(int(not is_match))
                if is_match:
                    matched_samples.add(sample_id)
            aps[f"{threshold:.2f}"] = _interpolated_average_precision(
                tp_flags, fp_flags, gt_count
            )
        per_class[class_name] = {
            "class_id": class_id,
            "support": gt_count,
            "ap_by_iou": aps,
            "map50": aps.get("0.50", 0.0),
            "map50_95": float(np.mean(list(aps.values()))) if aps else 0.0,
        }
    return {
        "iou_field": iou_field,
        "iou_thresholds": thresholds,
        "map50": float(np.mean([value["map50"] for value in per_class.values()])),
        "map50_95": float(np.mean([value["map50_95"] for value in per_class.values()])),
        "per_class": per_class,
    }


def detection_precision_recall(
    samples: list[dict[str, Any]],
    confidence_threshold: float,
    iou_field: str,
    match_iou: float = 0.5,
) -> dict[str, float | int]:
    """Compute micro class-aware detection precision and recall at one threshold."""

    true_positive = 0
    false_positive = 0
    for sample in samples:
        matched = False
        for prediction in _eligible_predictions(sample, confidence_threshold):
            qualifies = (
                not matched
                and int(prediction["class_id"]) == int(sample["true_class_id"])
                and float(prediction[iou_field]) >= match_iou
            )
            if qualifies:
                true_positive += 1
                matched = True
            else:
                false_positive += 1
    false_negative = len(samples) - true_positive
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": safe_divide(true_positive, true_positive + false_positive),
        "recall": safe_divide(true_positive, true_positive + false_negative),
    }


def detection_calibration(
    samples: list[dict[str, Any]],
    confidence_threshold: float,
    iou_field: str = "mask_iou_ignore",
    match_iou: float = 0.5,
    bin_count: int = 10,
) -> dict[str, Any]:
    """Return a clearly labelled detection-confidence calibration diagnostic."""

    observations: list[tuple[float, int]] = []
    for sample in samples:
        matched = False
        for prediction in _eligible_predictions(sample, confidence_threshold):
            correct = (
                not matched
                and int(prediction["class_id"]) == int(sample["true_class_id"])
                and float(prediction[iou_field]) >= match_iou
            )
            observations.append((float(prediction["confidence"]), int(correct)))
            if correct:
                matched = True
    if not observations:
        return {
            "status": "NOT_VIABLE_NO_PREDICTIONS",
            "detection_count": 0,
            "brier_score": None,
            "expected_calibration_error": None,
            "bins": [],
        }
    brier = float(np.mean([(confidence - outcome) ** 2 for confidence, outcome in observations]))
    bins = []
    ece = 0.0
    for index in range(bin_count):
        lower = index / bin_count
        upper = (index + 1) / bin_count
        selected = [
            (confidence, outcome)
            for confidence, outcome in observations
            if (
                lower <= confidence <= upper
                if index == bin_count - 1
                else lower <= confidence < upper
            )
        ]
        if not selected:
            continue
        mean_confidence = float(np.mean([item[0] for item in selected]))
        empirical_accuracy = float(np.mean([item[1] for item in selected]))
        fraction = len(selected) / len(observations)
        ece += fraction * abs(mean_confidence - empirical_accuracy)
        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "count": len(selected),
                "mean_confidence": mean_confidence,
                "empirical_precision": empirical_accuracy,
            }
        )
    return {
        "status": "DIAGNOSTIC_ONLY",
        "definition": (
            "Detection confidence versus class-correct ignore-aware mask match; not four-class "
            "probability calibration."
        ),
        "detection_count": len(observations),
        "brier_score": brier,
        "expected_calibration_error": float(ece),
        "bins": bins,
    }


def filtered_samples(
    samples: list[dict[str, Any]], field: str, value: str
) -> list[dict[str, Any]]:
    """Return rows whose field matches the requested value after string conversion."""
    return [sample for sample in samples if str(sample[field]) == str(value)]


def equal_group_macro_f1(
    samples: list[dict[str, Any]],
    group_field: str,
    confidence_threshold: float,
    match_iou: float = 0.5,
) -> tuple[float, dict[str, float]]:
    """Return the unweighted mean of group macro F1 scores and the individual group scores."""
    groups = sorted({str(sample[group_field]) for sample in samples})
    by_group = {
        group: float(
            threshold_metrics(
                filtered_samples(samples, group_field, group),
                confidence_threshold,
                match_iou,
            )["macro_f1"]
        )
        for group in groups
    }
    return float(np.mean(list(by_group.values()))), by_group
