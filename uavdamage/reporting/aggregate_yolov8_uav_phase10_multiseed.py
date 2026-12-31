#!/usr/bin/env python3
"""Aggregate the paired three-seed YOLOv8 UAV phase-10 screen."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT

logger = get_logger(__name__)


SEEDS = (17, 29, 43)
BASELINE = "baseline"
CANDIDATES = ("resolution_160", "margin_10")
EXPERIMENT_IDS = {
    BASELINE: "Y8-UAV-B00",
    "resolution_160": "Y8-UAV-R160",
    "margin_10": "Y8-UAV-M10",
}
DEFAULT_OUTPUT = ROOT / "reports/yolov8_uav/Y8-UAV-P10/phase10_three_seed_screen.json"
MAX_RECALL_DROP = 0.05


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def report_path(experiment: str, seed: int) -> Path:
    experiment_id = EXPERIMENT_IDS[experiment]
    if seed == 17:
        return ROOT / f"reports/yolov8_uav/{experiment_id}/summary.json"
    return ROOT / f"reports/yolov8_uav/{experiment_id}/seed{seed}/summary.json"


def load_summary(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"Missing completed summary: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(payload.get("status") == "COMPLETE", f"Summary is not complete: {path}")
    return payload


def equal_source_macro_f1(summary: Mapping[str, Any]) -> float:
    sources = summary["metrics_by_source"]
    require(isinstance(sources, Mapping) and len(sources) == 5, "Expected five sources")
    return statistics.fmean(float(row["macro_f1"]) for row in sources.values())


def scientific_checks(summary: Mapping[str, Any]) -> dict[str, bool]:
    checks = summary["checks"]
    required = (
        "all_30_epoch_checkpoints_present",
        "all_30_epochs_completed",
        "all_30_epochs_evaluated",
        "all_570_epoch_threshold_pairs_evaluated",
        "all_evaluation_targets_match_phase7_exactly",
        "alpha_validity_adapter_used",
        "automatic_mixed_precision_disabled",
        "full_frozen_manifest_used",
        "zero_augmentation",
        "zero_final_event_references",
        "zero_final_event_source_reads",
    )
    return {name: bool(checks.get(name, False)) for name in required}


def run_row(experiment: str, seed: int, summary: Mapping[str, Any]) -> dict[str, Any]:
    pooled = summary["pooled_metrics"]
    classes = pooled["class_metrics"]
    checks = scientific_checks(summary)
    return {
        "experiment": experiment,
        "experiment_id": EXPERIMENT_IDS[experiment],
        "seed": seed,
        "selected_epoch": int(summary["selected_checkpoint"]["epoch"]),
        "selected_confidence_threshold": float(
            summary["selected_checkpoint"]["confidence_threshold"]
        ),
        "equal_source_macro_f1": equal_source_macro_f1(summary),
        "pooled_macro_f1": float(pooled["macro_f1"]),
        "pooled_weighted_f1": float(pooled["weighted_f1"]),
        "balanced_accuracy": float(pooled["balanced_accuracy"]),
        "major_recall": float(classes["major damage"]["recall"]),
        "destroyed_recall": float(classes["destroyed"]["recall"]),
        "combined_major_destroyed_recall": float(
            pooled["combined_major_destroyed_recall"]
        ),
        "dangerous_false_negative_count": int(
            pooled["dangerous_false_negative_count"]
        ),
        "building_coverage": float(pooled["building_coverage"]),
        "ignore_aware_mask_map50_95": float(
            pooled["ignore_aware_mask_map50_95"]
        ),
        "ignore_aware_foreground_mean_iou": float(
            pooled["ignore_aware_foreground_mean_iou"]
        ),
        "ignore_aware_dice": float(pooled["ignore_aware_dice"]),
        "training_wall_minutes": float(summary["training"]["wall_minutes"]),
        "source_macro_f1": {
            source: float(values["macro_f1"])
            for source, values in sorted(summary["metrics_by_source"].items())
        },
        "scientific_checks": checks,
        "all_scientific_checks_pass": all(checks.values()),
    }


def mean(rows: Sequence[Mapping[str, Any]], metric: str) -> float:
    return statistics.fmean(float(row[metric]) for row in rows)


def candidate_comparison(
    candidate: str,
    rows_by_experiment: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    baseline = {int(row["seed"]): row for row in rows_by_experiment[BASELINE]}
    candidate_rows = {int(row["seed"]): row for row in rows_by_experiment[candidate]}
    require(tuple(sorted(baseline)) == SEEDS, "Baseline seed set changed")
    require(tuple(sorted(candidate_rows)) == SEEDS, f"{candidate} seed set changed")

    paired: list[dict[str, Any]] = []
    for seed in SEEDS:
        left = candidate_rows[seed]
        right = baseline[seed]
        paired.append(
            {
                "seed": seed,
                "equal_source_macro_f1_delta": float(left["equal_source_macro_f1"])
                - float(right["equal_source_macro_f1"]),
                "major_recall_delta": float(left["major_recall"])
                - float(right["major_recall"]),
                "destroyed_recall_delta": float(left["destroyed_recall"])
                - float(right["destroyed_recall"]),
                "dangerous_false_negative_delta": int(
                    left["dangerous_false_negative_count"]
                )
                - int(right["dangerous_false_negative_count"]),
            }
        )

    primary_deltas = [float(row["equal_source_macro_f1_delta"]) for row in paired]
    mean_primary_delta = statistics.fmean(primary_deltas)
    mean_major_delta = statistics.fmean(
        float(row["major_recall_delta"]) for row in paired
    )
    mean_destroyed_delta = statistics.fmean(
        float(row["destroyed_recall_delta"]) for row in paired
    )
    seed_wins = sum(value > 0 for value in primary_deltas)
    all_checks_pass = all(
        bool(row["all_scientific_checks_pass"])
        for row in (*rows_by_experiment[BASELINE], *rows_by_experiment[candidate])
    )
    screen_checks = {
        "positive_mean_equal_source_macro_f1_delta": mean_primary_delta > 0,
        "wins_at_least_two_of_three_paired_seeds": seed_wins >= 2,
        "mean_major_recall_drop_within_0p05": mean_major_delta >= -MAX_RECALL_DROP,
        "mean_destroyed_recall_drop_within_0p05": mean_destroyed_delta
        >= -MAX_RECALL_DROP,
        "geometry_validity_leakage_and_artifact_checks_pass": all_checks_pass,
    }
    advances = all(screen_checks.values())

    sources = sorted(candidate_rows[SEEDS[0]]["source_macro_f1"])
    source_deltas = {
        source: statistics.fmean(
            float(candidate_rows[seed]["source_macro_f1"][source])
            - float(baseline[seed]["source_macro_f1"][source])
            for seed in SEEDS
        )
        for source in sources
    }

    return {
        "candidate": candidate,
        "experiment_id": EXPERIMENT_IDS[candidate],
        "decision": "NEEDS FULL DATA" if advances else "REJECT",
        "advances_to_five_seed_confirmation": advances,
        "paired_seed_results": paired,
        "paired_seed_wins": seed_wins,
        "paired_seed_ties": sum(value == 0 for value in primary_deltas),
        "paired_seed_losses": sum(value < 0 for value in primary_deltas),
        "mean_equal_source_macro_f1_delta": mean_primary_delta,
        "mean_major_recall_delta": mean_major_delta,
        "mean_destroyed_recall_delta": mean_destroyed_delta,
        "mean_dangerous_false_negative_delta": statistics.fmean(
            float(row["dangerous_false_negative_delta"]) for row in paired
        ),
        "mean_metrics": {
            metric: mean(rows_by_experiment[candidate], metric)
            for metric in (
                "equal_source_macro_f1",
                "pooled_macro_f1",
                "pooled_weighted_f1",
                "balanced_accuracy",
                "major_recall",
                "destroyed_recall",
                "combined_major_destroyed_recall",
                "dangerous_false_negative_count",
                "building_coverage",
                "ignore_aware_mask_map50_95",
                "ignore_aware_foreground_mean_iou",
                "ignore_aware_dice",
            )
        },
        "mean_source_macro_f1_deltas": source_deltas,
        "screen_checks": screen_checks,
    }


def select_phase11_base(comparisons: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    eligible = [
        row for row in comparisons if bool(row["advances_to_five_seed_confirmation"])
    ]
    if not eligible:
        return {
            "experiment": BASELINE,
            "experiment_id": EXPERIMENT_IDS[BASELINE],
            "basis": "No phase-10 candidate passed the registered three-seed screen.",
        }
    eligible.sort(
        key=lambda row: (-float(row["mean_equal_source_macro_f1_delta"]), str(row["candidate"]))
    )
    selected = eligible[0]
    ethical_tie_used = False
    if len(eligible) > 1:
        primary_gap = float(eligible[0]["mean_equal_source_macro_f1_delta"]) - float(
            eligible[1]["mean_equal_source_macro_f1_delta"]
        )
        if primary_gap <= 0.005 + 1e-12:
            selected = max(
                eligible[:2],
                key=lambda row: (
                    float(row["mean_metrics"]["combined_major_destroyed_recall"]),
                    float(row["mean_equal_source_macro_f1_delta"]),
                    str(row["candidate"]),
                ),
            )
            ethical_tie_used = True
    return {
        "experiment": selected["candidate"],
        "experiment_id": selected["experiment_id"],
        "basis": (
            "Higher mean dangerous-building recall among primary results within 0.005."
            if ethical_tie_used
            else (
                "Highest positive mean paired equal-source macro-F1 delta among candidates that passed every "
                "registered three-seed screen check."
            )
        ),
        "ethical_tie_break_used": ethical_tie_used,
        "provisional_until_phase12_confirmation": True,
    }


def aggregate(summaries: Mapping[tuple[str, int], Mapping[str, Any]]) -> dict[str, Any]:
    rows = [
        run_row(experiment, seed, summaries[(experiment, seed)])
        for experiment in (BASELINE, *CANDIDATES)
        for seed in SEEDS
    ]
    rows_by_experiment = {
        experiment: [row for row in rows if row["experiment"] == experiment]
        for experiment in (BASELINE, *CANDIDATES)
    }
    comparisons = [
        candidate_comparison(candidate, rows_by_experiment)
        for candidate in CANDIDATES
    ]
    return {
        "status": "COMPLETE",
        "phase": 10,
        "protocol_id": "Y8-UAV-PROTOCOL-v1",
        "screen_design": "paired seeds 17, 29, and 43",
        "primary_metric": "equal_source_macro_f1",
        "screen_rule": {
            "minimum_mean_primary_delta_exclusive": 0.0,
            "minimum_positive_seed_wins": 2,
            "maximum_mean_major_recall_drop": MAX_RECALL_DROP,
            "maximum_mean_destroyed_recall_drop": MAX_RECALL_DROP,
            "all_scientific_checks_must_pass": True,
        },
        "claim_boundary": (
            "Within-source development validation only. Hurricane Laura remained sealed. "
            "Three seeds can advance a candidate but cannot produce KEEP; five-seed "
            "confirmation remains phase 12 work."
        ),
        "runs": rows,
        "baseline_mean_metrics": {
            metric: mean(rows_by_experiment[BASELINE], metric)
            for metric in (
                "equal_source_macro_f1",
                "pooled_macro_f1",
                "pooled_weighted_f1",
                "balanced_accuracy",
                "major_recall",
                "destroyed_recall",
                "combined_major_destroyed_recall",
                "dangerous_false_negative_count",
                "building_coverage",
                "ignore_aware_mask_map50_95",
                "ignore_aware_foreground_mean_iou",
                "ignore_aware_dice",
            )
        },
        "candidate_comparisons": comparisons,
        "phase11_base": select_phase11_base(comparisons),
        "final_event": {
            "name": "Hurricane Laura",
            "status": "SEALED",
            "references_across_all_runs": 0,
            "source_reads_across_all_runs": 0,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = {
        (experiment, seed): load_summary(report_path(experiment, seed))
        for experiment in (BASELINE, *CANDIDATES)
        for seed in SEEDS
    }
    result = aggregate(summaries)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(
        json.dumps(
            {
                "status": result["status"],
                "phase11_base": result["phase11_base"],
                "output": output.relative_to(ROOT).as_posix(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
