#!/usr/bin/env python3

"""Run the gated UAV-P05 alignment and practical-buffer classifier experiment.

This script is intentionally separate from the geometry audit: the audit must
first establish a material crop problem and select one buffer. It reuses the
fixed UAV-P04 manifests, samples, evaluation buildings, model, configuration,
and paired seeds. Official alignment vectors are an oracle/reference only;
they are not treated as an inference-time capability.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch

from uavdamage._logging import get_logger
from uavdamage.experiments.preprocessing import run_uav_p04_classifier_experiment as base
from uavdamage.experiments.preprocessing import run_uav_p04_tiebreak_experiment as tie
from uavdamage.experiments.preprocessing import run_uav_p05_polygon_alignment_experiment as geometry

logger = get_logger(__name__)


EXPERIMENT_ID = "UAV-P05-POLYGON-ALIGNMENT-BUFFER"
CREATED_DATE = "2026-08-01"
DIRECTION = "fixed_development_two_to_fixed_evaluation_two"
PRIMARY_METRIC = "equal_event_macro_f1"
BASELINE_ID = "original_0pct"
CORRECTED_ID = "corrected_reference_0pct"
BUFFER_ID = "original_buffer_10pct"
INITIAL_SEEDS = (17, 29, 43)
CONFIRMATION_SEEDS = (17, 29, 43, 59, 71)
EXPECTED_MANIFEST_ROWS = 538
EXPECTED_TRAIN_10 = 69
EXPECTED_TRAIN_30 = 207
EXPECTED_EVALUATION = 331
EXPECTED_BUFFER = 0.10
RELEVANT_RECALL_DROP = 0.05
AGGREGATE_FIELDS = base.METRIC_FIELDS + tuple(
    f"equal_event_{field}" for field in base.METRIC_FIELDS
)
VARIANTS = {
    BASELINE_ID: base.Variant(BASELINE_ID, "Original 0%", 0.0, False),
    CORRECTED_ID: base.Variant(
        CORRECTED_ID, "Corrected 0% (oracle)", 0.0, False
    ),
    BUFFER_ID: base.Variant(BUFFER_ID, "Original +10%", EXPECTED_BUFFER, False),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the preregistered UAV-P05 gated classifier comparison."
    )
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--geometry-summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--local-output-dir", required=True, type=Path)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def validate_geometry_gate(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise RuntimeError("The UAV-P05 geometry audit is not complete.")
    if not payload.get("classifier_permitted"):
        raise RuntimeError("The UAV-P05 geometry gate prohibits classifier training.")
    if not payload.get("material_problem_gate", {}).get("material_problem"):
        raise RuntimeError("The geometry audit did not establish a material problem.")
    buffer = payload.get("buffer_selection", {}).get("selected_buffer_fraction")
    if float(buffer) != EXPECTED_BUFFER:
        raise RuntimeError(
            f"The frozen audit must select the 10% buffer, found {buffer!r}."
        )
    if payload.get("artifact_validation", {}).get("status") != "pass":
        raise RuntimeError("The geometry artifacts did not pass validation.")
    if payload.get("leakage_audit", {}).get("status") != "pass":
        raise RuntimeError("The geometry leakage audit did not pass.")
    return payload


def nested_train_10_ids(source_manifest: Path) -> set[str]:
    rows = read_csv(source_manifest)
    if any(row.get("legacy_split") == "test" for row in rows):
        raise ValueError("The source manifest unexpectedly contains internal-test rows.")
    selected = {
        row["sample_id"]
        for row in rows
        if row.get("legacy_split") == "train"
        and base.parse_bool(row.get("in_train_10pct", "False"))
    }
    if len(selected) != EXPECTED_TRAIN_10:
        raise ValueError(f"Expected 69 nested TRAIN-10% IDs, found {len(selected)}.")
    return selected


def classifier_samples(
    manifest_rows: Sequence[dict[str, str]],
    audit_samples: Sequence[geometry.AuditSample],
    train_10_ids: set[str],
) -> list[base.Sample]:
    row_by_id = {row["sample_id"]: row for row in manifest_rows}
    samples: list[base.Sample] = []
    for sample in audit_samples:
        row = row_by_id[sample.sample_id]
        role = row["role"]
        subset_names: list[str] = []
        if role == "train":
            subset_names.append("train_30pct")
            if sample.sample_id in train_10_ids:
                subset_names.append("train_10pct")
        samples.append(
            base.Sample(
                sample_id=sample.sample_id,
                building_id=sample.building_id,
                record_index=sample.record_index,
                event=sample.event,
                orthomosaic=sample.orthomosaic,
                label=sample.label,
                class_id=sample.class_id,
                legacy_split="train" if role == "train" else "evaluation",
                subset_names=tuple(subset_names),
                points=sample.points,
                base_bounds=sample.base_bounds,
            )
        )
    train_ids = {
        sample.sample_id for sample in samples if sample.legacy_split == "train"
    }
    evaluation_ids = {
        sample.sample_id
        for sample in samples
        if sample.legacy_split == "evaluation"
    }
    if len(samples) != EXPECTED_MANIFEST_ROWS:
        raise ValueError(f"Expected 538 active samples, found {len(samples)}.")
    if len(train_ids) != EXPECTED_TRAIN_30 or len(evaluation_ids) != EXPECTED_EVALUATION:
        raise ValueError("The fixed UAV-P04 train/evaluation counts changed.")
    if not train_10_ids <= train_ids:
        raise ValueError("TRAIN-10% is not nested within fixed TRAIN-30%.")
    if train_ids & evaluation_ids:
        raise ValueError("Training and evaluation sample IDs overlap.")
    return sorted(samples, key=lambda sample: sample.sample_id)


def corrected_samples(
    samples: Sequence[base.Sample],
    adjustments: dict[str, tuple[geometry.Adjustment, ...]],
    image_paths: dict[str, Path],
) -> tuple[list[base.Sample], list[dict[str, Any]]]:
    dimensions: dict[str, tuple[int, int]] = {}
    for orthomosaic, path in image_paths.items():
        with rasterio.open(path) as source:
            dimensions[orthomosaic] = (source.width, source.height)
    corrected: list[base.Sample] = []
    mapping_rows: list[dict[str, Any]] = []
    for sample in samples:
        adjustment, distance, direct = geometry.choose_nearest_adjustment(
            sample.points, adjustments[sample.orthomosaic]
        )
        points = geometry.translate_polygon(sample.points, adjustment.dx, adjustment.dy)
        raw_bounds = geometry.bounds_from_polygon(points)
        width, height = dimensions[sample.orthomosaic]
        bounds = base.Bounds(
            max(0, raw_bounds.min_x),
            max(0, raw_bounds.min_y),
            min(width - 1, raw_bounds.max_x),
            min(height - 1, raw_bounds.max_y),
        )
        if bounds.width < 1 or bounds.height < 1:
            raise ValueError(f"Corrected polygon is outside imagery: {sample.sample_id}.")
        corrected.append(replace(sample, points=points, base_bounds=bounds))
        mapping_rows.append(
            {
                "sample_id": sample.sample_id,
                "orthomosaic": sample.orthomosaic,
                "adjustment_index": adjustment.index,
                "adjustment_dx_pixels": adjustment.dx,
                "adjustment_dy_pixels": adjustment.dy,
                "nearest_adjustment_distance_pixels": distance,
                "correction_mode": "direct" if direct else "nearest_vector_inferred",
            }
        )
    return sorted(corrected, key=lambda sample: sample.sample_id), mapping_rows


def verify_alpha_policy(
    corrected: Sequence[base.Sample], image_paths: dict[str, Path]
) -> dict[str, Any]:
    sources = {
        orthomosaic: rasterio.open(path) for orthomosaic, path in image_paths.items()
    }
    fractions: dict[str, float] = {}
    try:
        for index, sample in enumerate(corrected, start=1):
            fractions[sample.sample_id] = base.polygon_invalid_fraction(
                sample, sources[sample.orthomosaic]
            )
            if index % 100 == 0 or index == len(corrected):
                logger.info(f"corrected alpha audit: {index}/{len(corrected)}", extra={"flush": True})
    finally:
        for source in sources.values():
            source.close()
    rejected = sorted(
        sample_id for sample_id, fraction in fractions.items() if fraction > 0.50
    )
    result = {
        "status": "pass" if not rejected else "blocked",
        "sample_count": len(fractions),
        "rejected_over_50pct_count": len(rejected),
        "rejected_sample_ids": rejected,
        "maximum_corrected_polygon_alpha_invalid_fraction": max(fractions.values()),
    }
    if rejected:
        raise RuntimeError(
            "Corrected polygons changed UAV-P01 eligibility: " + ", ".join(rejected)
        )
    return result


def samples_for_phase(
    samples: Sequence[base.Sample], phase: str
) -> tuple[list[base.Sample], list[base.Sample]]:
    train = [
        sample
        for sample in samples
        if sample.legacy_split == "train" and phase in sample.subset_names
    ]
    evaluation = [
        sample for sample in samples if sample.legacy_split == "evaluation"
    ]
    expected = EXPECTED_TRAIN_10 if phase == "train_10pct" else EXPECTED_TRAIN_30
    if len(train) != expected or len(evaluation) != EXPECTED_EVALUATION:
        raise ValueError(
            f"Unexpected {phase} counts: train={len(train)}, eval={len(evaluation)}."
        )
    return train, evaluation


def render_inputs(
    original: Sequence[base.Sample],
    corrected: Sequence[base.Sample],
    image_paths: dict[str, Path],
    input_size: int,
) -> tuple[
    dict[str, dict[str, np.ndarray]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    sample_sets = {
        BASELINE_ID: original,
        CORRECTED_ID: corrected,
        BUFFER_ID: original,
    }
    cache: dict[str, dict[str, np.ndarray]] = {}
    diagnostics: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    for variant_id in (BASELINE_ID, CORRECTED_ID, BUFFER_ID):
        started = time.perf_counter()
        images, rows = base.render_variant_images(
            VARIANTS[variant_id], sample_sets[variant_id], image_paths, input_size
        )
        elapsed = time.perf_counter() - started
        cache[variant_id] = images
        diagnostics.extend(rows)
        digest = hashlib.sha256()
        for sample_id in sorted(images):
            digest.update(sample_id.encode("utf-8"))
            digest.update(images[sample_id].tobytes())
        timing_rows.append(
            {
                "variant": variant_id,
                "operation": "roi_rendering",
                "sample_count": len(images),
                "total_seconds": elapsed,
                "milliseconds_per_building": 1000 * elapsed / len(images),
                "rendered_input_sha256": digest.hexdigest(),
            }
        )
    return cache, diagnostics, timing_rows


def inference_benchmark(
    cache: dict[str, dict[str, np.ndarray]],
    evaluation_samples: Sequence[base.Sample],
    config: base.ExperimentConfig,
    repetitions: int = 5,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant_id in (BASELINE_ID, CORRECTED_ID, BUFFER_ID):
        images = np.stack(
            [cache[variant_id][sample.sample_id] for sample in evaluation_samples]
        )
        tensor = base.normalized_tensor(images)
        base.seed_everything(17)
        model = base.SmallDamageCNN(dropout=config.dropout)
        model.eval()
        pass_times: list[float] = []
        with torch.no_grad():
            for _ in range(repetitions):
                started = time.perf_counter()
                for offset in range(0, len(tensor), config.batch_size):
                    model(tensor[offset : offset + config.batch_size])
                pass_times.append(time.perf_counter() - started)
        median_seconds = statistics.median(pass_times)
        rows.append(
            {
                "variant": variant_id,
                "operation": "model_inference_benchmark",
                "sample_count": len(evaluation_samples),
                "repetitions": repetitions,
                "median_total_seconds": median_seconds,
                "milliseconds_per_building": (
                    1000 * median_seconds / len(evaluation_samples)
                ),
                "device": "cpu",
                "batch_size": config.batch_size,
            }
        )
    return rows


def run_phase(
    phase: str,
    variant_ids: Sequence[str],
    seeds: Sequence[int],
    original_samples: Sequence[base.Sample],
    corrected_samples_list: Sequence[base.Sample],
    image_cache: dict[str, dict[str, np.ndarray]],
    config: base.ExperimentConfig,
    output_dir: Path,
    results: dict[str, list[dict[str, Any]]],
) -> None:
    original_train, original_evaluation = samples_for_phase(original_samples, phase)
    corrected_train, corrected_evaluation = samples_for_phase(
        corrected_samples_list, phase
    )
    for variant_id in variant_ids:
        train_samples = corrected_train if variant_id == CORRECTED_ID else original_train
        evaluation_samples = (
            corrected_evaluation if variant_id == CORRECTED_ID else original_evaluation
        )
        for seed in seeds:
            run_id = f"{variant_id}__{phase}__seed{seed}"
            logger.info(f"RUN {run_id}", extra={"flush": True})
            run_row, predictions, curves, matrices = base.train_and_evaluate(
                run_id=run_id,
                variant=VARIANTS[variant_id],
                subset_name=phase,
                direction=DIRECTION,
                seed=seed,
                train_samples=train_samples,
                eval_samples=evaluation_samples,
                images_by_id=image_cache[variant_id],
                config=config,
                phase=phase,
            )
            per_event, per_event_matrices = tie.event_metrics_for_run(
                run_row, predictions
            )
            for row in per_event:
                row["phase"] = phase
                row["subset"] = phase
            for row in per_event_matrices:
                row["phase"] = phase
                row["subset"] = phase
            results["runs"].append(run_row)
            results["predictions"].extend(predictions)
            results["curves"].extend(curves)
            results["matrices"].extend(matrices)
            results["events"].extend(per_event)
            results["event_matrices"].extend(per_event_matrices)
            persist_results(output_dir, results)
            logger.info(
                f"DONE {run_id} {PRIMARY_METRIC}={run_row[PRIMARY_METRIC]:.4f}",
                extra={"flush": True},
            )


def persist_results(
    output_dir: Path, results: dict[str, list[dict[str, Any]]]
) -> None:
    filenames = {
        "runs": "classifier_run_metrics.csv",
        "predictions": "classifier_predictions.csv",
        "curves": "classifier_training_curves.csv",
        "matrices": "classifier_confusion_matrices.csv",
        "events": "classifier_event_metrics.csv",
        "event_matrices": "classifier_event_confusion_matrices.csv",
    }
    for key, filename in filenames.items():
        if results[key]:
            base.write_csv(output_dir / filename, results[key])


def aggregate_runs(
    run_rows: Sequence[dict[str, Any]], phase: str
) -> list[dict[str, Any]]:
    selected = [row for row in run_rows if row["subset"] == phase]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        grouped[str(row["variant"])].append(row)
    output: list[dict[str, Any]] = []
    for variant_id, rows in sorted(grouped.items()):
        result: dict[str, Any] = {
            "phase": phase,
            "variant": variant_id,
            "variant_name": VARIANTS[variant_id].display_name,
            "seed_count": len(rows),
            "train_count": int(rows[0]["train_count"]),
            "evaluation_count": int(rows[0]["eval_count"]),
        }
        for metric in AGGREGATE_FIELDS:
            summary = base.summarize_values([float(row[metric]) for row in rows])
            for statistic, value in summary.items():
                if statistic != "seed_count":
                    result[f"{metric}_{statistic}"] = value
        duration = base.summarize_values(
            [float(row["duration_seconds"]) for row in rows]
        )
        result["run_wall_seconds_mean"] = duration["mean"]
        result["run_wall_seconds_std"] = duration["std"]
        output.append(result)
    return output


def aggregate_events(
    event_rows: Sequence[dict[str, Any]], phase: str
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in event_rows:
        if row["phase"] == phase:
            grouped[(str(row["variant"]), str(row["event"]))].append(row)
    output: list[dict[str, Any]] = []
    for (variant_id, event), rows in sorted(grouped.items()):
        result: dict[str, Any] = {
            "phase": phase,
            "variant": variant_id,
            "event": event,
            "seed_count": len(rows),
            "evaluation_count": int(rows[0]["evaluation_count"]),
        }
        for metric in base.METRIC_FIELDS:
            summary = base.summarize_values([float(row[metric]) for row in rows])
            for statistic, value in summary.items():
                if statistic != "seed_count":
                    result[f"{metric}_{statistic}"] = value
        output.append(result)
    return output


def paired_comparisons(
    run_rows: Sequence[dict[str, Any]], phase: str
) -> list[dict[str, Any]]:
    selected = [row for row in run_rows if row["subset"] == phase]
    lookup = {
        (str(row["variant"]), int(row["seed"])): row for row in selected
    }
    variants = sorted({str(row["variant"]) for row in selected} - {BASELINE_ID})
    seeds = sorted({int(row["seed"]) for row in selected})
    metrics = (
        PRIMARY_METRIC,
        "equal_event_weighted_f1",
        "equal_event_balanced_accuracy",
        "equal_event_recall_major_damage",
        "equal_event_recall_destroyed",
    )
    output: list[dict[str, Any]] = []
    for candidate in variants:
        for metric in metrics:
            differences = [
                float(lookup[(candidate, seed)][metric])
                - float(lookup[(BASELINE_ID, seed)][metric])
                for seed in seeds
            ]
            summary = base.summarize_values(differences)
            output.append(
                {
                    "phase": phase,
                    "left_variant": candidate,
                    "right_variant": BASELINE_ID,
                    "metric": metric,
                    **summary,
                    "ci_includes_zero": summary["ci95_low"]
                    <= 0
                    <= summary["ci95_high"],
                    "paired_seed_wins": sum(value > 0 for value in differences),
                    "paired_seed_ties": sum(value == 0 for value in differences),
                    "paired_seed_losses": sum(value < 0 for value in differences),
                }
            )
    return output


def assess_candidate(
    candidate: str,
    phase: str,
    run_rows: Sequence[dict[str, Any]],
    event_aggregate_rows: Sequence[dict[str, Any]],
    paired_rows: Sequence[dict[str, Any]],
    deployable: bool,
) -> dict[str, Any]:
    primary = next(
        row
        for row in paired_rows
        if row["phase"] == phase
        and row["left_variant"] == candidate
        and row["metric"] == PRIMARY_METRIC
    )
    major = next(
        row
        for row in paired_rows
        if row["phase"] == phase
        and row["left_variant"] == candidate
        and row["metric"] == "equal_event_recall_major_damage"
    )
    destroyed = next(
        row
        for row in paired_rows
        if row["phase"] == phase
        and row["left_variant"] == candidate
        and row["metric"] == "equal_event_recall_destroyed"
    )
    event_differences: dict[str, float] = {}
    for event in (base.EVENT_IAN, base.EVENT_IDA):
        candidate_row = next(
            row
            for row in event_aggregate_rows
            if row["phase"] == phase
            and row["variant"] == candidate
            and row["event"] == event
        )
        baseline_row = next(
            row
            for row in event_aggregate_rows
            if row["phase"] == phase
            and row["variant"] == BASELINE_ID
            and row["event"] == event
        )
        event_differences[event] = (
            float(candidate_row["macro_f1_mean"])
            - float(baseline_row["macro_f1_mean"])
        )
    phase_runs = [row for row in run_rows if row["subset"] == phase]
    lookup = {
        (str(row["variant"]), int(row["seed"])): row for row in phase_runs
    }
    seeds = sorted({int(row["seed"]) for row in phase_runs})
    seed_differences = {
        str(seed): float(lookup[(candidate, seed)][PRIMARY_METRIC])
        - float(lookup[(BASELINE_ID, seed)][PRIMARY_METRIC])
        for seed in seeds
    }
    seed_winners: dict[str, str] = {}
    for seed in seeds:
        candidates = [row for row in phase_runs if int(row["seed"]) == seed]
        seed_winners[str(seed)] = max(
            candidates, key=lambda row: float(row[PRIMARY_METRIC])
        )["variant"]
    checks = {
        "positive_paired_95pct_ci": float(primary["ci95_low"]) > 0,
        "wins_both_events_vs_baseline": all(
            difference > 0 for difference in event_differences.values()
        ),
        "wins_every_paired_seed_vs_baseline": all(
            difference > 0 for difference in seed_differences.values()
        ),
        "major_recall_drop_within_5_points": float(major["mean"])
        >= -RELEVANT_RECALL_DROP,
        "destroyed_recall_drop_within_5_points": float(destroyed["mean"])
        >= -RELEVANT_RECALL_DROP,
        "deployable_without_oracle_adjustments": deployable,
    }
    scientific_checks = {
        key: value
        for key, value in checks.items()
        if key != "deployable_without_oracle_adjustments"
    }
    return {
        "phase": phase,
        "candidate": candidate,
        "deployable": deployable,
        "passes_scientific_rule": all(scientific_checks.values()),
        "eligible_for_keep": all(checks.values()),
        "checks": checks,
        "primary_paired_difference": primary,
        "major_recall_paired_difference": major,
        "destroyed_recall_paired_difference": destroyed,
        "event_macro_f1_differences": event_differences,
        "seed_macro_f1_differences": seed_differences,
        "winner_among_all_variants_by_seed": seed_winners,
    }


def create_result_figure(
    path: Path,
    aggregate_rows: Sequence[dict[str, Any]],
    paired_rows: Sequence[dict[str, Any]],
    phases: Sequence[str],
) -> None:
    colors = {
        BASELINE_ID: "#35618f",
        CORRECTED_ID: "#8b8f97",
        BUFFER_ID: "#c28b2c",
    }
    figure, axes = plt.subplots(len(phases), 3, figsize=(14, 4.4 * len(phases)))
    axes = np.atleast_2d(axes)
    for row_index, phase in enumerate(phases):
        selected = [row for row in aggregate_rows if row["phase"] == phase]
        order = [value for value in (BASELINE_ID, CORRECTED_ID, BUFFER_ID) if any(
            row["variant"] == value for row in selected
        )]
        axis = axes[row_index, 0]
        for index, variant_id in enumerate(order):
            row = next(row for row in selected if row["variant"] == variant_id)
            mean = float(row[f"{PRIMARY_METRIC}_mean"])
            low = float(row[f"{PRIMARY_METRIC}_ci95_low"])
            high = float(row[f"{PRIMARY_METRIC}_ci95_high"])
            axis.errorbar(
                index,
                mean,
                yerr=[[mean - low], [high - mean]],
                fmt="o",
                color=colors[variant_id],
                capsize=5,
            )
        axis.set_xticks(
            range(len(order)), [VARIANTS[value].display_name for value in order], rotation=15
        )
        axis.set_ylabel("Equal-event macro F1")
        axis.set_title(f"{phase.replace('_', ' ').upper()}: performance")

        axis = axes[row_index, 1]
        comparisons = [
            row
            for row in paired_rows
            if row["phase"] == phase and row["metric"] == PRIMARY_METRIC
        ]
        for index, row in enumerate(comparisons):
            mean = float(row["mean"])
            low = float(row["ci95_low"])
            high = float(row["ci95_high"])
            axis.errorbar(
                mean,
                index,
                xerr=[[mean - low], [high - mean]],
                fmt="o",
                color=colors[row["left_variant"]],
                capsize=5,
            )
        axis.axvline(0, color="#202124", linewidth=1)
        axis.set_yticks(
            range(len(comparisons)),
            [VARIANTS[row["left_variant"]].display_name for row in comparisons],
        )
        axis.set_xlabel("Paired macro-F1 difference vs Original 0%")
        axis.set_title("Paired difference (95% CI)")

        axis = axes[row_index, 2]
        positions = np.arange(len(order))
        width = 0.36
        major = [
            next(row for row in selected if row["variant"] == variant_id)[
                "equal_event_recall_major_damage_mean"
            ]
            for variant_id in order
        ]
        destroyed = [
            next(row for row in selected if row["variant"] == variant_id)[
                "equal_event_recall_destroyed_mean"
            ]
            for variant_id in order
        ]
        axis.bar(positions - width / 2, major, width, label="Major", color="#35618f")
        axis.bar(
            positions + width / 2,
            destroyed,
            width,
            label="Destroyed",
            color="#c28b2c",
        )
        axis.set_xticks(
            positions, [VARIANTS[value].display_name for value in order], rotation=15
        )
        axis.set_ylim(0, 1)
        axis.set_ylabel("Equal-event recall")
        axis.set_title("Minority-class guardrails")
        axis.legend(frameon=False)
        for axis in axes[row_index]:
            axis.grid(axis="y", color="#d8dde3", linewidth=0.7)
            axis.set_axisbelow(True)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    figure.suptitle(
        "UAV-P05 classifier: alignment oracle and practical buffer",
        fontsize=15,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def create_confusion_figure(
    path: Path,
    event_matrix_rows: Sequence[dict[str, Any]],
    phase: str,
    variants: Sequence[str],
) -> None:
    selected = [row for row in event_matrix_rows if row["phase"] == phase]
    matrices: dict[tuple[str, str, int], np.ndarray] = defaultdict(
        lambda: np.zeros((len(base.LABELS), len(base.LABELS)), dtype=float)
    )
    for row in selected:
        key = (str(row["variant"]), str(row["event"]), int(row["seed"]))
        true_index = base.LABEL_TO_ID[str(row["true_label"])]
        predicted_index = base.LABEL_TO_ID[str(row["predicted_label"])]
        matrices[key][true_index, predicted_index] = float(row["count"])
    figure, axes = plt.subplots(1, len(variants), figsize=(5.0 * len(variants), 4.6))
    axes = np.atleast_1d(axes)
    image = None
    for axis, variant_id in zip(axes, variants):
        normalized: list[np.ndarray] = []
        for event in (base.EVENT_IAN, base.EVENT_IDA):
            event_matrices = [
                matrix
                for (variant, selected_event, _), matrix in matrices.items()
                if variant == variant_id and selected_event == event
            ]
            for matrix in event_matrices:
                totals = matrix.sum(axis=1, keepdims=True)
                normalized.append(
                    np.divide(
                        matrix,
                        totals,
                        out=np.zeros_like(matrix),
                        where=totals > 0,
                    )
                )
        mean_matrix = np.mean(normalized, axis=0)
        image = axis.imshow(mean_matrix, vmin=0, vmax=1, cmap="Blues")
        for true_index in range(len(base.LABELS)):
            for predicted_index in range(len(base.LABELS)):
                value = mean_matrix[true_index, predicted_index]
                axis.text(
                    predicted_index,
                    true_index,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.55 else "#202124",
                    fontsize=8,
                )
        axis.set_title(VARIANTS[variant_id].display_name)
        axis.set_xticks(range(4), ("No", "Minor", "Major", "Destroyed"), rotation=35)
        axis.set_yticks(range(4), ("No", "Minor", "Major", "Destroyed"))
        axis.set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    figure.suptitle(
        f"UAV-P05 {phase.replace('_', ' ').upper()} confusion matrices\n"
        "equal weight per event and seed"
    )
    if image is not None:
        color_axis = figure.add_axes((0.92, 0.20, 0.015, 0.62))
        figure.colorbar(image, cax=color_axis)
    figure.subplots_adjust(left=0.07, right=0.89, bottom=0.23, top=0.80, wspace=0.30)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def validate_artifacts(
    results: dict[str, list[dict[str, Any]]],
    ran_confirmation: bool,
    manifest_rows: Sequence[dict[str, str]],
    train_10_ids: set[str],
    alpha_audit: dict[str, Any],
) -> dict[str, Any]:
    expected_keys = {
        (variant, "train_10pct", seed)
        for variant in (BASELINE_ID, CORRECTED_ID, BUFFER_ID)
        for seed in INITIAL_SEEDS
    }
    if ran_confirmation:
        expected_keys |= {
            (variant, "train_30pct", seed)
            for variant in (BASELINE_ID, BUFFER_ID)
            for seed in CONFIRMATION_SEEDS
        }
    actual_keys = {
        (str(row["variant"]), str(row["subset"]), int(row["seed"]))
        for row in results["runs"]
    }
    predictions_per_run = Counter(row["run_id"] for row in results["predictions"])
    curves_per_run = Counter(row["run_id"] for row in results["curves"])
    matrices_per_run = Counter(row["run_id"] for row in results["matrices"])
    events_per_run = Counter(row["run_id"] for row in results["events"])
    event_matrices_per_run = Counter(
        row["run_id"] for row in results["event_matrices"]
    )
    initialization_hashes: dict[tuple[str, int], set[str]] = defaultdict(set)
    for row in results["runs"]:
        initialization_hashes[(str(row["subset"]), int(row["seed"]))].add(
            str(row["initialization_hash"])
        )
    train_rows = [row for row in manifest_rows if row["role"] == "train"]
    evaluation_rows = [row for row in manifest_rows if row["role"] == "evaluation"]
    checks = {
        "complete_preregistered_run_grid": actual_keys == expected_keys,
        "unique_run_ids": len({row["run_id"] for row in results["runs"]})
        == len(results["runs"]),
        "paired_initialization_within_phase_and_seed": all(
            len(values) == 1 for values in initialization_hashes.values()
        ),
        "331_predictions_per_run": all(
            predictions_per_run[row["run_id"]] == EXPECTED_EVALUATION
            for row in results["runs"]
        ),
        "25_training_epochs_per_run": all(
            curves_per_run[row["run_id"]] == 25 for row in results["runs"]
        ),
        "16_confusion_cells_per_run": all(
            matrices_per_run[row["run_id"]] == 16 for row in results["runs"]
        ),
        "two_event_rows_per_run": all(
            events_per_run[row["run_id"]] == 2 for row in results["runs"]
        ),
        "32_event_confusion_cells_per_run": all(
            event_matrices_per_run[row["run_id"]] == 32
            for row in results["runs"]
        ),
        "fixed_207_training_rows": len(train_rows) == EXPECTED_TRAIN_30,
        "fixed_331_evaluation_rows": len(evaluation_rows) == EXPECTED_EVALUATION,
        "nested_69_training_ids": len(train_10_ids) == EXPECTED_TRAIN_10
        and train_10_ids <= {row["sample_id"] for row in train_rows},
        "four_approved_official_train_orthomosaics": {
            row["orthomosaic"] for row in manifest_rows
        }
        == set(geometry.APPROVED_ORTHOMOSAICS)
        and all(row["official_source_split"] == "Train" for row in manifest_rows),
        "corrected_alpha_policy_passed": alpha_audit["status"] == "pass",
    }
    result = {
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
        "counts": {
            "expected_runs": len(expected_keys),
            "actual_runs": len(actual_keys),
            "predictions": len(results["predictions"]),
            "training_curve_rows": len(results["curves"]),
            "confusion_matrix_rows": len(results["matrices"]),
            "event_metric_rows": len(results["events"]),
            "event_confusion_matrix_rows": len(results["event_matrices"]),
        },
        "missing_run_keys": sorted(expected_keys - actual_keys),
        "unexpected_run_keys": sorted(actual_keys - expected_keys),
    }
    if result["status"] != "pass":
        raise RuntimeError(json.dumps(base.json_ready(result), indent=2))
    return result


def _load_original_samples(args):
    """Read the original sample assignments and check that all source images exist."""
    manifest_rows = geometry.load_manifest(args.manifest)
    leakage_audit = geometry.validate_manifest_leakage(manifest_rows)
    train_10_ids = nested_train_10_ids(args.source_manifest)
    audit_samples = geometry.load_samples(manifest_rows, args.data_root, "all")
    original_samples = classifier_samples(
        manifest_rows, audit_samples, train_10_ids
    )
    image_paths = {
        orthomosaic: geometry.imagery_path(args.data_root, orthomosaic)
        for orthomosaic in geometry.APPROVED_ORTHOMOSAICS
    }
    missing = [str(path) for path in image_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing approved local imagery: " + ", ".join(missing))
    return image_paths, leakage_audit, manifest_rows, original_samples, train_10_ids


def _configure_training(source_metadata, args):
    """Build the model settings and persist the protocol used to interpret the results."""
    config = base.ExperimentConfig(
        input_size=96,
        epochs=25,
        batch_size=16,
        learning_rate=1e-3,
        weight_decay=1e-4,
        dropout=0.20,
        initial_seeds=INITIAL_SEEDS,
        final_seeds=CONFIRMATION_SEEDS,
        normalization="uint8 / 127.5 - 1.0",
        augmentation="none",
        loss="cross_entropy",
        class_weighting="n / (4 * class_count), computed from each fixed TRAIN subset",
        optimizer="AdamW",
        scheduler="none",
        checkpoint_policy="final epoch; no early stopping",
        phash_threshold=base.PHASH_THRESHOLD,
        relevant_recall_drop=RELEVANT_RECALL_DROP,
        torch_version=torch.__version__,
        device="cpu",
    )
    configuration = {
        "experiment_id": EXPERIMENT_ID,
        "created_date": CREATED_DATE,
        "config": asdict(config),
        "architecture": {
            "name": "SmallDamageCNN",
            "reference": "identical to UAV-P04",
            "input_size": "96x96 RGB",
            "pretrained_weights": False,
            "all_weights_trainable": True,
        },
        "phases": {
            "train_10pct": {
                "train_count": EXPECTED_TRAIN_10,
                "seeds": list(INITIAL_SEEDS),
                "variants": [BASELINE_ID, CORRECTED_ID, BUFFER_ID],
            },
            "train_30pct_confirmation_if_eligible": {
                "train_count": EXPECTED_TRAIN_30,
                "seeds": list(CONFIRMATION_SEEDS),
                "variants": [BASELINE_ID, BUFFER_ID],
            },
            "train_20pct_removed_before_results": True,
        },
        "variants": [asdict(VARIANTS[key]) for key in VARIANTS],
        "correction": {
            "source_revision": source_metadata["revision"],
            "rule": "translate with the official adjustment whose start is nearest to the polygon",
            "availability": "oracle/reference only; unavailable by default for a new orthomosaic",
        },
        "roi_rendering": {
            "baseline": "original polygon 0% axis-aligned bounding box",
            "corrected_reference": "corrected polygon 0% axis-aligned bounding box",
            "practical_buffer": "original polygon bounding box expanded by 10% per corresponding side",
            "resize": "bilinear RGB; nearest alpha",
            "aspect_ratio": "preserved with symmetric black square padding",
            "invalid_pixels": "alpha == 0 RGB black-filled",
            "global_autocontrast": False,
            "median_filter": False,
            "fully_masked_building": False,
            "random_translation": False,
        },
        "primary_metric": PRIMARY_METRIC,
        "selection_rule": (
            "Positive paired 95% CI, wins both events and every paired seed, "
            "and no mean major/destroyed recall drop above 0.05. The corrected "
            "oracle is not deployable and cannot receive KEEP."
        ),
        "source_paths": {
            "fixed_tiebreak_manifest": "reports/preprocessing/uav_p04_tiebreak/uav_p04_tiebreak_manifest.csv",
            "nested_subset_manifest": "reports/preprocessing/uav_p04_classifier/uav_p04_looo_manifest.csv",
            "geometry_summary": "reports/preprocessing/uav_p05_polygon_alignment/summary.json",
        },
        "test_access": {
            "legacy_internal_test_manifest_rows_read": 0,
            "legacy_internal_test_annotation_objects_decoded": 0,
            "legacy_internal_test_pixel_reads": 0,
            "official_test_files_read": 0,
            "final_event_reads": 0,
        },
    }
    (args.output_dir / "classifier_config.json").write_text(
        json.dumps(base.json_ready(configuration), indent=2) + "\n",
        encoding="utf-8",
    )
    return config, configuration


def _run_training_grid(original_samples, corrected_samples_list, image_cache, config, args):
    """Run the scheduled comparisons and restore the original direction mapping on exit."""
    original_direction = base.DIRECTIONS.get(DIRECTION)
    base.DIRECTIONS[DIRECTION] = {
        "train_event": "Hurricane Ian + Hurricane Ida",
        "eval_event": "Hurricane Ian + Hurricane Ida",
    }
    results: dict[str, list[dict[str, Any]]] = {
        "runs": [],
        "predictions": [],
        "curves": [],
        "matrices": [],
        "events": [],
        "event_matrices": [],
    }
    try:
        run_phase(
            "train_10pct",
            (BASELINE_ID, CORRECTED_ID, BUFFER_ID),
            INITIAL_SEEDS,
            original_samples,
            corrected_samples_list,
            image_cache,
            config,
            args.output_dir,
            results,
        )
        aggregate_10 = aggregate_runs(results["runs"], "train_10pct")
        event_10 = aggregate_events(results["events"], "train_10pct")
        paired_10 = paired_comparisons(results["runs"], "train_10pct")
        buffer_10_assessment = assess_candidate(
            BUFFER_ID,
            "train_10pct",
            results["runs"],
            event_10,
            paired_10,
            deployable=True,
        )
        corrected_10_assessment = assess_candidate(
            CORRECTED_ID,
            "train_10pct",
            results["runs"],
            event_10,
            paired_10,
            deployable=False,
        )
        ran_confirmation = buffer_10_assessment["eligible_for_keep"]
        aggregate_30: list[dict[str, Any]] = []
        event_30: list[dict[str, Any]] = []
        paired_30: list[dict[str, Any]] = []
        buffer_30_assessment: dict[str, Any] | None = None
        if ran_confirmation:
            logger.info("TRAIN-10% GATE PASSED; STARTING TRAIN-30% CONFIRMATION", extra={"flush": True})
            run_phase(
                "train_30pct",
                (BASELINE_ID, BUFFER_ID),
                CONFIRMATION_SEEDS,
                original_samples,
                corrected_samples_list,
                image_cache,
                config,
                args.output_dir,
                results,
            )
            aggregate_30 = aggregate_runs(results["runs"], "train_30pct")
            event_30 = aggregate_events(results["events"], "train_30pct")
            paired_30 = paired_comparisons(results["runs"], "train_30pct")
            buffer_30_assessment = assess_candidate(
                BUFFER_ID,
                "train_30pct",
                results["runs"],
                event_30,
                paired_30,
                deployable=True,
            )
    finally:
        if original_direction is None:
            base.DIRECTIONS.pop(DIRECTION, None)
        else:
            base.DIRECTIONS[DIRECTION] = original_direction

    aggregate_rows = [*aggregate_10, *aggregate_30]
    event_aggregate_rows = [*event_10, *event_30]
    paired_rows = [*paired_10, *paired_30]
    base.write_csv(args.output_dir / "classifier_comparison.csv", aggregate_rows)
    base.write_csv(args.output_dir / "classifier_event_comparison.csv", event_aggregate_rows)
    base.write_csv(args.output_dir / "classifier_paired_differences.csv", paired_rows)
    return (
        aggregate_10, aggregate_30, aggregate_rows,
        buffer_10_assessment, buffer_30_assessment,
        corrected_10_assessment, paired_rows, ran_confirmation,
        results,
    )


def _assess_confirmation(ran_confirmation, buffer_30_assessment, corrected_10_assessment):
    """Apply the prespecified confirmation rule to the two candidate adjustments."""
    if ran_confirmation and buffer_30_assessment is not None:
        if buffer_30_assessment["eligible_for_keep"]:
            decision = "KEEP"
            conclusion = "THE PRACTICAL 10% BUFFER PASSED THE STRICT 30% CONFIRMATION"
        elif (
            float(buffer_30_assessment["primary_paired_difference"]["mean"]) > 0
            and buffer_30_assessment["checks"][
                "major_recall_drop_within_5_points"
            ]
            and buffer_30_assessment["checks"][
                "destroyed_recall_drop_within_5_points"
            ]
        ):
            decision = "NEEDS FULL DATA"
            conclusion = "THE BUFFER SIGNAL WAS POSITIVE BUT NOT STABLE ENOUGH TO KEEP"
        else:
            decision = "REJECT"
            conclusion = "THE PRACTICAL BUFFER FAILED THE 30% CONFIRMATION"
    elif corrected_10_assessment["passes_scientific_rule"]:
        decision = "NEEDS FULL DATA"
        conclusion = (
            "ONLY THE NON-DEPLOYABLE CORRECTED-POLYGON ORACLE PASSED; "
            "A GENERAL ALIGNMENT METHOD IS STILL NEEDED"
        )
    else:
        decision = "REJECT"
        conclusion = "NO PRACTICAL CANDIDATE PASSED THE PREREGISTERED TRAIN-10% GATE"
    return (
        conclusion, decision,
    )


def _plot_results(args, aggregate_rows, paired_rows, phases, ran_confirmation, results):
    """Save the comparison and confusion plots for the phases actually run."""
    create_result_figure(
        args.local_output_dir / "UAV-P05_classifier_results.png",
        aggregate_rows,
        paired_rows,
        phases,
    )
    confusion_phase = "train_30pct" if ran_confirmation else "train_10pct"
    confusion_variants = (
        (BASELINE_ID, BUFFER_ID)
        if ran_confirmation
        else (BASELINE_ID, CORRECTED_ID, BUFFER_ID)
    )
    create_confusion_figure(
        args.local_output_dir / "UAV-P05_classifier_confusion-matrices.png",
        results["event_matrices"],
        confusion_phase,
        confusion_variants,
    )


def main() -> None:
    args = parse_args()
    if args.data_root.name != base.DATASET_NAME:
        raise ValueError(f"--data-root must be the {base.DATASET_NAME} directory.")
    geometry_summary = validate_geometry_gate(args.geometry_summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.local_output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    experiment_start = time.perf_counter()

    image_paths, leakage_audit, manifest_rows, original_samples, train_10_ids = _load_original_samples(
        args
    )
    adjustments, source_metadata = geometry.load_and_validate_adjustments(
        args.data_root
    )
    corrected_samples_list, correction_mapping = corrected_samples(
        original_samples, adjustments, image_paths
    )
    alpha_audit = verify_alpha_policy(corrected_samples_list, image_paths)

    config, configuration = _configure_training(source_metadata, args)
    base.write_csv(args.output_dir / "classifier_correction_mapping.csv", correction_mapping)
    (args.output_dir / "classifier_alpha_audit.json").write_text(
        json.dumps(base.json_ready(alpha_audit), indent=2) + "\n", encoding="utf-8"
    )

    image_cache, roi_rows, timing_rows = render_inputs(
        original_samples, corrected_samples_list, image_paths, config.input_size
    )
    _, evaluation_samples = samples_for_phase(original_samples, "train_10pct")
    timing_rows.extend(
        inference_benchmark(image_cache, evaluation_samples, config)
    )
    base.write_csv(args.output_dir / "classifier_roi_diagnostics.csv", roi_rows)
    base.write_csv(
        args.output_dir / "classifier_roi_diagnostic_summary.csv",
        tie.aggregate_roi_diagnostics(roi_rows),
    )
    base.write_csv(args.output_dir / "classifier_timing.csv", timing_rows)

    (
        aggregate_10, aggregate_30, aggregate_rows,
        buffer_10_assessment, buffer_30_assessment,
        corrected_10_assessment, paired_rows, ran_confirmation,
        results,
    ) = _run_training_grid(original_samples, corrected_samples_list, image_cache, config, args)

    (
        conclusion, decision,
    ) = _assess_confirmation(ran_confirmation, buffer_30_assessment, corrected_10_assessment)

    artifact_validation = validate_artifacts(
        results, ran_confirmation, manifest_rows, train_10_ids, alpha_audit
    )
    (args.output_dir / "classifier_artifact_validation.json").write_text(
        json.dumps(base.json_ready(artifact_validation), indent=2) + "\n",
        encoding="utf-8",
    )
    phases = ["train_10pct"] + (["train_30pct"] if ran_confirmation else [])
    _plot_results(args, aggregate_rows, paired_rows, phases, ran_confirmation, results)
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "created_date": CREATED_DATE,
        "status": "complete",
        "decision": decision,
        "conclusion": conclusion,
        "geometry_gate": {
            "material_problem": geometry_summary["material_problem_gate"],
            "selected_buffer": geometry_summary["buffer_selection"],
            "overall_geometry": geometry_summary["overall_geometry"],
        },
        "train_10pct": {
            "variants": aggregate_10,
            "buffer_assessment": buffer_10_assessment,
            "corrected_oracle_assessment": corrected_10_assessment,
        },
        "train_30pct_confirmation": {
            "performed": ran_confirmation,
            "variants": aggregate_30,
            "buffer_assessment": buffer_30_assessment,
        },
        "run_counts": {
            "completed": len(results["runs"]),
            "failed": 0,
            "train_20pct_runs": 0,
        },
        "data_counts": {
            "train_10pct": EXPECTED_TRAIN_10,
            "train_30pct": EXPECTED_TRAIN_30,
            "fixed_evaluation": EXPECTED_EVALUATION,
        },
        "alpha_audit": alpha_audit,
        "leakage_audit": leakage_audit,
        "artifact_validation": artifact_validation,
        "test_access": configuration["test_access"],
        "inference_availability": {
            "corrected_reference": "oracle only; not assumed available for a new orthomosaic",
            "original_buffer_10pct": "deterministic and available from the released polygon",
        },
        "source_metadata": source_metadata,
        "visual_evidence": {
            "local_only": True,
            "result_figure": "UAV-P05_classifier_results.png",
            "confusion_figure": "UAV-P05_classifier_confusion-matrices.png",
        },
        "execution": {
            "duration_seconds": time.perf_counter() - experiment_start,
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
        },
        "limitations": [
            "Only four development orthomosaics from two hurricane events are used.",
            "Evaluation is orthomosaic-held-out, not disaster-event-held-out.",
            "The corrected-polygon variant uses manual reference vectors unavailable by default for a new event.",
            "The reference CNN is trained from scratch on small fixed subsets.",
            "TRAIN-20% was deliberately removed before results under Miguel's protocol correction.",
        ],
    }
    (args.output_dir / "classifier_summary.json").write_text(
        json.dumps(base.json_ready(summary), indent=2) + "\n", encoding="utf-8"
    )
    logger.info("UAV-P05 CLASSIFIER COMPLETE", extra={"flush": True})
    logger.info(
        json.dumps(
            base.json_ready(
                {
                    "decision": decision,
                    "conclusion": conclusion,
                    "train_30pct_performed": ran_confirmation,
                    "buffer_train_10pct": buffer_10_assessment,
                    "corrected_oracle_train_10pct": corrected_10_assessment,
                    "buffer_train_30pct": buffer_30_assessment,
                }
            ),
            indent=2,
        ),
        extra={"flush": True},
    )


if __name__ == "__main__":
    main()
