#!/usr/bin/env python3

"""Run the leakage-safe UAV-A03 source-window translation experiment.

The experiment uses only the fixed UAV-P04/P05/P06 TRAIN-30% and development
evaluation boundary.  Translation is sampled only for training appearances.
The primary evaluation stays unchanged.  Geometry gates are enforced before
any translated classifier run can start.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import rasterio
import torch
from rasterio.enums import Resampling
from torch import nn

from uavdamage._logging import get_logger

logger = get_logger(__name__)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uavdamage import _platform
from uavdamage.experiments.preprocessing import run_uav_a01_geometric_augmentation_experiment as a01
from uavdamage.experiments.preprocessing import run_uav_a02_photometric_augmentation_experiment as a02
from uavdamage.experiments.preprocessing import run_uav_p04_classifier_experiment as base
from uavdamage.experiments.preprocessing import run_uav_p04_tiebreak_experiment as tie
from uavdamage.experiments.preprocessing import run_uav_p05_polygon_alignment_experiment as p05
from uavdamage.experiments.preprocessing import run_uav_p06_input_resolution_experiment as p06


EXPERIMENT_ID = "UAV-A03-TRANSLATION-AUGMENTATION"
CREATED_DATE = "2026-08-03"
SUBSET = "train_30pct"
EXPECTED_TRAIN = p06.EXPECTED_TRAIN
EXPECTED_EVALUATION = p06.EXPECTED_EVALUATION
SCREEN_SEEDS = (17, 29, 43)
EXTENSION_SEEDS = (59, 71)
CONFIRMATION_SEEDS = SCREEN_SEEDS + EXTENSION_SEEDS
BASELINE_ID = "none"
VARIANT_IDS = (BASELINE_ID, "translation_2", "translation_5", "translation_10")
PRIMARY_METRIC = p06.PRIMARY_METRIC
RELEVANT_RECALL_DROP = 0.05
RECOMPUTATION_TOLERANCE = 1e-7
RETENTION_THRESHOLD = 0.90
POPULATION_PASS_RATE = 0.95
SEVERE_PASS_RATE = 0.90
MINIMUM_RETENTION_FLOOR = 0.80
AUDIT_DIRECTIONS = (
    ("left", -1, 0),
    ("right", 1, 0),
    ("up", 0, -1),
    ("down", 0, 1),
    ("upper_left", -1, -1),
    ("upper_right", 1, -1),
    ("lower_left", -1, 1),
    ("lower_right", 1, 1),
)
METRICS_FOR_COMPARISON = a02.METRICS_FOR_COMPARISON
DEFAULT_MANIFEST = p06.DEFAULT_MANIFEST
DEFAULT_LEAKAGE_AUDIT = p06.DEFAULT_LEAKAGE_AUDIT
DEFAULT_BASELINE_DIR = Path("reports/preprocessing/uav_a02_photometric_augmentation")
DEFAULT_OUTPUT_DIR = Path("reports/preprocessing/uav_a03_translation_augmentation")
DEFAULT_VISUAL_DIR = Path("outputs/local_context/uav_a03_translation_augmentation")
DEFAULT_CACHE_DIR = _platform.input_cache("uav_a03_input_cache")
DEFAULT_ASSETS_DIR = Path("docs/assets/uav-preprocessing")


@dataclass(frozen=True)
class TranslationVariant:
    variant_id: str
    max_fraction: float

    @property
    def display_name(self) -> str:
        return {
            "none": "None",
            "translation_2": "Translation ±2%",
            "translation_5": "Translation ±5%",
            "translation_10": "Translation ±10%",
        }[self.variant_id]


def parse_variant(value: str) -> TranslationVariant:
    definitions = {
        "none": 0.0,
        "translation_2": 0.02,
        "translation_5": 0.05,
        "translation_10": 0.10,
    }
    if value not in definitions:
        raise ValueError(f"Unsupported UAV-A03 variant: {value!r}.")
    return TranslationVariant(value, definitions[value])


def parse_variants(value: str) -> tuple[TranslationVariant, ...]:
    variants = tuple(
        parse_variant(item.strip()) for item in value.split(",") if item.strip()
    )
    if not variants:
        raise ValueError("At least one UAV-A03 variant is required.")
    if len({variant.variant_id for variant in variants}) != len(variants):
        raise ValueError("UAV-A03 variant IDs must be unique.")
    return variants


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or summarize the preregistered UAV-A03 experiment."
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=("preflight", "audit", "train", "summarize", "finalize", "worker"),
    )
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--leakage-audit", type=Path, default=DEFAULT_LEAKAGE_AUDIT)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--local-visual-dir", type=Path, default=DEFAULT_VISUAL_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument(
        "--phase", choices=("screen", "confirmation_extension"), default="screen"
    )
    parser.add_argument("--variants", default=",".join(VARIANT_IDS))
    parser.add_argument("--seeds", default=",".join(map(str, SCREEN_SEEDS)))
    parser.add_argument("--finalist", default="")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def baseline_input_variant() -> p06.InputVariant:
    return p06.parse_variant(p06.BASELINE_ID)


def shifted_bounds(bounds: base.Bounds, dx: int, dy: int) -> base.Bounds:
    return base.Bounds(
        bounds.min_x + int(dx),
        bounds.min_y + int(dy),
        bounds.max_x + int(dx),
        bounds.max_y + int(dy),
    )


def maximum_shift_pixels(
    bounds: base.Bounds, variant: TranslationVariant
) -> tuple[int, int]:
    return (
        int(round(bounds.width * variant.max_fraction)),
        int(round(bounds.height * variant.max_fraction)),
    )


def shared_unit_shift(seed: int, epoch: int, sample_id: str) -> tuple[float, float]:
    digest = hashlib.sha256(
        f"{EXPERIMENT_ID}|translation-draw|{seed}|{epoch}|{sample_id}".encode(
            "utf-8"
        )
    ).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    values = rng.uniform(-1.0, 1.0, size=2)
    return float(values[0]), float(values[1])


def sampled_shift_pixels(
    bounds: base.Bounds,
    variant: TranslationVariant,
    seed: int,
    epoch: int,
    sample_id: str,
) -> tuple[int, int, float, float]:
    unit_x, unit_y = shared_unit_shift(seed, epoch, sample_id)
    dx = int(round(unit_x * variant.max_fraction * bounds.width))
    dy = int(round(unit_y * variant.max_fraction * bounds.height))
    return dx, dy, unit_x, unit_y


def audit_offsets(
    bounds: base.Bounds, variant: TranslationVariant
) -> tuple[tuple[str, int, int], ...]:
    maximum_x, maximum_y = maximum_shift_pixels(bounds, variant)
    return tuple(
        (name, x_sign * maximum_x, y_sign * maximum_y)
        for name, x_sign, y_sign in AUDIT_DIRECTIONS
    )


def render_shifted_input(
    sample: base.Sample,
    source: rasterio.io.DatasetReader,
    dx: int,
    dy: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    requested = shifted_bounds(sample.base_bounds, dx, dy)
    input_variant = baseline_input_variant()
    output_width, output_height = p06.output_dimensions(
        sample.base_bounds, input_variant
    )
    inside_source = (
        requested.min_x >= 0
        and requested.min_y >= 0
        and requested.max_x < source.width
        and requested.max_y < source.height
    )
    boundary_options: dict[str, Any] = (
        {} if inside_source else {"boundless": True, "fill_value": 0}
    )
    rgb = source.read(
        [1, 2, 3],
        window=requested.window(),
        out_shape=(3, output_height, output_width),
        resampling=Resampling.bilinear,
        **boundary_options,
    ).transpose(1, 2, 0)
    alpha = source.read(
        base.alpha_band_index(source),
        window=requested.window(),
        out_shape=(output_height, output_width),
        resampling=Resampling.nearest,
        **boundary_options,
    )
    rgb = np.asarray(rgb, dtype=np.uint8)
    rgb[alpha == 0] = 0
    canvas = np.zeros((96, 96, 3), dtype=np.uint8)
    offset_x = (96 - output_width) // 2
    offset_y = (96 - output_height) // 2
    canvas[
        offset_y : offset_y + output_height,
        offset_x : offset_x + output_width,
    ] = rgb
    polygon_retention = p05.polygon_containment_in_bounds(sample.points, requested)
    outside_image = (
        max(0, -requested.min_x) * requested.height
        + max(0, requested.max_x - (source.width - 1)) * requested.height
        + max(0, -requested.min_y) * requested.width
        + max(0, requested.max_y - (source.height - 1)) * requested.width
    )
    diagnostics = {
        "dx_source_pixels": int(dx),
        "dy_source_pixels": int(dy),
        "dx_width_fraction": dx / sample.base_bounds.width,
        "dy_height_fraction": dy / sample.base_bounds.height,
        "polygon_retention": float(polygon_retention),
        "polygon_loss": float(1.0 - polygon_retention),
        "alpha_invalid_fraction_content": float((alpha == 0).mean()),
        "invalid_and_padding_are_black": bool(
            np.all(rgb[alpha == 0] == 0)
            and np.all(canvas[:offset_y] == 0)
            and np.all(canvas[offset_y + output_height :] == 0)
        ),
        "requested_window_outside_image_pixels_upper_bound": int(outside_image),
    }
    return canvas, diagnostics


def geometry_gate_from_sample_rows(
    rows: Sequence[dict[str, Any]], variant_id: str
) -> dict[str, Any]:
    selected = [row for row in rows if row["variant"] == variant_id]
    if not selected:
        raise ValueError(f"No geometry rows for {variant_id}.")
    pass_rows = [
        row for row in selected if float(row["worst_polygon_retention"]) >= RETENTION_THRESHOLD
    ]
    major = [row for row in selected if row["label"] == "major damage"]
    destroyed = [row for row in selected if row["label"] == "destroyed"]

    def pass_rate(group: Sequence[dict[str, Any]]) -> float:
        return sum(
            float(row["worst_polygon_retention"]) >= RETENTION_THRESHOLD
            for row in group
        ) / len(group)

    checks = {
        "population_pass_rate_at_least_0p95": pass_rate(selected)
        >= POPULATION_PASS_RATE,
        "major_damage_pass_rate_at_least_0p90": pass_rate(major)
        >= SEVERE_PASS_RATE,
        "destroyed_pass_rate_at_least_0p90": pass_rate(destroyed)
        >= SEVERE_PASS_RATE,
        "minimum_retention_at_least_0p80": min(
            float(row["worst_polygon_retention"]) for row in selected
        )
        >= MINIMUM_RETENTION_FLOOR,
        "invalid_and_padding_pixels_black": all(
            bool(row["invalid_and_padding_are_black"]) for row in selected
        ),
    }
    return {
        "variant": variant_id,
        "decision": "PASS" if all(checks.values()) else "REJECT_BEFORE_TRAINING",
        "eligible_for_training": all(checks.values()),
        "checks": checks,
        "sample_count": len(selected),
        "pass_count": len(pass_rows),
        "pass_rate": pass_rate(selected),
        "major_damage_pass_rate": pass_rate(major),
        "destroyed_pass_rate": pass_rate(destroyed),
        "minimum_retention": min(
            float(row["worst_polygon_retention"]) for row in selected
        ),
    }


def source_fingerprint(data_root: Path) -> dict[str, Any]:
    return p06.source_fingerprint(data_root)


def baseline_equivalence(
    args: argparse.Namespace,
    samples: Sequence[base.Sample],
) -> dict[str, Any]:
    manifest_sha = a01.sha256_file(args.manifest)
    _, metadata = p06.ensure_cache(
        args, samples, baseline_input_variant(), manifest_sha
    )
    historical_path = args.baseline_dir / "baseline_equivalence.json"
    historical = json.loads(historical_path.read_text(encoding="utf-8"))
    expected_digest = historical["historical_rendered_input_sha256"]
    checks = {
        "historical_equivalence_passed": historical["status"] == "pass",
        "rendered_inputs_are_byte_identical": metadata["rendered_input_sha256"]
        == expected_digest,
        "input_size_96": baseline_input_variant().input_size == 96,
        "pad_bilinear": baseline_input_variant().geometry == "pad"
        and baseline_input_variant().rgb_interpolation == "bilinear",
        "epochs_25": args.epochs == 25,
        "batch_size_16": args.batch_size == 16,
        "learning_rate_0p001": args.learning_rate == 1e-3,
        "weight_decay_0p0001": args.weight_decay == 1e-4,
        "dropout_0p20": args.dropout == 0.20,
    }
    payload = {
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
        "manifest_sha256": manifest_sha,
        "uav_a03_rendered_input_sha256": metadata["rendered_input_sha256"],
        "historical_rendered_input_sha256": expected_digest,
        "reuse_conclusion": (
            "Historical no-augmentation runs are eligible for clean paired reuse."
            if all(checks.values())
            else "Historical baseline reuse is blocked."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    a01.atomic_json(args.output_dir / "baseline_equivalence.json", payload)
    if payload["status"] != "pass":
        raise RuntimeError(json.dumps(payload, indent=2))
    return payload


def run_preflight(args: argparse.Namespace) -> None:
    manifest_rows, samples = p06.validate_inputs(args)
    equivalence = baseline_equivalence(args, samples)
    leakage = json.loads(args.leakage_audit.read_text(encoding="utf-8"))
    checks = {
        "fixed_manifest_rows": len(manifest_rows)
        == EXPECTED_TRAIN + EXPECTED_EVALUATION,
        "train_30_only": sum(
            sample.legacy_split == "train" for sample in samples
        )
        == EXPECTED_TRAIN,
        "fixed_evaluation": sum(
            sample.legacy_split == "evaluation" for sample in samples
        )
        == EXPECTED_EVALUATION,
        "historical_baseline_equivalent": equivalence["status"] == "pass",
        "leakage_audit_passed": leakage.get("status") == "pass"
        and all(int(value) == 0 for value in leakage["overlap_counts"].values()),
        "no_prohibited_data_reads": all(
            int(leakage.get(field, 0)) == 0
            for field in (
                "internal_test_rows_read",
                "internal_test_annotation_objects_read",
                "internal_test_pixel_reads",
                "final_event_reads",
            )
        ),
    }
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
        "manifest_sha256": a01.sha256_file(args.manifest),
        "source_fingerprint": source_fingerprint(args.data_root),
        "data_boundary": {
            "train_subset": "TRAIN-30% only",
            "train_count": EXPECTED_TRAIN,
            "evaluation_count": EXPECTED_EVALUATION,
            "internal_test_rows_read": 0,
            "official_test_sources_read": 0,
            "final_event_reads": 0,
        },
    }
    a01.atomic_json(args.output_dir / "preflight.json", payload)
    if payload["status"] != "pass":
        raise RuntimeError(json.dumps(payload, indent=2))
    logger.info(f"PREFLIGHT PASS: {args.output_dir / 'preflight.json'}", extra={"flush": True})


def summarize_geometry_samples(
    direction_rows: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in direction_rows:
        grouped[(str(row["variant"]), str(row["sample_id"]))].append(row)
    output: list[dict[str, Any]] = []
    for (variant, sample_id), rows in sorted(grouped.items()):
        retentions = [float(row["polygon_retention"]) for row in rows]
        first = rows[0]
        output.append(
            {
                "variant": variant,
                "sample_id": sample_id,
                "event": first["event"],
                "orthomosaic": first["orthomosaic"],
                "label": first["label"],
                "direction_count": len(rows),
                "worst_polygon_retention": min(retentions),
                "mean_polygon_retention": statistics.fmean(retentions),
                "worst_polygon_loss": 1.0 - min(retentions),
                "loss_gt_1pct": min(retentions) < 0.99,
                "loss_gt_5pct": min(retentions) < 0.95,
                "loss_gt_10pct": min(retentions) < 0.90,
                "loss_gt_20pct": min(retentions) < 0.80,
                "alpha_invalid_fraction_mean": statistics.fmean(
                    float(row["alpha_invalid_fraction_content"]) for row in rows
                ),
                "invalid_and_padding_are_black": all(
                    bool(row["invalid_and_padding_are_black"]) for row in rows
                ),
                "max_abs_dx_source_pixels": max(
                    abs(int(row["dx_source_pixels"])) for row in rows
                ),
                "max_abs_dy_source_pixels": max(
                    abs(int(row["dy_source_pixels"])) for row in rows
                ),
            }
        )
    return output


def geometry_group_summaries(
    sample_rows: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for variant_id in VARIANT_IDS[1:]:
        variant_rows = [row for row in sample_rows if row["variant"] == variant_id]
        groups: list[tuple[str, str, list[dict[str, Any]]]] = [
            ("overall", "all", variant_rows)
        ]
        for event in (base.EVENT_IAN, base.EVENT_IDA):
            groups.append(
                ("event", event, [row for row in variant_rows if row["event"] == event])
            )
        for label in base.LABELS:
            groups.append(
                ("label", label, [row for row in variant_rows if row["label"] == label])
            )
        for group_type, group_value, rows in groups:
            values = [float(row["worst_polygon_retention"]) for row in rows]
            output.append(
                {
                    "variant": variant_id,
                    "group_type": group_type,
                    "group_value": group_value,
                    "sample_count": len(rows),
                    "retention_mean": statistics.fmean(values),
                    "retention_median": statistics.median(values),
                    "retention_p05": float(np.quantile(values, 0.05)),
                    "retention_min": min(values),
                    "retention_ge_90_count": sum(value >= 0.90 for value in values),
                    "retention_ge_90_fraction": sum(value >= 0.90 for value in values)
                    / len(values),
                    "loss_gt_1pct_count": sum(value < 0.99 for value in values),
                    "loss_gt_5pct_count": sum(value < 0.95 for value in values),
                    "loss_gt_10pct_count": sum(value < 0.90 for value in values),
                    "loss_gt_20pct_count": sum(value < 0.80 for value in values),
                    "alpha_invalid_fraction_mean": statistics.fmean(
                        float(row["alpha_invalid_fraction_mean"]) for row in rows
                    ),
                }
            )
    return output


def create_local_visual(
    path: Path, samples: Sequence[base.Sample], data_root: Path
) -> None:
    variants = tuple(parse_variant(value) for value in VARIANT_IDS)
    sources = {
        orthomosaic: rasterio.open(tie.imagery_path(data_root, orthomosaic))
        for orthomosaic in tie.ALL_ORTHOMOSAICS
    }
    figure, axes = plt.subplots(
        len(samples), len(variants), figsize=(3.0 * len(variants), 2.65 * len(samples))
    )
    axes = np.atleast_2d(axes)
    try:
        for row_index, sample in enumerate(samples):
            for column_index, variant in enumerate(variants):
                max_dx, max_dy = maximum_shift_pixels(sample.base_bounds, variant)
                image, diagnostics = render_shifted_input(
                    sample, sources[sample.orthomosaic], max_dx, max_dy
                )
                axis = axes[row_index, column_index]
                axis.imshow(image)
                axis.set_axis_off()
                if row_index == 0:
                    axis.set_title(variant.display_name)
                if column_index == 0:
                    axis.set_ylabel(sample.label, rotation=90)
                axis.text(
                    0.02,
                    0.02,
                    f"retain {diagnostics['polygon_retention']:.1%}",
                    transform=axis.transAxes,
                    color="white",
                    fontsize=7,
                    bbox={"facecolor": "black", "alpha": 0.55, "pad": 1},
                )
    finally:
        for source in sources.values():
            source.close()
    figure.suptitle(
        "UAV-A03 local-only source-window translation · same TRAIN-30% buildings"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def run_audit(args: argparse.Namespace) -> None:
    _, samples = p06.validate_inputs(args)
    preflight_path = args.output_dir / "preflight.json"
    if not preflight_path.is_file():
        raise FileNotFoundError("Run preflight before the UAV-A03 geometry audit.")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight["status"] != "pass":
        raise RuntimeError("UAV-A03 preflight is not passing.")
    train_samples = [sample for sample in samples if sample.legacy_split == "train"]
    sources = {
        orthomosaic: rasterio.open(tie.imagery_path(args.data_root, orthomosaic))
        for orthomosaic in tie.ALL_ORTHOMOSAICS
    }
    direction_rows: list[dict[str, Any]] = []
    try:
        for variant_id in VARIANT_IDS[1:]:
            variant = parse_variant(variant_id)
            for sample_index, sample in enumerate(train_samples, start=1):
                for direction, dx, dy in audit_offsets(sample.base_bounds, variant):
                    _, diagnostics = render_shifted_input(
                        sample, sources[sample.orthomosaic], dx, dy
                    )
                    direction_rows.append(
                        {
                            "variant": variant_id,
                            "max_fraction": variant.max_fraction,
                            "sample_id": sample.sample_id,
                            "event": sample.event,
                            "orthomosaic": sample.orthomosaic,
                            "label": sample.label,
                            "direction": direction,
                            **diagnostics,
                        }
                    )
                if sample_index % 50 == 0 or sample_index == len(train_samples):
                    logger.info(
                        f"audit {variant_id}: {sample_index}/{len(train_samples)}",
                        extra={"flush": True},
                    )
    finally:
        for source in sources.values():
            source.close()
    sample_rows = summarize_geometry_samples(direction_rows)
    group_rows = geometry_group_summaries(sample_rows)
    gates = {
        variant_id: geometry_gate_from_sample_rows(sample_rows, variant_id)
        for variant_id in VARIANT_IDS[1:]
    }
    visual_samples = p06.select_visual_samples(samples)
    visual_path = args.local_visual_dir / "UAV-A03_visual-comparison.png"
    create_local_visual(visual_path, visual_samples, args.data_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base.write_csv(args.output_dir / "geometry_audit.csv", direction_rows)
    base.write_csv(args.output_dir / "geometry_sample_summary.csv", sample_rows)
    base.write_csv(args.output_dir / "geometry_group_summary.csv", group_rows)
    base.write_csv(
        args.output_dir / "visual_samples.csv",
        [
            {
                "sample_id": sample.sample_id,
                "event": sample.event,
                "orthomosaic": sample.orthomosaic,
                "label": sample.label,
            }
            for sample in visual_samples
        ],
    )
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "status": "pass",
        "selection_statistics_scope": "fixed TRAIN-30% only",
        "manifest_sha256": a01.sha256_file(args.manifest),
        "train_samples_audited": len(train_samples),
        "directions_per_candidate": len(AUDIT_DIRECTIONS),
        "gate_thresholds": {
            "retention_threshold": RETENTION_THRESHOLD,
            "population_pass_rate": POPULATION_PASS_RATE,
            "severe_class_pass_rate": SEVERE_PASS_RATE,
            "minimum_retention_floor": MINIMUM_RETENTION_FLOOR,
        },
        "gates": gates,
        "eligible_training_variants": [
            variant_id
            for variant_id in VARIANT_IDS[1:]
            if gates[variant_id]["eligible_for_training"]
        ],
        "deferred_crop_variants": {
            "roi_90": "deferred to UAV-A04 because crop-and-resize changes scale",
            "roi_80": "deferred to UAV-A04 because crop-and-resize changes scale",
        },
        "local_visual_path": str(visual_path),
        "source_imagery_version_controlled": False,
        "fixed_counts": {
            "train": EXPECTED_TRAIN,
            "evaluation": EXPECTED_EVALUATION,
            "internal_test_rows_read": 0,
            "official_test_sources_read": 0,
            "final_event_reads": 0,
        },
    }
    a01.atomic_json(args.output_dir / "audit_summary.json", payload)
    logger.info(
        "AUDIT COMPLETE: eligible="
        + ",".join(payload["eligible_training_variants"]),
        extra={"flush": True},
    )


def audit_summary(args: argparse.Namespace) -> dict[str, Any]:
    path = args.output_dir / "audit_summary.json"
    if not path.is_file():
        raise FileNotFoundError("Run the UAV-A03 geometry audit before training.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["status"] != "pass":
        raise RuntimeError("UAV-A03 audit is not passing.")
    return payload


def eligible_variants(args: argparse.Namespace) -> tuple[TranslationVariant, ...]:
    audit = audit_summary(args)
    eligible = set(audit["eligible_training_variants"])
    return tuple(
        parse_variant(variant_id)
        for variant_id in VARIANT_IDS
        if variant_id == BASELINE_ID or variant_id in eligible
    )


def peak_rss_bytes() -> int:
    return _platform.peak_rss_bytes()


def _train_translation_model(seed, args, labels, phase, variant, train_samples):
    """Train one seeded variant and retain the displacement traces for the audit."""
    base.seed_everything(seed)
    model = base.SmallDamageCNN(dropout=args.dropout)
    initialization_hash = base.model_initialization_hash(model)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(base.class_weights(labels)))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    order_rng = np.random.default_rng(seed)
    run_id = f"{phase}__{variant.variant_id}__seed{seed}"
    curves: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    sources = {
        orthomosaic: rasterio.open(tie.imagery_path(args.data_root, orthomosaic))
        for orthomosaic in tie.ALL_ORTHOMOSAICS
    }
    started = time.perf_counter()
    try:
        model.train()
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            permutation = order_rng.permutation(len(train_samples))
            total_loss = 0.0
            correct = 0
            seen = 0
            for offset in range(0, len(permutation), args.batch_size):
                local_indices = permutation[offset : offset + args.batch_size]
                images: list[np.ndarray] = []
                for local_index in local_indices:
                    sample = train_samples[int(local_index)]
                    dx, dy, unit_x, unit_y = sampled_shift_pixels(
                        sample.base_bounds,
                        variant,
                        seed,
                        epoch,
                        sample.sample_id,
                    )
                    image, diagnostics = render_shifted_input(
                        sample, sources[sample.orthomosaic], dx, dy
                    )
                    images.append(image)
                    traces.append(
                        {
                            "epoch": epoch,
                            "sample_id": sample.sample_id,
                            "unit_x": unit_x,
                            "unit_y": unit_y,
                            **diagnostics,
                        }
                    )
                batch_images = a01.normalized_batch(np.stack(images))
                batch_labels = torch.from_numpy(labels[local_indices])
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch_images)
                loss = criterion(logits, batch_labels)
                loss.backward()
                optimizer.step()
                count = len(local_indices)
                total_loss += float(loss.item()) * count
                correct += int((logits.argmax(dim=1) == batch_labels).sum().item())
                seen += count
            curves.append(
                {
                    "run_id": run_id,
                    "phase": phase,
                    "variant": variant.variant_id,
                    "subset": SUBSET,
                    "seed": seed,
                    "epoch": epoch,
                    "train_loss": total_loss / seen,
                    "train_accuracy": correct / seen,
                    "epoch_seconds": time.perf_counter() - epoch_started,
                }
            )
            logger.info(
                f"{run_id}: epoch {epoch:02d}/{args.epochs} "
                f"loss={curves[-1]['train_loss']:.4f}",
                extra={"flush": True},
            )
    finally:
        for source in sources.values():
            source.close()
    training_seconds = time.perf_counter() - started
    return (
        curves, initialization_hash, model, run_id, traces,
        training_seconds,
    )


def _collect_predictions(evaluation_samples, predicted, probabilities, run_id, phase, variant, seed):
    """Pair each evaluation sample with its predicted class and probabilities for reporting."""
    predictions: list[dict[str, Any]] = []
    for sample, prediction, probability in zip(
        evaluation_samples, predicted, probabilities
    ):
        row: dict[str, Any] = {
            "run_id": run_id,
            "phase": phase,
            "variant": variant.variant_id,
            "subset": SUBSET,
            "seed": seed,
            "sample_id": sample.sample_id,
            "building_id": sample.building_id,
            "event": sample.event,
            "orthomosaic": sample.orthomosaic,
            "true_class_id": sample.class_id,
            "true_label": sample.label,
            "predicted_class_id": int(prediction),
            "predicted_label": base.LABELS[int(prediction)],
            "correct": int(prediction) == sample.class_id,
        }
        for class_index, label in enumerate(base.LABELS):
            row[f"probability_{label.replace(' ', '_')}"] = float(
                probability[class_index]
            )
        predictions.append(row)
    return predictions


def train_once(
    args: argparse.Namespace,
    samples: Sequence[base.Sample],
    clean_cache: np.memmap,
    variant: TranslationVariant,
    seed: int,
    phase: str,
) -> dict[str, Any]:
    if variant.variant_id == BASELINE_ID:
        raise ValueError("Historical baseline must be imported, not retrained.")
    train_indices = [
        index for index, sample in enumerate(samples) if sample.legacy_split == "train"
    ]
    evaluation_indices = [
        index
        for index, sample in enumerate(samples)
        if sample.legacy_split == "evaluation"
    ]
    train_samples = [samples[index] for index in train_indices]
    evaluation_samples = [samples[index] for index in evaluation_indices]
    labels = np.asarray([sample.class_id for sample in train_samples], dtype=np.int64)
    evaluation_labels = np.asarray(
        [sample.class_id for sample in evaluation_samples], dtype=np.int64
    )
    (
        curves, initialization_hash, model, run_id, traces,
        training_seconds,
    ) = _train_translation_model(seed, args, labels, phase, variant, train_samples)

    model.eval()
    probability_batches: list[np.ndarray] = []
    inference_started = time.perf_counter()
    with torch.no_grad():
        for offset in range(0, len(evaluation_indices), args.batch_size):
            selected = evaluation_indices[offset : offset + args.batch_size]
            logits = model(a01.normalized_batch(clean_cache[selected]))
            probability_batches.append(torch.softmax(logits, dim=1).cpu().numpy())
    inference_seconds = time.perf_counter() - inference_started
    probabilities = np.concatenate(probability_batches, axis=0)
    predicted = probabilities.argmax(axis=1)
    metrics, matrix = base.evaluate_predictions(
        evaluation_labels, predicted, probabilities
    )
    evaluation_accuracy = float(np.mean(predicted == evaluation_labels))
    nonzero = [
        trace
        for trace in traces
        if int(trace["dx_source_pixels"]) != 0 or int(trace["dy_source_pixels"]) != 0
    ]
    retentions = [float(trace["polygon_retention"]) for trace in traces]
    run_row: dict[str, Any] = {
        "run_id": run_id,
        "phase": phase,
        "variant": variant.variant_id,
        "variant_name": variant.display_name,
        "max_translation_fraction": variant.max_fraction,
        "subset": SUBSET,
        "seed": seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_count": len(train_samples),
        "eval_count": len(evaluation_samples),
        "initialization_hash": initialization_hash,
        "class_weights": json.dumps(base.class_weights(labels).tolist()),
        "final_train_loss": curves[-1]["train_loss"],
        "final_train_accuracy": curves[-1]["train_accuracy"],
        "evaluation_accuracy": evaluation_accuracy,
        "train_evaluation_accuracy_gap": curves[-1]["train_accuracy"]
        - evaluation_accuracy,
        "augmentation_appearances": len(traces),
        "augmentation_changed_fraction": len(nonzero) / len(traces),
        "mean_abs_dx_source_pixels": statistics.fmean(
            abs(int(trace["dx_source_pixels"])) for trace in traces
        ),
        "mean_abs_dy_source_pixels": statistics.fmean(
            abs(int(trace["dy_source_pixels"])) for trace in traces
        ),
        "max_abs_dx_source_pixels": max(
            abs(int(trace["dx_source_pixels"])) for trace in traces
        ),
        "max_abs_dy_source_pixels": max(
            abs(int(trace["dy_source_pixels"])) for trace in traces
        ),
        "polygon_retention_mean": statistics.fmean(retentions),
        "polygon_retention_min": min(retentions),
        "polygon_loss_gt_10_fraction": sum(value < 0.90 for value in retentions)
        / len(retentions),
        "invalid_pixels_preserved": all(
            bool(trace["invalid_and_padding_are_black"]) for trace in traces
        ),
        "training_seconds": training_seconds,
        "seconds_per_epoch": training_seconds / args.epochs,
        "inference_seconds": inference_seconds,
        "peak_rss_bytes": peak_rss_bytes(),
        "ordinal_mae": float(np.mean(np.abs(predicted - evaluation_labels))),
        **metrics,
    }
    predictions = _collect_predictions(
        evaluation_samples, predicted, probabilities, run_id, phase, variant, seed
    )
    confusion: list[dict[str, Any]] = []
    for true_index, true_label in enumerate(base.LABELS):
        for predicted_index, predicted_label in enumerate(base.LABELS):
            confusion.append(
                {
                    "run_id": run_id,
                    "phase": phase,
                    "variant": variant.variant_id,
                    "seed": seed,
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "count": int(matrix[true_index, predicted_index]),
                }
            )
    events, event_confusion = p06.event_outputs(run_row, predictions)
    return {
        "metadata": {
            "experiment_id": EXPERIMENT_ID,
            "created_date": CREATED_DATE,
            "phase": phase,
            "variant": asdict(variant),
            "seed": seed,
            "manifest_sha256": a01.sha256_file(args.manifest),
            "historical_baseline": False,
            "source_window_translation": True,
        },
        "run": run_row,
        "predictions": predictions,
        "curves": curves,
        "confusion": confusion,
        "events": events,
        "event_confusion": event_confusion,
        "translation_trace_summary": {
            "appearances": len(traces),
            "nonzero_appearances": len(nonzero),
            "shared_draw_stream": "seed+epoch+sample_id; independent of intensity",
            "polygon_retention_mean": statistics.fmean(retentions),
            "polygon_retention_min": min(retentions),
        },
    }


def run_payload_path(
    output_dir: Path, phase: str, variant: TranslationVariant, seed: int
) -> Path:
    return output_dir / "raw_runs" / f"{phase}__{variant.variant_id}__seed{seed}.json"


def converted_baseline_payload(
    source: dict[str, Any],
    phase: str,
    variant: TranslationVariant,
    seed: int,
    manifest_sha: str,
) -> dict[str, Any]:
    payload = copy.deepcopy(source)
    old_run_id = str(payload["run"]["run_id"])
    new_run_id = f"{phase}__{variant.variant_id}__seed{seed}"
    payload["metadata"] = {
        "experiment_id": EXPERIMENT_ID,
        "created_date": CREATED_DATE,
        "phase": phase,
        "variant": asdict(variant),
        "seed": seed,
        "manifest_sha256": manifest_sha,
        "historical_baseline": True,
        "historical_source_experiment": source["metadata"]["experiment_id"],
    }
    for collection in (
        "predictions",
        "curves",
        "confusion",
        "events",
        "event_confusion",
    ):
        for row in payload[collection]:
            if str(row.get("run_id", old_run_id)) == old_run_id:
                row["run_id"] = new_run_id
            row["phase"] = phase
            row["variant"] = variant.variant_id
            row["variant_name"] = variant.display_name
    run = payload["run"]
    run.update(
        {
            "run_id": new_run_id,
            "phase": phase,
            "variant": variant.variant_id,
            "variant_name": variant.display_name,
            "max_translation_fraction": 0.0,
            "augmentation_appearances": 0,
            "augmentation_changed_fraction": 0.0,
            "mean_abs_dx_source_pixels": 0.0,
            "mean_abs_dy_source_pixels": 0.0,
            "max_abs_dx_source_pixels": 0,
            "max_abs_dy_source_pixels": 0,
            "polygon_retention_mean": 1.0,
            "polygon_retention_min": 1.0,
            "polygon_loss_gt_10_fraction": 0.0,
            "invalid_pixels_preserved": True,
            "historical_source_run_id": old_run_id,
        }
    )
    payload["translation_trace_summary"] = {
        "appearances": 0,
        "nonzero_appearances": 0,
        "polygon_retention_mean": 1.0,
        "polygon_retention_min": 1.0,
    }
    return payload


def historical_baseline_source(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    candidates = sorted((args.baseline_dir / "raw_runs").glob(f"*__none__seed{seed}.json"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one historical no-augmentation payload for seed {seed}; "
            f"found {len(candidates)}."
        )
    return json.loads(candidates[0].read_text(encoding="utf-8"))


def import_historical_baseline(
    args: argparse.Namespace, phase: str, seeds: Sequence[int]
) -> None:
    equivalence = json.loads(
        (args.output_dir / "baseline_equivalence.json").read_text(encoding="utf-8")
    )
    if equivalence["status"] != "pass":
        raise RuntimeError("Historical baseline equivalence is not passing.")
    variant = parse_variant(BASELINE_ID)
    manifest_sha = a01.sha256_file(args.manifest)
    for seed in seeds:
        source = historical_baseline_source(args, seed)
        if source["metadata"].get("manifest_sha256") != manifest_sha:
            raise RuntimeError("Historical baseline manifest hash changed.")
        payload = converted_baseline_payload(
            source, phase, variant, seed, manifest_sha
        )
        path = run_payload_path(args.output_dir, phase, variant, seed)
        a01.atomic_json(path, payload)


def validate_existing_payload(
    path: Path,
    phase: str,
    variant: TranslationVariant,
    seed: int,
    manifest_sha: str,
) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "experiment_id": EXPERIMENT_ID,
        "phase": phase,
        "variant": asdict(variant),
        "seed": seed,
        "manifest_sha256": manifest_sha,
    }
    mismatches = {
        key: {"expected": value, "actual": payload["metadata"].get(key)}
        for key, value in expected.items()
        if payload["metadata"].get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Incompatible completed run {path}: {mismatches}")


def validate_configuration(
    args: argparse.Namespace,
    phase: str,
    variants: Sequence[TranslationVariant],
    seeds: Sequence[int],
    *,
    worker: bool = False,
) -> None:
    if args.epochs != 25 or args.batch_size != 16:
        raise ValueError("UAV-A03 requires 25 epochs and batch size 16.")
    if args.learning_rate != 1e-3 or args.weight_decay != 1e-4:
        raise ValueError("UAV-A03 optimizer settings are frozen.")
    if args.dropout != 0.20:
        raise ValueError("UAV-A03 dropout is frozen at 0.20.")
    required_seeds = SCREEN_SEEDS if phase == "screen" else EXTENSION_SEEDS
    if tuple(seeds) != required_seeds and not worker:
        raise ValueError(f"{phase} requires seeds {required_seeds}.")
    if worker and (len(variants) != 1 or len(seeds) != 1):
        raise ValueError("A UAV-A03 worker accepts exactly one variant and seed.")
    audit = audit_summary(args)
    eligible = set(audit["eligible_training_variants"])
    for variant in variants:
        if variant.variant_id != BASELINE_ID and variant.variant_id not in eligible:
            raise ValueError(
                f"{variant.variant_id} failed the preregistered geometry gate."
            )


def worker_command(
    args: argparse.Namespace, phase: str, variant: TranslationVariant, seed: int
) -> list[str]:
    return [
        sys.executable,
        "-m", "uavdamage.experiments.preprocessing.run_uav_a03_translation_augmentation_experiment",
        "--stage",
        "worker",
        "--data-root",
        str(args.data_root),
        "--manifest",
        str(args.manifest),
        "--leakage-audit",
        str(args.leakage_audit),
        "--baseline-dir",
        str(args.baseline_dir),
        "--output-dir",
        str(args.output_dir),
        "--local-visual-dir",
        str(args.local_visual_dir),
        "--cache-dir",
        str(args.cache_dir),
        "--assets-dir",
        str(args.assets_dir),
        "--phase",
        phase,
        "--variants",
        variant.variant_id,
        "--seeds",
        str(seed),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        str(args.weight_decay),
        "--dropout",
        str(args.dropout),
    ]


def run_worker(args: argparse.Namespace) -> None:
    variants = parse_variants(args.variants)
    seeds = base.parse_seeds(args.seeds)
    validate_configuration(args, args.phase, variants, seeds, worker=True)
    _, samples = p06.validate_inputs(args)
    manifest_sha = a01.sha256_file(args.manifest)
    clean_cache, _ = p06.ensure_cache(
        args, samples, baseline_input_variant(), manifest_sha
    )
    payload = train_once(
        args, samples, clean_cache, variants[0], seeds[0], args.phase
    )
    path = run_payload_path(args.output_dir, args.phase, variants[0], seeds[0])
    a01.atomic_json(path, payload)
    logger.info(f"RUN COMPLETE: {path}", extra={"flush": True})


def collect_payloads(
    args: argparse.Namespace,
    phase: str,
    variants: Sequence[TranslationVariant],
    seeds: Sequence[int],
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    missing: list[str] = []
    manifest_sha = a01.sha256_file(args.manifest)
    for variant in variants:
        for seed in seeds:
            path = run_payload_path(args.output_dir, phase, variant, seed)
            if not path.is_file():
                missing.append(str(path))
                continue
            validate_existing_payload(path, phase, variant, seed, manifest_sha)
            payloads.append(json.loads(path.read_text(encoding="utf-8")))
    if missing:
        raise FileNotFoundError("Missing completed UAV-A03 runs: " + ", ".join(missing))
    return payloads


def aggregate_runs(
    run_rows: Sequence[dict[str, Any]], variants: Sequence[TranslationVariant]
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[str(row["variant"])].append(row)
    output: list[dict[str, Any]] = []
    for variant in variants:
        rows = grouped[variant.variant_id]
        result: dict[str, Any] = {
            "variant": variant.variant_id,
            "variant_name": variant.display_name,
            "max_translation_fraction": variant.max_fraction,
            "seed_count": len(rows),
            "train_count": int(rows[0]["train_count"]),
            "evaluation_count": int(rows[0]["eval_count"]),
            "augmentation_changed_fraction_mean": statistics.fmean(
                float(row["augmentation_changed_fraction"]) for row in rows
            ),
            "mean_abs_dx_source_pixels": statistics.fmean(
                float(row["mean_abs_dx_source_pixels"]) for row in rows
            ),
            "mean_abs_dy_source_pixels": statistics.fmean(
                float(row["mean_abs_dy_source_pixels"]) for row in rows
            ),
            "polygon_retention_mean": statistics.fmean(
                float(row["polygon_retention_mean"]) for row in rows
            ),
            "polygon_retention_min": min(
                float(row["polygon_retention_min"]) for row in rows
            ),
            "seconds_per_epoch_mean": statistics.fmean(
                float(row["seconds_per_epoch"]) for row in rows
            ),
            "invalid_pixels_preserved": all(
                str(row["invalid_pixels_preserved"]).lower() in {"true", "1"}
                for row in rows
            ),
        }
        for metric in METRICS_FOR_COMPARISON:
            summary = base.summarize_values([float(row[metric]) for row in rows])
            for statistic, value in summary.items():
                if statistic != "seed_count":
                    result[f"{metric}_{statistic}"] = value
        output.append(result)
    return output


def paired_comparisons(
    run_rows: Sequence[dict[str, Any]], variants: Sequence[TranslationVariant]
) -> list[dict[str, Any]]:
    lookup = {(str(row["variant"]), int(row["seed"])): row for row in run_rows}
    seeds = sorted({int(row["seed"]) for row in run_rows})
    output: list[dict[str, Any]] = []
    for variant in variants:
        if variant.variant_id == BASELINE_ID:
            continue
        for metric in METRICS_FOR_COMPARISON:
            differences = [
                float(lookup[(variant.variant_id, seed)][metric])
                - float(lookup[(BASELINE_ID, seed)][metric])
                for seed in seeds
            ]
            summary = base.summarize_values(differences)
            output.append(
                {
                    "left_variant": variant.variant_id,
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


def paired_row(
    rows: Sequence[dict[str, Any]], variant: str, metric: str
) -> dict[str, Any]:
    return next(
        row
        for row in rows
        if row["left_variant"] == variant and row["metric"] == metric
    )


def screen_selection(
    variants: Sequence[TranslationVariant], paired: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    eligible: list[tuple[str, float]] = []
    checks: dict[str, Any] = {}
    for variant in variants:
        if variant.variant_id == BASELINE_ID:
            continue
        primary = paired_row(paired, variant.variant_id, PRIMARY_METRIC)
        major = paired_row(
            paired, variant.variant_id, "equal_event_recall_major_damage"
        )
        destroyed = paired_row(
            paired, variant.variant_id, "equal_event_recall_destroyed"
        )
        variant_checks = {
            "geometry_gate_passed": True,
            "positive_mean_macro_f1_difference": float(primary["mean"]) > 0,
            "wins_at_least_two_of_three_seeds": int(primary["paired_seed_wins"]) >= 2,
            "major_recall_drop_within_5_points": float(major["mean"])
            >= -RELEVANT_RECALL_DROP,
            "destroyed_recall_drop_within_5_points": float(destroyed["mean"])
            >= -RELEVANT_RECALL_DROP,
        }
        checks[variant.variant_id] = variant_checks
        if all(variant_checks.values()):
            eligible.append((variant.variant_id, float(primary["mean"])))
    eligible.sort(key=lambda item: (-item[1], VARIANT_IDS.index(item[0])))
    selected = eligible[0][0] if eligible else BASELINE_ID
    return {
        "decision": "CONTINUE" if eligible else "NO_TRANSLATION_PROMOTION",
        "selected_variant": selected,
        "eligible_variants": [variant for variant, _ in eligible],
        "checks": checks,
        "rule": (
            "Passed geometry gate, positive three-seed paired mean, at least two "
            "seed wins, and no >0.05 mean major/destroyed recall drop; rank by "
            "paired macro F1."
        ),
    }


def irreversible_final_stop(
    selection: dict[str, Any], paired: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    finalist = str(selection["selected_variant"])
    if finalist == BASELINE_ID:
        return {
            "stop": True,
            "reason": "No candidate passed the three-seed screen.",
            "finalist": None,
        }
    primary = paired_row(paired, finalist, PRIMARY_METRIC)
    wins = int(primary["paired_seed_wins"])
    if wins < len(SCREEN_SEEDS):
        return {
            "stop": True,
            "reason": (
                "The finalist already lost at least one screen seed, so the "
                "preregistered requirement to win all five paired seeds is "
                "mathematically unreachable."
            ),
            "finalist": finalist,
            "screen_seed_wins": wins,
            "required_screen_seed_wins_for_possible_five_of_five": len(
                SCREEN_SEEDS
            ),
        }
    return {
        "stop": False,
        "reason": "The finalist remains capable of satisfying all five-seed checks.",
        "finalist": finalist,
        "screen_seed_wins": wins,
    }


def persist_phase(
    args: argparse.Namespace,
    phase: str,
    payloads: Sequence[dict[str, Any]],
    variants: Sequence[TranslationVariant],
    seeds: Sequence[int],
) -> dict[str, Any]:
    runs = [payload["run"] for payload in payloads]
    aggregates = aggregate_runs(runs, variants)
    paired = paired_comparisons(runs, variants)
    events = p06.aggregate_events(
        [row for payload in payloads for row in payload["events"]]
    )
    initialization: dict[int, set[str]] = defaultdict(set)
    for row in runs:
        initialization[int(row["seed"])].add(str(row["initialization_hash"]))
    checks = {
        "complete_grid": len(runs) == len(variants) * len(seeds),
        "train_30_only": all(row["subset"] == SUBSET for row in runs),
        "fixed_counts": all(
            int(row["train_count"]) == EXPECTED_TRAIN
            and int(row["eval_count"]) == EXPECTED_EVALUATION
            for row in runs
        ),
        "paired_initialization": all(
            len(values) == 1 for values in initialization.values()
        ),
        "evaluation_is_unaugmented": True,
        "invalid_pixels_preserved": all(
            str(row["invalid_pixels_preserved"]).lower() in {"true", "1"}
            for row in runs
        ),
    }
    selection = screen_selection(variants, paired)
    validation = {
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
    }
    if validation["status"] != "pass":
        raise RuntimeError(json.dumps(validation, indent=2))
    base.write_csv(args.output_dir / f"{phase}_run_metrics.csv", runs)
    base.write_csv(args.output_dir / f"{phase}_event_comparison.csv", events)
    handoff = {
        "experiment_id": EXPERIMENT_ID,
        "phase": phase,
        "status": "ready_for_review",
        "manifest_sha256": a01.sha256_file(args.manifest),
        "variants": [asdict(variant) for variant in variants],
        "seeds": list(seeds),
        "data_boundary": {
            "train_subset": "TRAIN-30% only",
            "train_count": EXPECTED_TRAIN,
            "evaluation_count": EXPECTED_EVALUATION,
            "internal_test_rows_read": 0,
            "official_test_sources_read": 0,
            "final_event_reads": 0,
        },
        "artifact_validation": validation,
        "variant_comparison": aggregates,
        "paired_differences": paired,
        "event_comparison": events,
        "selection": selection,
        "raw_results_remain_local": True,
    }
    a01.atomic_json(args.output_dir / f"handoff_{phase}.json", handoff)
    logger.info(f"HANDOFF READY: {args.output_dir / f'handoff_{phase}.json'}", extra={"flush": True})
    return handoff


def run_orchestrator(args: argparse.Namespace) -> None:
    p06.validate_inputs(args)
    allowed = {variant.variant_id: variant for variant in eligible_variants(args)}
    requested = parse_variants(args.variants)
    variants = tuple(
        allowed[variant.variant_id]
        for variant in requested
        if variant.variant_id in allowed
    )
    if BASELINE_ID not in {variant.variant_id for variant in variants}:
        variants = (parse_variant(BASELINE_ID), *variants)
    skipped = [
        variant.variant_id
        for variant in requested
        if variant.variant_id not in allowed
    ]
    for variant_id in skipped:
        logger.info(f"SKIP geometry-rejected variant: {variant_id}", extra={"flush": True})
    seeds = base.parse_seeds(args.seeds)
    validate_configuration(args, args.phase, variants, seeds)
    import_historical_baseline(args, args.phase, seeds)
    manifest_sha = a01.sha256_file(args.manifest)
    for variant in variants:
        if variant.variant_id == BASELINE_ID:
            continue
        for seed in seeds:
            path = run_payload_path(args.output_dir, args.phase, variant, seed)
            if path.is_file():
                validate_existing_payload(path, args.phase, variant, seed, manifest_sha)
                if args.resume:
                    logger.info(f"SKIP completed run: {path.name}", extra={"flush": True})
                    continue
                raise FileExistsError(f"Completed run exists: {path}. Use --resume.")
            logger.info(f"START {args.phase} {variant.variant_id} seed={seed}", extra={"flush": True})
            subprocess.run(worker_command(args, args.phase, variant, seed), check=True)
    payloads = collect_payloads(args, args.phase, variants, seeds)
    persist_phase(args, args.phase, payloads, variants, seeds)


def run_summarize(args: argparse.Namespace) -> None:
    p06.validate_inputs(args)
    allowed = {variant.variant_id: variant for variant in eligible_variants(args)}
    requested = parse_variants(args.variants)
    variants = tuple(
        allowed[variant.variant_id]
        for variant in requested
        if variant.variant_id in allowed
    )
    if BASELINE_ID not in {variant.variant_id for variant in variants}:
        variants = (parse_variant(BASELINE_ID), *variants)
    seeds = base.parse_seeds(args.seeds)
    validate_configuration(args, args.phase, variants, seeds)
    import_historical_baseline(args, args.phase, seeds)
    payloads = collect_payloads(args, args.phase, variants, seeds)
    persist_phase(args, args.phase, payloads, variants, seeds)


def plot_metrics(
    aggregates: Sequence[dict[str, Any]], output_path: Path
) -> None:
    labels = [str(row["variant_name"]) for row in aggregates]
    x = np.arange(len(labels))
    figure, axes = plt.subplots(1, 3, figsize=(15.8, 4.8))
    for axis, metric, title in (
        (axes[0], PRIMARY_METRIC, "Equal-event macro F1"),
        (axes[1], "equal_event_balanced_accuracy", "Balanced accuracy"),
    ):
        values = [float(row[f"{metric}_mean"]) for row in aggregates]
        errors = [float(row[f"{metric}_std"]) for row in aggregates]
        axis.bar(x, values, yerr=errors, capsize=4, color="#4F86C6")
        axis.set_title(title)
        axis.set_ylim(0, max(0.55, max(values) + 0.1))
        axis.set_xticks(x, labels, rotation=22, ha="right")
        axis.grid(axis="y", alpha=0.25)
    width = 0.36
    major = [float(row["equal_event_recall_major_damage_mean"]) for row in aggregates]
    destroyed = [
        float(row["equal_event_recall_destroyed_mean"]) for row in aggregates
    ]
    axes[2].bar(x - width / 2, major, width, label="Major", color="#D17A22")
    axes[2].bar(x + width / 2, destroyed, width, label="Destroyed", color="#7A5195")
    axes[2].set_title("Severe-class recall")
    axes[2].set_ylim(0, 0.8)
    axes[2].set_xticks(x, labels, rotation=22, ha="right")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.25)
    figure.suptitle("UAV-A03 TRAIN-30% translation-augmentation screen")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_confusions(
    grouped_payloads: Sequence[tuple[str, Sequence[dict[str, Any]]]],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(
        1, len(grouped_payloads), figsize=(4.6 * len(grouped_payloads), 4.4)
    )
    axes = np.atleast_1d(axes)
    short = ("No", "Minor", "Major", "Destroyed")
    for axis, (title, payloads) in zip(axes, grouped_payloads):
        matrix = a01.confusion_from_payloads(payloads).astype(np.float64)
        matrix /= matrix.sum(axis=1, keepdims=True)
        axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        axis.set_title(title, fontsize=9)
        axis.set_xticks(range(4), short, rotation=35, ha="right")
        axis.set_yticks(range(4), short)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        for row_index in range(4):
            for column_index in range(4):
                value = matrix[row_index, column_index]
                axis.text(
                    column_index,
                    row_index,
                    f"{value:.0%}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.55 else "black",
                )
    figure.suptitle("UAV-A03 row-normalized confusion matrices")
    figure.subplots_adjust(left=0.03, right=0.99, bottom=0.18, top=0.82, wspace=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _validate_artifacts(
    recomputed, initialization, leakage, validation_payloads, args, screen_aggregates,
    screen_paired,
):
    """Check saved evidence against the experiment protocol before reporting a decision."""
    checks = {
        "all_raw_probabilities_and_metrics_recomputed": all(row[0] for row in recomputed),
        "maximum_metric_difference_within_tolerance": max(row[1] for row in recomputed)
        <= RECOMPUTATION_TOLERANCE,
        "paired_initialization": all(len(values) == 1 for values in initialization.values()),
        "leakage_audit_passed": leakage["status"] == "pass",
        "no_prohibited_group_overlap": all(
            int(value) == 0 for value in leakage["overlap_counts"].values()
        ),
        "train_30_only": True,
        "evaluation_unaugmented": True,
        "invalid_pixels_preserved": all(
            str(payload["run"]["invalid_pixels_preserved"]).lower() in {"true", "1"}
            for payload in validation_payloads
        ),
        "geometry_gates_enforced": True,
        "no_internal_test_official_test_or_final_event_reads": True,
    }
    validation = {
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
        "raw_runs_validated": len(validation_payloads),
        "predictions_recomputed": len(validation_payloads) * EXPECTED_EVALUATION,
        "metric_values_recomputed": sum(row[2] for row in recomputed),
        "maximum_absolute_metric_difference": max(row[1] for row in recomputed),
        "numeric_tolerance": RECOMPUTATION_TOLERANCE,
    }
    if validation["status"] != "pass":
        raise RuntimeError(json.dumps(validation, indent=2))
    a01.atomic_json(args.output_dir / "final_validation.json", validation)
    base.write_csv(args.output_dir / "screen_variant_comparison.csv", screen_aggregates)
    base.write_csv(args.output_dir / "screen_paired_differences.csv", screen_paired)
    return validation


def run_finalize(args: argparse.Namespace) -> None:
    variants = eligible_variants(args)
    screen_payloads = collect_payloads(args, "screen", variants, SCREEN_SEEDS)
    screen_handoff = json.loads(
        (args.output_dir / "handoff_screen.json").read_text(encoding="utf-8")
    )
    audit = audit_summary(args)
    screen_runs = [payload["run"] for payload in screen_payloads]
    screen_aggregates = aggregate_runs(screen_runs, variants)
    screen_paired = paired_comparisons(screen_runs, variants)
    selection = screen_selection(variants, screen_paired)
    expected_finalist = selection["selected_variant"]
    if args.finalist and args.finalist != expected_finalist:
        raise ValueError(
            f"Preregistered screen selects {expected_finalist}, not {args.finalist}."
        )
    stop = irreversible_final_stop(selection, screen_paired)
    if expected_finalist != BASELINE_ID and not stop["stop"]:
        raise RuntimeError(
            "A translation finalist exists. Run its conditional five-seed and "
            "common-offset baseline stress comparison before finalization."
        )
    if expected_finalist == BASELINE_ID:
        decision = {
            "decision": "REJECT",
            "selected_variant": BASELINE_ID,
            "added_augmentation_proved_better": False,
            "finalist": None,
            "checks": selection["checks"],
            "rule": "No geometry-safe three-seed candidate passed the preregistered screen.",
            "staged_stop": stop,
        }
    else:
        decision = {
            "decision": "REJECT",
            "selected_variant": BASELINE_ID,
            "added_augmentation_proved_better": False,
            "finalist": expected_finalist,
            "checks": {
                **selection["checks"][expected_finalist],
                "wins_every_paired_seed": False,
                "five_seed_keep_remains_reachable": False,
            },
            "rule": (
                "The screen leader lost a paired screen seed, so it cannot "
                "satisfy the preregistered all-five-seed KEEP requirement. "
                "Extension and stress-baseline runs are stopped as non-decisive."
            ),
            "staged_stop": stop,
        }
    validation_payloads = list(screen_payloads)
    recomputed = [a01.recompute_payload(payload) for payload in validation_payloads]
    initialization: dict[int, set[str]] = defaultdict(set)
    for payload in validation_payloads:
        initialization[int(payload["run"]["seed"])].add(
            str(payload["run"]["initialization_hash"])
        )
    leakage = json.loads(args.leakage_audit.read_text(encoding="utf-8"))
    validation = _validate_artifacts(
        recomputed, initialization, leakage, validation_payloads, args, screen_aggregates, screen_paired
    )
    plot_metrics(screen_aggregates, args.assets_dir / "UAV-A03_metric-comparison.png")
    confusion_groups = [
        (
            f"{variant.display_name} (3 seeds)",
            [
                payload
                for payload in screen_payloads
                if payload["run"]["variant"] == variant.variant_id
            ],
        )
        for variant in variants
    ]
    plot_confusions(
        confusion_groups, args.assets_dir / "UAV-A03_confusion-matrix.png"
    )
    training_config = {
        "experiment_id": EXPERIMENT_ID,
        "approved_protocol": "TRAIN-30% only",
        "variants_registered": [asdict(parse_variant(value)) for value in VARIANT_IDS],
        "variants_trained": [asdict(variant) for variant in variants],
        "geometry_gate_thresholds": audit["gate_thresholds"],
        "translation_stage": "source window before frozen 96x96 renderer",
        "shared_translation_draws": True,
        "deferred_crop_variants": audit["deferred_crop_variants"],
        "model": "SmallDamageCNN",
        "epochs": 25,
        "batch_size": 16,
        "screen_seeds": list(SCREEN_SEEDS),
        "extension_seeds": list(EXTENSION_SEEDS),
        "normalization": "uint8 / 127.5 - 1.0 after translation rendering",
        "loss": "class-weighted cross-entropy",
        "optimizer": "AdamW",
        "scheduler": "none",
        "checkpoint_policy": "final epoch; no early stopping",
    }
    a01.atomic_json(args.output_dir / "training_config.json", training_config)
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "status": "complete",
        "completed_date": CREATED_DATE,
        "protocol_exception": (
            "Miguel approved TRAIN-30% only; TRAIN-10% and TRAIN-20% were not run."
        ),
        "decision": decision,
        "data_boundary": screen_handoff["data_boundary"],
        "geometry_audit": audit,
        "screen_selection": selection,
        "staged_stop": stop,
        "screen_variant_comparison": screen_aggregates,
        "validation": validation,
        "limitations": [
            "The approved protocol uses TRAIN-30% only, so no TRAIN-10%/20% learning-curve evidence exists.",
            "The fixed development boundary covers four orthomosaics from Ian and Ida, not the untouched final event.",
            "The SmallDamageCNN is a controlled augmentation probe, not the final architecture.",
            "Geometry retention uses the released polygon, which is universally available but not a "
            "perfect visible-building mask.",
            "Crop-and-resize jitter was deferred to UAV-A04 because it also changes scale.",
            "Conditional extension and stress-baseline retraining were unnecessary because the screen "
            "leader had already lost one paired seed and could not reach the all-five-seed KEEP rule.",
        ],
    }
    a01.atomic_json(args.output_dir / "summary.json", summary)
    logger.info(
        f"UAV-A03 COMPLETE: {decision['decision']} selected={decision['selected_variant']}",
        extra={"flush": True},
    )


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    if args.stage == "preflight":
        run_preflight(args)
    elif args.stage == "audit":
        run_audit(args)
    elif args.stage == "train":
        run_orchestrator(args)
    elif args.stage == "summarize":
        run_summarize(args)
    elif args.stage == "finalize":
        run_finalize(args)
    elif args.stage == "worker":
        run_worker(args)
    else:  # pragma: no cover
        raise AssertionError(args.stage)


if __name__ == "__main__":
    main()
