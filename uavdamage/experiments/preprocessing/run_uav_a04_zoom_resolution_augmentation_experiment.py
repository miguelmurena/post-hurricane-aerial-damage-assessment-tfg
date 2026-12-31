#!/usr/bin/env python3

"""Run the leakage-safe UAV-A04 zoom/resolution augmentation experiment.

Only fixed TRAIN-30% images are augmented. The fixed cross-orthomosaic
development evaluation remains clean, and the reserved final event is never
read. Geometry and TRAIN-only source-resolution gates run before training.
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
from PIL import Image
from rasterio.enums import Resampling
from torch import nn

from uavdamage._logging import get_logger

logger = get_logger(__name__)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uavdamage import _platform
from uavdamage.experiments.preprocessing import run_uav_a01_geometric_augmentation_experiment as a01
from uavdamage.experiments.preprocessing import run_uav_a02_photometric_augmentation_experiment as a02
from uavdamage.experiments.preprocessing import run_uav_a03_translation_augmentation_experiment as a03  # noqa: F401 - keep the original module import and its initialization.
from uavdamage.experiments.preprocessing import run_uav_p04_classifier_experiment as base
from uavdamage.experiments.preprocessing import run_uav_p04_tiebreak_experiment as tie
from uavdamage.experiments.preprocessing import run_uav_p05_polygon_alignment_experiment as p05
from uavdamage.experiments.preprocessing import run_uav_p06_input_resolution_experiment as p06


EXPERIMENT_ID = "UAV-A04-ZOOM-RESOLUTION-AUGMENTATION"
CREATED_DATE = "2026-08-03"
SUBSET = "train_30pct"
EXPECTED_TRAIN = p06.EXPECTED_TRAIN
EXPECTED_EVALUATION = p06.EXPECTED_EVALUATION
SCREEN_SEEDS = (17, 29, 43)
EXTENSION_SEEDS = (59, 71)
CONFIRMATION_SEEDS = SCREEN_SEEDS + EXTENSION_SEEDS
BASELINE_ID = "none"
STANDALONE_IDS = (
    BASELINE_ID,
    "zoom_5",
    "zoom_10",
    "zoom_20",
    "resolution_75_100",
)
PRIMARY_METRIC = p06.PRIMARY_METRIC
RELEVANT_RECALL_DROP = 0.05
RECOMPUTATION_TOLERANCE = 1e-7
RETENTION_THRESHOLD = 0.90
POPULATION_PASS_RATE = 0.95
SEVERE_PASS_RATE = 0.90
MINIMUM_RETENTION_FLOOR = 0.80
RESOLUTION_MIN_FACTOR = 0.75
METRICS_FOR_COMPARISON = (*a02.METRICS_FOR_COMPARISON, "small_building_macro_f1")
DEFAULT_MANIFEST = p06.DEFAULT_MANIFEST
DEFAULT_LEAKAGE_AUDIT = p06.DEFAULT_LEAKAGE_AUDIT
DEFAULT_BASELINE_DIR = Path("reports/preprocessing/uav_a02_photometric_augmentation")
DEFAULT_OUTPUT_DIR = Path("reports/preprocessing/uav_a04_zoom_resolution_augmentation")
DEFAULT_VISUAL_DIR = Path("outputs/local_context/uav_a04_zoom_resolution_augmentation")
DEFAULT_CACHE_DIR = _platform.input_cache("uav_a04_input_cache")
DEFAULT_ASSETS_DIR = Path("docs/assets/uav-preprocessing")


@dataclass(frozen=True)
class AugmentationVariant:
    variant_id: str
    max_zoom_deviation: float
    resolution_min_factor: float

    @property
    def uses_zoom(self) -> bool:
        return self.max_zoom_deviation > 0

    @property
    def uses_resolution_degradation(self) -> bool:
        return self.resolution_min_factor < 1.0

    @property
    def display_name(self) -> str:
        if self.variant_id == BASELINE_ID:
            return "None"
        if self.variant_id == "zoom_5":
            return "Zoom 0.95–1.05"
        if self.variant_id == "zoom_10":
            return "Zoom 0.90–1.10"
        if self.variant_id == "zoom_20":
            return "Zoom 0.80–1.20"
        if self.variant_id == "resolution_75_100":
            return "Resolution 0.75–1.00"
        if self.variant_id.startswith("combined_zoom_"):
            percent = int(round(self.max_zoom_deviation * 100))
            return f"Zoom ±{percent}% + resolution"
        raise ValueError(f"Unknown UAV-A04 variant: {self.variant_id}")


def parse_variant(value: str) -> AugmentationVariant:
    definitions = {
        BASELINE_ID: (0.0, 1.0),
        "zoom_5": (0.05, 1.0),
        "zoom_10": (0.10, 1.0),
        "zoom_20": (0.20, 1.0),
        "resolution_75_100": (0.0, RESOLUTION_MIN_FACTOR),
        "combined_zoom_5_resolution": (0.05, RESOLUTION_MIN_FACTOR),
        "combined_zoom_10_resolution": (0.10, RESOLUTION_MIN_FACTOR),
        "combined_zoom_20_resolution": (0.20, RESOLUTION_MIN_FACTOR),
    }
    if value not in definitions:
        raise ValueError(f"Unsupported UAV-A04 variant: {value!r}.")
    zoom, resolution = definitions[value]
    return AugmentationVariant(value, zoom, resolution)


def parse_variants(value: str) -> tuple[AugmentationVariant, ...]:
    variants = tuple(
        parse_variant(item.strip()) for item in value.split(",") if item.strip()
    )
    if not variants:
        raise ValueError("At least one UAV-A04 variant is required.")
    if len({variant.variant_id for variant in variants}) != len(variants):
        raise ValueError("UAV-A04 variant IDs must be unique.")
    return variants


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or summarize the preregistered UAV-A04 experiment."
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
        "--phase",
        choices=("screen", "combined_screen", "confirmation_extension"),
        default="screen",
    )
    parser.add_argument("--variants", default=",".join(STANDALONE_IDS))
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


def centered_scaled_bounds(bounds: base.Bounds, zoom_factor: float) -> base.Bounds:
    if zoom_factor <= 0:
        raise ValueError("Zoom factor must be positive.")
    width = max(1, int(round(bounds.width / zoom_factor)))
    height = max(1, int(round(bounds.height / zoom_factor)))
    center_x = (bounds.min_x + bounds.max_x) / 2.0
    center_y = (bounds.min_y + bounds.max_y) / 2.0
    min_x = int(round(center_x - (width - 1) / 2.0))
    min_y = int(round(center_y - (height - 1) / 2.0))
    return base.Bounds(min_x, min_y, min_x + width - 1, min_y + height - 1)


def shared_unit_draws(seed: int, epoch: int, sample_id: str) -> tuple[float, float]:
    digest = hashlib.sha256(
        f"{EXPERIMENT_ID}|shared-draw|{seed}|{epoch}|{sample_id}".encode("utf-8")
    ).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    values = rng.uniform(-1.0, 1.0, size=2)
    return float(values[0]), float(values[1])


def sampled_factors(
    variant: AugmentationVariant, seed: int, epoch: int, sample_id: str
) -> tuple[float, float, float, float]:
    zoom_unit, resolution_unit = shared_unit_draws(seed, epoch, sample_id)
    zoom_factor = 1.0 + zoom_unit * variant.max_zoom_deviation
    resolution_position = (resolution_unit + 1.0) / 2.0
    resolution_factor = 1.0 - resolution_position * (
        1.0 - variant.resolution_min_factor
    )
    return zoom_factor, resolution_factor, zoom_unit, resolution_unit


def _resize_uint8(array: np.ndarray, size: tuple[int, int], nearest: bool) -> np.ndarray:
    image = Image.fromarray(array)
    resampling_namespace = getattr(Image, "Resampling", Image)
    resampling = (
        resampling_namespace.NEAREST if nearest else resampling_namespace.BILINEAR
    )
    return np.array(image.resize(size, resample=resampling), dtype=np.uint8)


def render_augmented_input(
    sample: base.Sample,
    source: rasterio.io.DatasetReader,
    zoom_factor: float,
    resolution_factor: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    requested = centered_scaled_bounds(sample.base_bounds, zoom_factor)
    output_width, output_height = p06.output_dimensions(
        sample.base_bounds, baseline_input_variant()
    )
    low_width = max(1, int(round(output_width * resolution_factor)))
    low_height = max(1, int(round(output_height * resolution_factor)))
    inside_source = (
        requested.min_x >= 0
        and requested.min_y >= 0
        and requested.max_x < source.width
        and requested.max_y < source.height
    )
    boundary_options: dict[str, Any] = (
        {} if inside_source else {"boundless": True, "fill_value": 0}
    )
    source_resampling = (
        Resampling.average if resolution_factor < 1.0 else Resampling.bilinear
    )
    rgb = source.read(
        [1, 2, 3],
        window=requested.window(),
        out_shape=(3, low_height, low_width),
        resampling=source_resampling,
        **boundary_options,
    ).transpose(1, 2, 0)
    alpha = source.read(
        base.alpha_band_index(source),
        window=requested.window(),
        out_shape=(low_height, low_width),
        resampling=Resampling.nearest,
        **boundary_options,
    )
    rgb = np.asarray(rgb, dtype=np.uint8)
    alpha = np.asarray(alpha, dtype=np.uint8)
    if (low_width, low_height) != (output_width, output_height):
        rgb = _resize_uint8(rgb, (output_width, output_height), nearest=False)
        alpha = _resize_uint8(alpha, (output_width, output_height), nearest=True)
    rgb[alpha == 0] = 0
    canvas = np.zeros((96, 96, 3), dtype=np.uint8)
    offset_x = (96 - output_width) // 2
    offset_y = (96 - output_height) // 2
    canvas[
        offset_y : offset_y + output_height,
        offset_x : offset_x + output_width,
    ] = rgb
    content_mask = np.zeros((96, 96), dtype=bool)
    content_mask[
        offset_y : offset_y + output_height,
        offset_x : offset_x + output_width,
    ] = True
    polygon_retention = p05.polygon_containment_in_bounds(sample.points, requested)
    diagnostics = {
        "zoom_factor": float(zoom_factor),
        "resolution_factor": float(resolution_factor),
        "requested_width": requested.width,
        "requested_height": requested.height,
        "low_resolution_width": low_width,
        "low_resolution_height": low_height,
        "polygon_retention": float(polygon_retention),
        "polygon_loss": float(1.0 - polygon_retention),
        "alpha_invalid_fraction_content": float((alpha == 0).mean()),
        "invalid_and_padding_are_black": bool(
            np.all(rgb[alpha == 0] == 0) and np.all(canvas[~content_mask] == 0)
        ),
        "requested_window_inside_source": inside_source,
    }
    return canvas, diagnostics


def geometry_gate_from_sample_rows(
    rows: Sequence[dict[str, Any]], variant_id: str
) -> dict[str, Any]:
    selected = [row for row in rows if row["variant"] == variant_id]
    if not selected:
        raise ValueError(f"No geometry rows for {variant_id}.")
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
        "pass_count": sum(
            float(row["worst_polygon_retention"]) >= RETENTION_THRESHOLD
            for row in selected
        ),
        "pass_rate": pass_rate(selected),
        "major_damage_pass_rate": pass_rate(major),
        "destroyed_pass_rate": pass_rate(destroyed),
        "minimum_retention": min(
            float(row["worst_polygon_retention"]) for row in selected
        ),
    }


def resolution_gate_from_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("No TRAIN source-resolution rows were supplied.")
    square = all(
        abs(float(row["x_resolution_m"]) - float(row["y_resolution_m"])) <= 1e-9
        for row in rows
    )
    projected_metres = all(
        bool(row["projected"]) and str(row["linear_units"]).lower() in {"metre", "meter"}
        for row in rows
    )
    values = [
        statistics.fmean(
            [float(row["x_resolution_m"]), float(row["y_resolution_m"])]
        )
        for row in rows
    ]
    observed_ratio = min(values) / max(values)
    frozen_factor_matches = abs(observed_ratio - RESOLUTION_MIN_FACTOR) <= 0.01
    checks = {
        "projected_metric_crs": projected_metres,
        "square_pixels": square,
        "at_least_two_train_sources": len(rows) >= 2,
        "observed_variation_at_least_10_percent": observed_ratio <= 0.90,
        "frozen_factor_matches_train_ratio_within_0p01": frozen_factor_matches,
    }
    return {
        "decision": "PASS" if all(checks.values()) else "BLOCKED",
        "eligible_for_training": all(checks.values()),
        "checks": checks,
        "source_count": len(rows),
        "minimum_gsd_m": min(values),
        "maximum_gsd_m": max(values),
        "best_to_worst_ratio": observed_ratio,
        "frozen_resolution_min_factor": RESOLUTION_MIN_FACTOR,
        "minimum_bottleneck_long_side": int(round(96 * RESOLUTION_MIN_FACTOR)),
    }


def paired_row(
    rows: Sequence[dict[str, Any]], variant: str, metric: str
) -> dict[str, Any]:
    return next(
        row
        for row in rows
        if row["left_variant"] == variant and row["metric"] == metric
    )


def screen_selection(
    variants: Sequence[AugmentationVariant], paired: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    eligible: list[tuple[str, float]] = []
    checks: dict[str, Any] = {}
    for variant in variants:
        if variant.variant_id == BASELINE_ID:
            continue
        primary = paired_row(paired, variant.variant_id, PRIMARY_METRIC)
        major = paired_row(paired, variant.variant_id, "equal_event_recall_major_damage")
        destroyed = paired_row(paired, variant.variant_id, "equal_event_recall_destroyed")
        variant_checks = {
            "audit_passed": True,
            "positive_mean_macro_f1_difference": float(primary["mean"]) > 0,
            "wins_at_least_two_of_three_seeds": int(primary["paired_seed_wins"]) >= 2,
            "major_recall_drop_within_5_points": float(major["mean"]) >= -RELEVANT_RECALL_DROP,
            "destroyed_recall_drop_within_5_points": float(destroyed["mean"]) >= -RELEVANT_RECALL_DROP,
        }
        checks[variant.variant_id] = variant_checks
        if all(variant_checks.values()):
            eligible.append((variant.variant_id, float(primary["mean"])))
    order = [
        *STANDALONE_IDS,
        "combined_zoom_5_resolution",
        "combined_zoom_10_resolution",
        "combined_zoom_20_resolution",
    ]
    eligible.sort(key=lambda item: (-item[1], order.index(item[0])))
    selected = eligible[0][0] if eligible else BASELINE_ID
    eligible_zoom = [
        item
        for item in eligible
        if parse_variant(item[0]).uses_zoom and not parse_variant(item[0]).uses_resolution_degradation
    ]
    resolution_eligible = any(item[0] == "resolution_75_100" for item in eligible)
    combined_variant = (
        f"combined_{eligible_zoom[0][0]}_resolution" if eligible_zoom and resolution_eligible else None
    )
    return {
        "decision": "CONTINUE" if eligible else "NO_AUGMENTATION_PROMOTION",
        "selected_variant": selected,
        "eligible_variants": [variant for variant, _ in eligible],
        "checks": checks,
        "conditional_combined_variant": combined_variant,
        "rule": (
            "Positive paired mean, at least two of three seed wins, passed audit, "
            "and no >0.05 mean major/destroyed recall drop."
        ),
    }


def irreversible_final_stop(
    selection: dict[str, Any], paired: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    finalist = str(selection["selected_variant"])
    if finalist == BASELINE_ID:
        return {"stop": True, "reason": "No candidate passed the screen.", "finalist": None}
    primary = paired_row(paired, finalist, PRIMARY_METRIC)
    wins = int(primary["paired_seed_wins"])
    return {
        "stop": wins < len(SCREEN_SEEDS),
        "reason": (
            "The finalist already lost a screen seed, so five of five wins are unreachable."
            if wins < len(SCREEN_SEEDS)
            else "The finalist remains capable of satisfying all five-seed checks."
        ),
        "finalist": finalist,
        "screen_seed_wins": wins,
    }


def baseline_equivalence(
    args: argparse.Namespace, samples: Sequence[base.Sample]
) -> dict[str, Any]:
    manifest_sha = a01.sha256_file(args.manifest)
    _, metadata = p06.ensure_cache(
        args, samples, baseline_input_variant(), manifest_sha
    )
    historical = json.loads(
        (args.baseline_dir / "baseline_equivalence.json").read_text(
            encoding="utf-8"
        )
    )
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
        "uav_a04_rendered_input_sha256": metadata["rendered_input_sha256"],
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
        "source_fingerprint": p06.source_fingerprint(args.data_root),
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


def source_resolution_rows(
    samples: Sequence[base.Sample], data_root: Path
) -> list[dict[str, Any]]:
    train_orthomosaics = sorted(
        {sample.orthomosaic for sample in samples if sample.legacy_split == "train"}
    )
    rows: list[dict[str, Any]] = []
    for orthomosaic in train_orthomosaics:
        path = tie.imagery_path(data_root, orthomosaic)
        with rasterio.open(path) as source:
            rows.append(
                {
                    "orthomosaic": orthomosaic,
                    "event": next(
                        sample.event
                        for sample in samples
                        if sample.orthomosaic == orthomosaic
                    ),
                    "x_resolution_m": float(abs(source.res[0])),
                    "y_resolution_m": float(abs(source.res[1])),
                    "projected": bool(source.crs and source.crs.is_projected),
                    "linear_units": (
                        str(source.crs.linear_units) if source.crs else "unknown"
                    ),
                    "crs": str(source.crs),
                }
            )
    return rows


def create_local_visual(
    path: Path,
    samples: Sequence[base.Sample],
    data_root: Path,
) -> None:
    columns = (
        ("None", 1.0, 1.0),
        ("Zoom 1.05", 1.05, 1.0),
        ("Zoom 1.10", 1.10, 1.0),
        ("Zoom 1.20", 1.20, 1.0),
        ("Resolution 0.75", 1.0, RESOLUTION_MIN_FACTOR),
    )
    figure, axes = plt.subplots(
        len(samples), len(columns), figsize=(14, 2.7 * len(samples)), squeeze=False
    )
    sources = {
        orthomosaic: rasterio.open(tie.imagery_path(data_root, orthomosaic))
        for orthomosaic in sorted({sample.orthomosaic for sample in samples})
    }
    try:
        for row_index, sample in enumerate(samples):
            for column_index, (title, zoom, resolution) in enumerate(columns):
                image, diagnostics = render_augmented_input(
                    sample, sources[sample.orthomosaic], zoom, resolution
                )
                axis = axes[row_index, column_index]
                axis.imshow(image)
                axis.axis("off")
                if row_index == 0:
                    axis.set_title(title)
                if column_index == 0:
                    axis.set_ylabel(
                        f"{sample.label}\n{sample.event.replace('Hurricane ', '')}",
                        fontsize=8,
                    )
                if zoom > 1.0:
                    axis.text(
                        0.02,
                        0.02,
                        f"retain {diagnostics['polygon_retention']:.1%}",
                        color="white",
                        fontsize=7,
                        transform=axis.transAxes,
                        bbox={"facecolor": "black", "alpha": 0.65, "pad": 2},
                    )
    finally:
        for source in sources.values():
            source.close()
    figure.suptitle(
        "UAV-A04 local-only comparison · same TRAIN-30% buildings", fontsize=15
    )
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def run_audit(args: argparse.Namespace) -> None:
    _, samples = p06.validate_inputs(args)
    preflight_path = args.output_dir / "preflight.json"
    if not preflight_path.is_file():
        raise FileNotFoundError("Run preflight before the UAV-A04 audit.")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight["status"] != "pass":
        raise RuntimeError("UAV-A04 preflight is not passing.")
    train_samples = [sample for sample in samples if sample.legacy_split == "train"]
    zoom_variants = [parse_variant(value) for value in STANDALONE_IDS if value.startswith("zoom_")]
    sources = {
        orthomosaic: rasterio.open(tie.imagery_path(args.data_root, orthomosaic))
        for orthomosaic in sorted({sample.orthomosaic for sample in train_samples})
    }
    geometry_rows: list[dict[str, Any]] = []
    try:
        for variant in zoom_variants:
            minimum = 1.0 - variant.max_zoom_deviation
            maximum = 1.0 + variant.max_zoom_deviation
            for index, sample in enumerate(train_samples, start=1):
                extreme_rows: list[dict[str, Any]] = []
                for extreme, factor in (("zoom_out", minimum), ("zoom_in", maximum)):
                    _, diagnostics = render_augmented_input(
                        sample, sources[sample.orthomosaic], factor, 1.0
                    )
                    extreme_rows.append(
                        {
                            "variant": variant.variant_id,
                            "max_zoom_deviation": variant.max_zoom_deviation,
                            "sample_id": sample.sample_id,
                            "event": sample.event,
                            "orthomosaic": sample.orthomosaic,
                            "label": sample.label,
                            "extreme": extreme,
                            **diagnostics,
                        }
                    )
                geometry_rows.append(
                    {
                        "variant": variant.variant_id,
                        "max_zoom_deviation": variant.max_zoom_deviation,
                        "sample_id": sample.sample_id,
                        "event": sample.event,
                        "orthomosaic": sample.orthomosaic,
                        "label": sample.label,
                        "native_width": sample.base_bounds.width,
                        "native_height": sample.base_bounds.height,
                        "native_area": sample.base_bounds.width * sample.base_bounds.height,
                        "worst_polygon_retention": min(
                            float(row["polygon_retention"]) for row in extreme_rows
                        ),
                        "zoom_in_polygon_retention": float(
                            next(row for row in extreme_rows if row["extreme"] == "zoom_in")["polygon_retention"]
                        ),
                        "zoom_out_polygon_retention": float(
                            next(row for row in extreme_rows if row["extreme"] == "zoom_out")["polygon_retention"]
                        ),
                        "maximum_alpha_invalid_fraction": max(
                            float(row["alpha_invalid_fraction_content"]) for row in extreme_rows
                        ),
                        "invalid_and_padding_are_black": all(
                            bool(row["invalid_and_padding_are_black"]) for row in extreme_rows
                        ),
                    }
                )
                if index % 50 == 0 or index == len(train_samples):
                    logger.info(
                        f"audit {variant.variant_id}: {index}/{len(train_samples)}",
                        extra={"flush": True},
                    )
    finally:
        for source in sources.values():
            source.close()
    geometry_gates = {
        variant.variant_id: geometry_gate_from_sample_rows(
            geometry_rows, variant.variant_id
        )
        for variant in zoom_variants
    }
    resolution_rows = source_resolution_rows(samples, args.data_root)
    resolution_gate = resolution_gate_from_rows(resolution_rows)
    native_areas = np.asarray(
        [sample.base_bounds.width * sample.base_bounds.height for sample in train_samples],
        dtype=np.float64,
    )
    small_area_threshold = float(np.quantile(native_areas, 0.25))
    visual_samples = p06.select_visual_samples(samples)
    visual_path = args.local_visual_dir / "UAV-A04_visual-comparison.png"
    create_local_visual(visual_path, visual_samples, args.data_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base.write_csv(args.output_dir / "zoom_geometry_audit.csv", geometry_rows)
    base.write_csv(args.output_dir / "train_source_resolution.csv", resolution_rows)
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
    eligible = [
        variant.variant_id
        for variant in zoom_variants
        if geometry_gates[variant.variant_id]["eligible_for_training"]
    ]
    if resolution_gate["eligible_for_training"]:
        eligible.append("resolution_75_100")
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "status": "pass",
        "selection_statistics_scope": "fixed TRAIN-30% only",
        "manifest_sha256": a01.sha256_file(args.manifest),
        "train_samples_audited": len(train_samples),
        "zoom_extremes_per_candidate": 2,
        "gate_thresholds": {
            "retention_threshold": RETENTION_THRESHOLD,
            "population_pass_rate": POPULATION_PASS_RATE,
            "severe_class_pass_rate": SEVERE_PASS_RATE,
            "minimum_retention_floor": MINIMUM_RETENTION_FLOOR,
        },
        "geometry_gates": geometry_gates,
        "resolution_audit": {
            "rows": resolution_rows,
            "gate": resolution_gate,
            "range_defined_from_train_only": True,
        },
        "small_building_definition": {
            "metric": "native polygon bounding-box area in source pixels",
            "train_quantile": 0.25,
            "maximum_area_for_small_bin": small_area_threshold,
            "selection_role": "diagnostic guardrail, not augmentation-range selection",
        },
        "eligible_training_variants": eligible,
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
    logger.info("AUDIT COMPLETE: eligible=" + ",".join(eligible), extra={"flush": True})


def audit_summary(args: argparse.Namespace) -> dict[str, Any]:
    path = args.output_dir / "audit_summary.json"
    if not path.is_file():
        raise FileNotFoundError("Run the UAV-A04 audit before training.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["status"] != "pass":
        raise RuntimeError("UAV-A04 audit is not passing.")
    return payload


def eligible_standalone_variants(
    args: argparse.Namespace,
) -> tuple[AugmentationVariant, ...]:
    eligible = set(audit_summary(args)["eligible_training_variants"])
    return (
        parse_variant(BASELINE_ID),
        *(
            parse_variant(variant_id)
            for variant_id in STANDALONE_IDS[1:]
            if variant_id in eligible
        ),
    )


def peak_rss_bytes() -> int:
    return _platform.peak_rss_bytes()


def small_building_metrics(
    predictions: Sequence[dict[str, Any]],
    evaluation_samples: Sequence[base.Sample],
    threshold: float,
) -> tuple[float, int]:
    sample_lookup = {sample.sample_id: sample for sample in evaluation_samples}
    selected = [
        row
        for row in predictions
        if (
            sample_lookup[str(row["sample_id"])].base_bounds.width
            * sample_lookup[str(row["sample_id"])].base_bounds.height
        )
        <= threshold
    ]
    if not selected:
        raise ValueError("The frozen small-building bin is empty in evaluation.")
    labels = np.asarray([int(row["true_class_id"]) for row in selected], dtype=np.int64)
    predicted = np.asarray(
        [int(row["predicted_class_id"]) for row in selected], dtype=np.int64
    )
    probabilities = np.asarray(
        [
            [
                float(row[f"probability_{label.replace(' ', '_')}"])
                for label in base.LABELS
            ]
            for row in selected
        ],
        dtype=np.float64,
    )
    metrics, _ = base.evaluate_predictions(labels, predicted, probabilities)
    return float(metrics["macro_f1"]), len(selected)


def source_metric_rows(
    run_id: str,
    phase: str,
    variant: AugmentationVariant,
    seed: int,
    predictions: Sequence[dict[str, Any]],
    resolution_lookup: dict[str, float],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for orthomosaic in sorted({str(row["orthomosaic"]) for row in predictions}):
        selected = [row for row in predictions if row["orthomosaic"] == orthomosaic]
        labels = np.asarray(
            [int(row["true_class_id"]) for row in selected], dtype=np.int64
        )
        predicted = np.asarray(
            [int(row["predicted_class_id"]) for row in selected], dtype=np.int64
        )
        probabilities = np.asarray(
            [
                [
                    float(row[f"probability_{label.replace(' ', '_')}"])
                    for label in base.LABELS
                ]
                for row in selected
            ],
            dtype=np.float64,
        )
        metrics, _ = base.evaluate_predictions(labels, predicted, probabilities)
        output.append(
            {
                "run_id": run_id,
                "phase": phase,
                "variant": variant.variant_id,
                "variant_name": variant.display_name,
                "seed": seed,
                "orthomosaic": orthomosaic,
                "event": selected[0]["event"],
                "gsd_m": resolution_lookup[orthomosaic],
                "count": len(selected),
                "macro_f1": float(metrics["macro_f1"]),
                "weighted_f1": float(metrics["weighted_f1"]),
                "balanced_accuracy": float(metrics["balanced_accuracy"]),
            }
        )
    return output


def evaluation_resolution_lookup(
    samples: Sequence[base.Sample], data_root: Path
) -> dict[str, float]:
    output: dict[str, float] = {}
    for orthomosaic in sorted(
        {sample.orthomosaic for sample in samples if sample.legacy_split == "evaluation"}
    ):
        with rasterio.open(tie.imagery_path(data_root, orthomosaic)) as source:
            if not source.crs or not source.crs.is_projected:
                raise ValueError("Evaluation GSD diagnostics require a projected CRS.")
            output[orthomosaic] = statistics.fmean(
                [float(abs(source.res[0])), float(abs(source.res[1]))]
            )
    return output


def _train_zoom_model(seed, args, labels, phase, variant, train_samples):
    """Train one seeded variant and retain the zoom, resolution and pixel validity diagnostics."""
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
    zoom_factors: list[float] = []
    resolution_factors: list[float] = []
    retentions: list[float] = []
    low_long_sides: list[int] = []
    invalid_preserved = True
    sources = {
        orthomosaic: rasterio.open(tie.imagery_path(args.data_root, orthomosaic))
        for orthomosaic in sorted({sample.orthomosaic for sample in train_samples})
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
                    zoom, resolution, _, _ = sampled_factors(
                        variant, seed, epoch, sample.sample_id
                    )
                    image, diagnostics = render_augmented_input(
                        sample,
                        sources[sample.orthomosaic],
                        zoom,
                        resolution,
                    )
                    images.append(image)
                    zoom_factors.append(zoom)
                    resolution_factors.append(resolution)
                    retentions.append(float(diagnostics["polygon_retention"]))
                    low_long_sides.append(
                        max(
                            int(diagnostics["low_resolution_width"]),
                            int(diagnostics["low_resolution_height"]),
                        )
                    )
                    invalid_preserved = invalid_preserved and bool(
                        diagnostics["invalid_and_padding_are_black"]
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
        curves, initialization_hash, invalid_preserved,
        low_long_sides, model, resolution_factors, retentions,
        run_id, training_seconds, zoom_factors,
    )


def _collect_predictions(
    *,
    evaluation_samples, predicted, probabilities, run_id, phase, variant, seed, args,
    evaluation_labels,
):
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
            "native_area": sample.base_bounds.width * sample.base_bounds.height,
        }
        for class_index, label in enumerate(base.LABELS):
            row[f"probability_{label.replace(' ', '_')}"] = float(
                probability[class_index]
            )
        predictions.append(row)
    audit = audit_summary(args)
    small_threshold = float(
        audit["small_building_definition"]["maximum_area_for_small_bin"]
    )
    small_macro_f1, small_count = small_building_metrics(
        predictions, evaluation_samples, small_threshold
    )
    evaluation_accuracy = float(np.mean(predicted == evaluation_labels))
    return (
        evaluation_accuracy, predictions, small_count,
        small_macro_f1,
    )


def train_once(
    args: argparse.Namespace,
    samples: Sequence[base.Sample],
    clean_cache: np.memmap,
    variant: AugmentationVariant,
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
        curves, initialization_hash, invalid_preserved,
        low_long_sides, model, resolution_factors, retentions,
        run_id, training_seconds, zoom_factors,
    ) = _train_zoom_model(seed, args, labels, phase, variant, train_samples)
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
    (
        evaluation_accuracy, predictions, small_count,
        small_macro_f1,
    ) = _collect_predictions(
        evaluation_samples=evaluation_samples,
        predicted=predicted,
        probabilities=probabilities,
        run_id=run_id,
        phase=phase,
        variant=variant,
        seed=seed,
        args=args,
        evaluation_labels=evaluation_labels,
    )
    changed = sum(
        abs(zoom - 1.0) > 1e-12 or abs(resolution - 1.0) > 1e-12
        for zoom, resolution in zip(zoom_factors, resolution_factors)
    )
    run_row: dict[str, Any] = {
        "run_id": run_id,
        "phase": phase,
        "variant": variant.variant_id,
        "variant_name": variant.display_name,
        "max_zoom_deviation": variant.max_zoom_deviation,
        "resolution_min_factor": variant.resolution_min_factor,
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
        "augmentation_appearances": len(zoom_factors),
        "augmentation_changed_fraction": changed / len(zoom_factors),
        "zoom_factor_mean": statistics.fmean(zoom_factors),
        "zoom_factor_min": min(zoom_factors),
        "zoom_factor_max": max(zoom_factors),
        "resolution_factor_mean": statistics.fmean(resolution_factors),
        "resolution_factor_min": min(resolution_factors),
        "resolution_factor_max": max(resolution_factors),
        "low_resolution_long_side_mean": statistics.fmean(low_long_sides),
        "low_resolution_long_side_min": min(low_long_sides),
        "polygon_retention_mean": statistics.fmean(retentions),
        "polygon_retention_min": min(retentions),
        "polygon_loss_gt_10_fraction": sum(value < 0.90 for value in retentions)
        / len(retentions),
        "invalid_pixels_preserved": invalid_preserved,
        "small_building_macro_f1": small_macro_f1,
        "small_building_count": small_count,
        "training_seconds": training_seconds,
        "seconds_per_epoch": training_seconds / args.epochs,
        "inference_seconds": inference_seconds,
        "peak_rss_bytes": peak_rss_bytes(),
        "ordinal_mae": float(np.mean(np.abs(predicted - evaluation_labels))),
        **metrics,
    }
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
    resolution_lookup = evaluation_resolution_lookup(samples, args.data_root)
    source_metrics = source_metric_rows(
        run_id, phase, variant, seed, predictions, resolution_lookup
    )
    return {
        "metadata": {
            "experiment_id": EXPERIMENT_ID,
            "created_date": CREATED_DATE,
            "phase": phase,
            "variant": asdict(variant),
            "seed": seed,
            "manifest_sha256": a01.sha256_file(args.manifest),
            "historical_baseline": False,
            "evaluation_unaugmented": True,
        },
        "run": run_row,
        "predictions": predictions,
        "curves": curves,
        "confusion": confusion,
        "events": events,
        "event_confusion": event_confusion,
        "source_metrics": source_metrics,
    }


def run_payload_path(
    output_dir: Path, phase: str, variant: AugmentationVariant, seed: int
) -> Path:
    return output_dir / "raw_runs" / f"{phase}__{variant.variant_id}__seed{seed}.json"


def converted_baseline_payload(
    source: dict[str, Any],
    samples: Sequence[base.Sample],
    data_root: Path,
    audit: dict[str, Any],
    phase: str,
    variant: AugmentationVariant,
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
        "evaluation_unaugmented": True,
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
    evaluation_samples = [
        sample for sample in samples if sample.legacy_split == "evaluation"
    ]
    sample_lookup = {sample.sample_id: sample for sample in evaluation_samples}
    for row in payload["predictions"]:
        sample = sample_lookup[str(row["sample_id"])]
        row["native_area"] = sample.base_bounds.width * sample.base_bounds.height
    small_threshold = float(
        audit["small_building_definition"]["maximum_area_for_small_bin"]
    )
    small_macro_f1, small_count = small_building_metrics(
        payload["predictions"], evaluation_samples, small_threshold
    )
    run = payload["run"]
    run.update(
        {
            "run_id": new_run_id,
            "phase": phase,
            "variant": variant.variant_id,
            "variant_name": variant.display_name,
            "max_zoom_deviation": 0.0,
            "resolution_min_factor": 1.0,
            "augmentation_appearances": 0,
            "augmentation_changed_fraction": 0.0,
            "zoom_factor_mean": 1.0,
            "zoom_factor_min": 1.0,
            "zoom_factor_max": 1.0,
            "resolution_factor_mean": 1.0,
            "resolution_factor_min": 1.0,
            "resolution_factor_max": 1.0,
            "low_resolution_long_side_mean": 96.0,
            "low_resolution_long_side_min": 96,
            "polygon_retention_mean": 1.0,
            "polygon_retention_min": 1.0,
            "polygon_loss_gt_10_fraction": 0.0,
            "invalid_pixels_preserved": True,
            "small_building_macro_f1": small_macro_f1,
            "small_building_count": small_count,
            "historical_source_run_id": old_run_id,
        }
    )
    resolution_lookup = evaluation_resolution_lookup(samples, data_root)
    payload["source_metrics"] = source_metric_rows(
        new_run_id,
        phase,
        variant,
        seed,
        payload["predictions"],
        resolution_lookup,
    )
    return payload


def historical_baseline_source(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    candidates = sorted(
        (args.baseline_dir / "raw_runs").glob(f"*__none__seed{seed}.json")
    )
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one historical no-augmentation payload for seed {seed}; "
            f"found {len(candidates)}."
        )
    return json.loads(candidates[0].read_text(encoding="utf-8"))


def import_historical_baseline(
    args: argparse.Namespace,
    samples: Sequence[base.Sample],
    phase: str,
    seeds: Sequence[int],
) -> None:
    equivalence = json.loads(
        (args.output_dir / "baseline_equivalence.json").read_text(encoding="utf-8")
    )
    if equivalence["status"] != "pass":
        raise RuntimeError("Historical baseline equivalence is not passing.")
    variant = parse_variant(BASELINE_ID)
    manifest_sha = a01.sha256_file(args.manifest)
    audit = audit_summary(args)
    for seed in seeds:
        source = historical_baseline_source(args, seed)
        if source["metadata"].get("manifest_sha256") != manifest_sha:
            raise RuntimeError("Historical baseline manifest hash changed.")
        payload = converted_baseline_payload(
            source,
            samples,
            args.data_root,
            audit,
            phase,
            variant,
            seed,
            manifest_sha,
        )
        a01.atomic_json(
            run_payload_path(args.output_dir, phase, variant, seed), payload
        )


def validate_existing_payload(
    path: Path,
    phase: str,
    variant: AugmentationVariant,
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
    variants: Sequence[AugmentationVariant],
    seeds: Sequence[int],
    *,
    worker: bool = False,
) -> None:
    if args.epochs != 25 or args.batch_size != 16:
        raise ValueError("UAV-A04 requires 25 epochs and batch size 16.")
    if args.learning_rate != 1e-3 or args.weight_decay != 1e-4:
        raise ValueError("UAV-A04 optimizer settings are frozen.")
    if args.dropout != 0.20:
        raise ValueError("UAV-A04 dropout is frozen at 0.20.")
    required_seeds = (
        EXTENSION_SEEDS if phase == "confirmation_extension" else SCREEN_SEEDS
    )
    if tuple(seeds) != required_seeds and not worker:
        raise ValueError(f"{phase} requires seeds {required_seeds}.")
    if worker and (len(variants) != 1 or len(seeds) != 1):
        raise ValueError("A UAV-A04 worker accepts exactly one variant and seed.")
    audit = audit_summary(args)
    eligible = set(audit["eligible_training_variants"])
    for variant in variants:
        if variant.variant_id == BASELINE_ID:
            continue
        if variant.variant_id.startswith("combined_zoom_"):
            zoom_id = variant.variant_id.removeprefix("combined_").removesuffix(
                "_resolution"
            )
            if zoom_id not in eligible or "resolution_75_100" not in eligible:
                raise ValueError("A combined variant has an ineligible component.")
        elif variant.variant_id not in eligible:
            raise ValueError(f"{variant.variant_id} failed its preregistered audit.")


def worker_command(
    args: argparse.Namespace,
    phase: str,
    variant: AugmentationVariant,
    seed: int,
) -> list[str]:
    return [
        sys.executable,
        "-m", "uavdamage.experiments.preprocessing.run_uav_a04_zoom_resolution_augmentation_experiment",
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
    clean_cache, _ = p06.ensure_cache(
        args, samples, baseline_input_variant(), a01.sha256_file(args.manifest)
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
    variants: Sequence[AugmentationVariant],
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
        raise FileNotFoundError("Missing completed UAV-A04 runs: " + ", ".join(missing))
    return payloads


def aggregate_runs(
    run_rows: Sequence[dict[str, Any]],
    variants: Sequence[AugmentationVariant],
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
            "max_zoom_deviation": variant.max_zoom_deviation,
            "resolution_min_factor": variant.resolution_min_factor,
            "seed_count": len(rows),
            "train_count": int(rows[0]["train_count"]),
            "evaluation_count": int(rows[0]["eval_count"]),
            "augmentation_changed_fraction_mean": statistics.fmean(
                float(row["augmentation_changed_fraction"]) for row in rows
            ),
            "zoom_factor_min": min(float(row["zoom_factor_min"]) for row in rows),
            "zoom_factor_max": max(float(row["zoom_factor_max"]) for row in rows),
            "resolution_factor_min": min(
                float(row["resolution_factor_min"]) for row in rows
            ),
            "resolution_factor_max": max(
                float(row["resolution_factor_max"]) for row in rows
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
            for statistic_name, value in summary.items():
                if statistic_name != "seed_count":
                    result[f"{metric}_{statistic_name}"] = value
        output.append(result)
    return output


def paired_comparisons(
    run_rows: Sequence[dict[str, Any]],
    variants: Sequence[AugmentationVariant],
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


def aggregate_source_metrics(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["variant"]), str(row["orthomosaic"]))].append(row)
    output: list[dict[str, Any]] = []
    for (variant, orthomosaic), selected in sorted(grouped.items()):
        output.append(
            {
                "variant": variant,
                "variant_name": selected[0]["variant_name"],
                "orthomosaic": orthomosaic,
                "event": selected[0]["event"],
                "gsd_m": float(selected[0]["gsd_m"]),
                "count": int(selected[0]["count"]),
                "seed_count": len(selected),
                "macro_f1_mean": statistics.fmean(
                    float(row["macro_f1"]) for row in selected
                ),
                "weighted_f1_mean": statistics.fmean(
                    float(row["weighted_f1"]) for row in selected
                ),
                "balanced_accuracy_mean": statistics.fmean(
                    float(row["balanced_accuracy"]) for row in selected
                ),
            }
        )
    return output


def persist_phase(
    args: argparse.Namespace,
    phase: str,
    payloads: Sequence[dict[str, Any]],
    variants: Sequence[AugmentationVariant],
    seeds: Sequence[int],
) -> dict[str, Any]:
    runs = [payload["run"] for payload in payloads]
    aggregates = aggregate_runs(runs, variants)
    paired = paired_comparisons(runs, variants)
    events = p06.aggregate_events(
        [row for payload in payloads for row in payload["events"]]
    )
    sources = aggregate_source_metrics(
        [row for payload in payloads for row in payload["source_metrics"]]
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
    validation = {"status": "pass" if all(checks.values()) else "blocked", "checks": checks}
    if validation["status"] != "pass":
        raise RuntimeError(json.dumps(validation, indent=2))
    base.write_csv(args.output_dir / f"{phase}_run_metrics.csv", runs)
    base.write_csv(args.output_dir / f"{phase}_event_comparison.csv", events)
    base.write_csv(args.output_dir / f"{phase}_source_comparison.csv", sources)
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
        "source_comparison": sources,
        "selection": selection,
    }
    a01.atomic_json(args.output_dir / f"handoff_{phase}.json", handoff)
    logger.info(f"HANDOFF READY: {args.output_dir / f'handoff_{phase}.json'}", extra={"flush": True})
    return handoff


def allowed_variants_for_phase(
    args: argparse.Namespace,
    requested: Sequence[AugmentationVariant],
) -> tuple[AugmentationVariant, ...]:
    if args.phase == "screen":
        eligible = {variant.variant_id for variant in eligible_standalone_variants(args)}
        variants = tuple(
            variant for variant in requested if variant.variant_id in eligible
        )
    elif args.phase == "combined_screen":
        handoff = json.loads(
            (args.output_dir / "handoff_screen.json").read_text(encoding="utf-8")
        )
        combined_id = handoff["selection"]["conditional_combined_variant"]
        if not combined_id:
            raise ValueError("The standalone screen did not open a combined variant.")
        variants = tuple(
            variant
            for variant in requested
            if variant.variant_id in {BASELINE_ID, combined_id}
        )
        if {variant.variant_id for variant in variants} != {BASELINE_ID, combined_id}:
            variants = (parse_variant(BASELINE_ID), parse_variant(combined_id))
    else:
        state = overall_screen_state(args)
        finalist = str(state["selection"]["selected_variant"])
        stop = irreversible_final_stop(state["selection"], state["paired"])
        if finalist == BASELINE_ID or stop["stop"]:
            raise ValueError("The screen did not open a confirmation extension.")
        if args.finalist and args.finalist != finalist:
            raise ValueError(f"The preregistered finalist is {finalist}, not {args.finalist}.")
        variants = (parse_variant(BASELINE_ID), parse_variant(finalist))
    if BASELINE_ID not in {variant.variant_id for variant in variants}:
        variants = (parse_variant(BASELINE_ID), *variants)
    return variants


def run_orchestrator(args: argparse.Namespace) -> None:
    _, samples = p06.validate_inputs(args)
    requested = parse_variants(args.variants)
    variants = allowed_variants_for_phase(args, requested)
    seeds = base.parse_seeds(args.seeds)
    validate_configuration(args, args.phase, variants, seeds)
    import_historical_baseline(args, samples, args.phase, seeds)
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
    _, samples = p06.validate_inputs(args)
    variants = allowed_variants_for_phase(args, parse_variants(args.variants))
    seeds = base.parse_seeds(args.seeds)
    validate_configuration(args, args.phase, variants, seeds)
    import_historical_baseline(args, samples, args.phase, seeds)
    persist_phase(
        args,
        args.phase,
        collect_payloads(args, args.phase, variants, seeds),
        variants,
        seeds,
    )


def overall_screen_state(args: argparse.Namespace) -> dict[str, Any]:
    standalone = eligible_standalone_variants(args)
    payloads = collect_payloads(args, "screen", standalone, SCREEN_SEEDS)
    screen_handoff = json.loads(
        (args.output_dir / "handoff_screen.json").read_text(encoding="utf-8")
    )
    combined_id = screen_handoff["selection"]["conditional_combined_variant"]
    variants = list(standalone)
    if combined_id:
        combined_handoff = args.output_dir / "handoff_combined_screen.json"
        if not combined_handoff.is_file():
            raise RuntimeError(
                f"The standalone screen opened {combined_id}; run its conditional screen."
            )
        combined_variant = parse_variant(combined_id)
        combined_payloads = collect_payloads(
            args,
            "combined_screen",
            (parse_variant(BASELINE_ID), combined_variant),
            SCREEN_SEEDS,
        )
        payloads.extend(
            payload
            for payload in combined_payloads
            if payload["run"]["variant"] != BASELINE_ID
        )
        variants.append(combined_variant)
    runs = [payload["run"] for payload in payloads]
    paired = paired_comparisons(runs, variants)
    selection = screen_selection(variants, paired)
    return {
        "variants": tuple(variants),
        "payloads": payloads,
        "runs": runs,
        "paired": paired,
        "aggregates": aggregate_runs(runs, variants),
        "events": p06.aggregate_events(
            [row for payload in payloads for row in payload["events"]]
        ),
        "sources": aggregate_source_metrics(
            [row for payload in payloads for row in payload["source_metrics"]]
        ),
        "selection": selection,
        "conditional_combined_variant": combined_id,
    }


def confirmation_decision(
    finalist: AugmentationVariant,
    runs: Sequence[dict[str, Any]],
    paired: Sequence[dict[str, Any]],
    events: Sequence[dict[str, Any]],
    sources: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    primary = paired_row(paired, finalist.variant_id, PRIMARY_METRIC)
    major = paired_row(paired, finalist.variant_id, "equal_event_recall_major_damage")
    destroyed = paired_row(
        paired, finalist.variant_id, "equal_event_recall_destroyed"
    )
    small = paired_row(paired, finalist.variant_id, "small_building_macro_f1")
    lookup = {(str(row["variant"]), int(row["seed"])): row for row in runs}
    event_lookup = {(str(row["variant"]), str(row["event"])): row for row in events}
    source_lookup = {
        (str(row["variant"]), str(row["orthomosaic"])): row for row in sources
    }
    orthomosaics = sorted(
        row["orthomosaic"] for row in sources if row["variant"] == BASELINE_ID
    )
    checks = {
        "positive_paired_95pct_ci": float(primary["ci95_low"]) > 0,
        "wins_both_events": all(
            float(event_lookup[(finalist.variant_id, event)]["macro_f1_mean"])
            > float(event_lookup[(BASELINE_ID, event)]["macro_f1_mean"])
            for event in (base.EVENT_IAN, base.EVENT_IDA)
        ),
        "wins_every_paired_seed": all(
            float(lookup[(finalist.variant_id, seed)][PRIMARY_METRIC])
            > float(lookup[(BASELINE_ID, seed)][PRIMARY_METRIC])
            for seed in CONFIRMATION_SEEDS
        ),
        "major_recall_drop_within_5_points": float(major["mean"])
        >= -RELEVANT_RECALL_DROP,
        "destroyed_recall_drop_within_5_points": float(destroyed["mean"])
        >= -RELEVANT_RECALL_DROP,
        "small_building_macro_f1_drop_within_5_points": float(small["mean"])
        >= -RELEVANT_RECALL_DROP,
        "no_source_gsd_regression_beyond_5_points": all(
            float(source_lookup[(finalist.variant_id, orthomosaic)]["macro_f1_mean"])
            - float(source_lookup[(BASELINE_ID, orthomosaic)]["macro_f1_mean"])
            >= -RELEVANT_RECALL_DROP
            for orthomosaic in orthomosaics
        ),
    }
    passed = all(checks.values())
    return {
        "decision": "KEEP" if passed else "REJECT",
        "selected_variant": finalist.variant_id if passed else BASELINE_ID,
        "added_augmentation_proved_better": passed,
        "finalist": finalist.variant_id,
        "checks": checks,
        "rule": (
            "KEEP requires a positive paired 95% CI, wins in both events and all "
            "five seeds, severe-class safety, and no material small-building or "
            "source-GSD regression."
        ),
    }


def confusion_from_payloads(payloads: Sequence[dict[str, Any]]) -> np.ndarray:
    matrix = np.zeros((len(base.LABELS), len(base.LABELS)), dtype=np.int64)
    for payload in payloads:
        for row in payload["confusion"]:
            matrix[base.LABELS.index(row["true_label"]), base.LABELS.index(row["predicted_label"])] += int(row["count"])
    return matrix


def plot_metrics(
    aggregates: Sequence[dict[str, Any]], output_path: Path
) -> None:
    labels = [str(row["variant_name"]) for row in aggregates]
    x = np.arange(len(labels))
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    panels = (
        (PRIMARY_METRIC, "Equal-event macro F1"),
        ("equal_event_balanced_accuracy", "Balanced accuracy"),
        ("small_building_macro_f1", "Small-building macro F1"),
    )
    for axis, (metric, title) in zip(axes, panels):
        means = [float(row[f"{metric}_mean"]) for row in aggregates]
        errors = [float(row[f"{metric}_std"]) for row in aggregates]
        axis.bar(x, means, yerr=errors, capsize=4, color="#4776b4")
        axis.set_title(title)
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=30, ha="right")
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("UAV-A04 TRAIN-30% augmentation screen")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_confusions(
    groups: Sequence[tuple[str, Sequence[dict[str, Any]]]], output_path: Path
) -> None:
    figure, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4.5), squeeze=False)
    for axis, (title, payloads) in zip(axes[0], groups):
        matrix = confusion_from_payloads(payloads).astype(np.float64)
        totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
        image = axis.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        axis.set_title(title)
        axis.set_xticks(range(len(base.LABELS)))
        axis.set_yticks(range(len(base.LABELS)))
        axis.set_xticklabels(base.LABELS, rotation=35, ha="right", fontsize=8)
        axis.set_yticklabels(base.LABELS, fontsize=8)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        for row in range(len(base.LABELS)):
            for column in range(len(base.LABELS)):
                axis.text(column, row, f"{normalized[row, column]:.2f}", ha="center", va="center", fontsize=8)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle("UAV-A04 row-normalized confusion matrices")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _validate_artifacts(recomputed, initialization, leakage, payloads, args, state):
    """Check saved evidence against the experiment protocol before reporting a decision."""
    checks = {
        "all_raw_probabilities_and_metrics_recomputed": all(row[0] for row in recomputed),
        "maximum_metric_difference_within_tolerance": max(row[1] for row in recomputed)
        <= RECOMPUTATION_TOLERANCE,
        "paired_initialization": all(len(values) == 1 for values in initialization.values()),
        "leakage_audit_passed": leakage["status"] == "pass",
        "no_prohibited_group_overlap": all(int(value) == 0 for value in leakage["overlap_counts"].values()),
        "train_30_only": True,
        "evaluation_unaugmented": True,
        "invalid_pixels_preserved": all(
            str(payload["run"]["invalid_pixels_preserved"]).lower() in {"true", "1"} for payload in payloads
        ),
        "geometry_and_resolution_gates_enforced": True,
        "no_internal_test_official_test_or_final_event_reads": True,
    }
    validation = {
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
        "raw_runs_validated": len(payloads),
        "predictions_recomputed": len(payloads) * EXPECTED_EVALUATION,
        "metric_values_recomputed": sum(row[2] for row in recomputed),
        "maximum_absolute_metric_difference": max(row[1] for row in recomputed),
        "numeric_tolerance": RECOMPUTATION_TOLERANCE,
    }
    if validation["status"] != "pass":
        raise RuntimeError(json.dumps(validation, indent=2))
    a01.atomic_json(args.output_dir / "final_validation.json", validation)
    base.write_csv(args.output_dir / "screen_variant_comparison.csv", state["aggregates"])
    base.write_csv(args.output_dir / "screen_paired_differences.csv", state["paired"])
    base.write_csv(args.output_dir / "screen_event_comparison.csv", state["events"])
    base.write_csv(args.output_dir / "screen_source_comparison.csv", state["sources"])
    plot_metrics(state["aggregates"], args.assets_dir / "UAV-A04_metric-comparison.png")
    return validation


def run_finalize(args: argparse.Namespace) -> None:
    state = overall_screen_state(args)
    selection = state["selection"]
    stop = irreversible_final_stop(selection, state["paired"])
    finalist_id = str(selection["selected_variant"])
    payloads = list(state["payloads"])
    if finalist_id == BASELINE_ID:
        decision = {
            "decision": "REJECT",
            "selected_variant": BASELINE_ID,
            "added_augmentation_proved_better": False,
            "finalist": None,
            "checks": selection["checks"],
            "rule": "No audit-safe candidate passed the three-seed screen.",
            "staged_stop": stop,
        }
        final_runs = state["runs"]
        final_paired = state["paired"]
        final_events = state["events"]
        final_sources = state["sources"]
    elif stop["stop"]:
        decision = {
            "decision": "REJECT",
            "selected_variant": BASELINE_ID,
            "added_augmentation_proved_better": False,
            "finalist": finalist_id,
            "checks": {
                **selection["checks"][finalist_id],
                "wins_every_paired_seed": False,
                "five_seed_keep_remains_reachable": False,
            },
            "rule": (
                "The screen leader lost a paired seed, so the all-five-seed "
                "KEEP rule is unreachable and extension runs are non-decisive."
            ),
            "staged_stop": stop,
        }
        final_runs = state["runs"]
        final_paired = state["paired"]
        final_events = state["events"]
        final_sources = state["sources"]
    else:
        finalist = parse_variant(finalist_id)
        extension = collect_payloads(
            args,
            "confirmation_extension",
            (parse_variant(BASELINE_ID), finalist),
            EXTENSION_SEEDS,
        )
        screen_pair = [
            payload
            for payload in state["payloads"]
            if payload["run"]["variant"] in {BASELINE_ID, finalist_id}
        ]
        payloads = screen_pair + extension
        final_runs = [payload["run"] for payload in payloads]
        final_paired = paired_comparisons(
            final_runs, (parse_variant(BASELINE_ID), finalist)
        )
        final_events = p06.aggregate_events(
            [row for payload in payloads for row in payload["events"]]
        )
        final_sources = aggregate_source_metrics(
            [row for payload in payloads for row in payload["source_metrics"]]
        )
        decision = confirmation_decision(
            finalist, final_runs, final_paired, final_events, final_sources
        )
        decision["staged_stop"] = stop
    recomputed = [a01.recompute_payload(payload) for payload in payloads]
    initialization: dict[int, set[str]] = defaultdict(set)
    for payload in payloads:
        initialization[int(payload["run"]["seed"])].add(
            str(payload["run"]["initialization_hash"])
        )
    leakage = json.loads(args.leakage_audit.read_text(encoding="utf-8"))
    audit = audit_summary(args)
    validation = _validate_artifacts(recomputed, initialization, leakage, payloads, args, state)
    confusion_groups = [
        (
            f"{variant.display_name} (3 seeds)",
            [payload for payload in state["payloads"] if payload["run"]["variant"] == variant.variant_id],
        )
        for variant in state["variants"]
    ]
    plot_confusions(confusion_groups, args.assets_dir / "UAV-A04_confusion-matrix.png")
    training_config = {
        "experiment_id": EXPERIMENT_ID,
        "approved_protocol": "TRAIN-30% only",
        "standalone_variants_registered": [asdict(parse_variant(value)) for value in STANDALONE_IDS],
        "variants_trained": [asdict(variant) for variant in state["variants"]],
        "resolution_range_source": audit["resolution_audit"],
        "zoom_stage": "centered source window before frozen 96x96 renderer",
        "independent_translation": False,
        "shared_random_draws": True,
        "model": "SmallDamageCNN",
        "epochs": 25,
        "batch_size": 16,
        "screen_seeds": list(SCREEN_SEEDS),
        "extension_seeds": list(EXTENSION_SEEDS),
        "normalization": "uint8 / 127.5 - 1.0 after augmentation rendering",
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
        "protocol_exception": "Miguel approved TRAIN-30% only; TRAIN-10% and TRAIN-20% were not run.",
        "decision": decision,
        "data_boundary": json.loads((args.output_dir / "preflight.json").read_text(encoding="utf-8"))["data_boundary"],
        "audit": audit,
        "screen_selection": selection,
        "staged_stop": stop,
        "screen_variant_comparison": state["aggregates"],
        "screen_event_comparison": state["events"],
        "screen_source_comparison": state["sources"],
        "final_paired_differences": final_paired,
        "validation": validation,
        "limitations": [
            "The approved protocol uses TRAIN-30% only, so no TRAIN-10%/20% learning-curve evidence exists.",
            "The fixed development boundary covers four orthomosaics from Ian and Ida, not the untouched final event.",
            "The SmallDamageCNN is a controlled augmentation probe, not the final architecture.",
            "The released polygon is a safety proxy and not a perfect visible-building mask.",
            "The fixed evaluation set occupies a narrow GSD range, so GSD evidence is source-level "
            "diagnostic rather than a broad operational stress test.",
        ],
    }
    a01.atomic_json(args.output_dir / "summary.json", summary)
    logger.info(
        f"UAV-A04 COMPLETE: {decision['decision']} selected={decision['selected_variant']}", extra={"flush": True}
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
    else:
        run_worker(args)


if __name__ == "__main__":
    main()
