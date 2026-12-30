#!/usr/bin/env python3

"""Run the leakage-safe UAV-P06 input-resolution experiment.

The experiment reuses the exact UAV-P04/P05 TRAIN-30% and fixed evaluation
manifest.  It never reads internal-test rows, official-Test imagery, or the
reserved final event.  Long training runs are executed as isolated child
processes so that each run has an interpretable peak-memory measurement and
can be resumed without repeating completed work.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import rasterio
import torch
from numpy.lib.format import open_memmap
from rasterio.enums import Resampling
from torch import nn

from uavdamage._logging import get_logger

logger = get_logger(__name__)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uavdamage import _platform
from uavdamage.experiments.preprocessing import run_uav_p04_classifier_experiment as base
from uavdamage.experiments.preprocessing import run_uav_p04_tiebreak_experiment as tie


EXPERIMENT_ID = "UAV-P06-INPUT-RESOLUTION"
CREATED_DATE = "2026-08-01"
FINALIZED_DATE = "2026-08-02"
DIRECTION = "fixed_development_two_to_fixed_evaluation_two"
SUBSET = "train_30pct"
EXPECTED_TRAIN = 207
EXPECTED_EVALUATION = 331
EXPECTED_TOTAL = EXPECTED_TRAIN + EXPECTED_EVALUATION
SCREEN_SEEDS = (17, 29, 43)
CONFIRMATION_SEEDS = (17, 29, 43, 59, 71)
ALLOWED_SIZES = (96, 256, 384, 512, 768, 1024)
BASELINE_ID = "size_96_pad_bilinear"
DEFAULT_SIZE_SCREEN = (
    BASELINE_ID,
    "size_256_pad_bilinear",
    "size_384_pad_bilinear",
    "size_512_pad_bilinear",
    "size_768_pad_bilinear",
)
PRIMARY_METRIC = "equal_event_macro_f1"
RELEVANT_RECALL_DROP = 0.05
METRICS_FOR_COMPARISON = (
    PRIMARY_METRIC,
    "equal_event_weighted_f1",
    "equal_event_balanced_accuracy",
    "equal_event_ordinal_mae",
    "equal_event_recall_major_damage",
    "equal_event_recall_destroyed",
    "equal_event_f1_major_damage",
    "equal_event_f1_destroyed",
    "equal_event_multiclass_brier",
    "equal_event_ece_10bin",
)
DEFAULT_MANIFEST = Path(
    "reports/preprocessing/uav_p04_tiebreak/uav_p04_tiebreak_manifest.csv"
)
DEFAULT_LEAKAGE_AUDIT = Path(
    "reports/preprocessing/uav_p04_tiebreak/leakage_audit.json"
)
DEFAULT_BASELINE_DIR = Path("reports/preprocessing/uav_p04_tiebreak")
DEFAULT_OUTPUT_DIR = Path("reports/preprocessing/uav_p06_input_resolution")
DEFAULT_VISUAL_DIR = Path("outputs/local_context/uav_p06_input_resolution")
DEFAULT_CACHE_DIR = _platform.input_cache("uav_p06_input_cache")
DEFAULT_ASSETS_DIR = Path("docs/assets/uav-preprocessing")
RECOMPUTATION_TOLERANCE = 1e-7


@dataclass(frozen=True)
class InputVariant:
    variant_id: str
    input_size: int
    geometry: str
    rgb_interpolation: str

    @property
    def display_name(self) -> str:
        geometry = "pad" if self.geometry == "pad" else "stretch"
        interpolation = (
            "bilinear" if self.rgb_interpolation == "bilinear" else "area-downsample"
        )
        return f"{self.input_size} px · {geometry} · {interpolation}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or summarize the preregistered UAV-P06 experiment."
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "preflight",
            "audit",
            "feasibility",
            "train",
            "summarize",
            "finalize",
            "worker",
        ),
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
        choices=("feasibility", "size_screen", "finalist_confirmation"),
        default="size_screen",
    )
    parser.add_argument("--variants", default=",".join(DEFAULT_SIZE_SCREEN))
    parser.add_argument("--seeds", default=",".join(map(str, SCREEN_SEEDS)))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def parse_variant(value: str) -> InputVariant:
    parts = value.split("_")
    if len(parts) != 4 or parts[0] != "size":
        raise ValueError(
            f"Invalid variant {value!r}; expected size_<pixels>_<pad|stretch>_"
            "<bilinear|area>."
        )
    size = int(parts[1])
    geometry = parts[2]
    interpolation = parts[3]
    if size not in ALLOWED_SIZES:
        raise ValueError(f"Unsupported UAV-P06 input size: {size}.")
    if geometry not in {"pad", "stretch"}:
        raise ValueError(f"Unsupported geometry: {geometry}.")
    if interpolation not in {"bilinear", "area"}:
        raise ValueError(f"Unsupported RGB interpolation: {interpolation}.")
    if geometry == "stretch" and interpolation != "bilinear":
        raise ValueError("The preregistration allows stretch only with bilinear RGB.")
    variant = InputVariant(value, size, geometry, interpolation)
    canonical = (
        f"size_{variant.input_size}_{variant.geometry}_{variant.rgb_interpolation}"
    )
    if canonical != value:
        raise ValueError(f"Variant must use canonical ID {canonical!r}.")
    return variant


def parse_variants(value: str) -> tuple[InputVariant, ...]:
    variants = tuple(
        parse_variant(item.strip()) for item in value.split(",") if item.strip()
    )
    if not variants:
        raise ValueError("At least one variant is required.")
    if len({variant.variant_id for variant in variants}) != len(variants):
        raise ValueError("Variant IDs must be unique.")
    return variants


def validate_training_configuration(
    args: argparse.Namespace,
    phase: str,
    variants: Sequence[InputVariant],
    seeds: Sequence[int],
    epochs: int,
    *,
    worker: bool = False,
) -> None:
    if any(variant.input_size == 1024 for variant in variants):
        raise ValueError(
            "1024 was removed before training because it upscales 203/207 "
            "TRAIN-30% buildings. It remains audit-only."
        )
    frozen_checks = {
        "epochs": epochs == (1 if phase == "feasibility" else 25),
        "batch_size": args.batch_size == 16,
        "learning_rate": args.learning_rate == 1e-3,
        "weight_decay": args.weight_decay == 1e-4,
        "dropout": args.dropout == 0.20,
    }
    if not all(frozen_checks.values()):
        raise ValueError(
            f"Frozen UAV-P06 training configuration changed: {frozen_checks}"
        )
    if not worker:
        expected_seeds = (
            (17,)
            if phase == "feasibility"
            else SCREEN_SEEDS
            if phase == "size_screen"
            else CONFIRMATION_SEEDS
        )
        if tuple(seeds) != expected_seeds:
            raise ValueError(
                f"{phase} requires paired seeds {expected_seeds}, found {tuple(seeds)}."
            )
    if phase == "size_screen":
        if (
            BASELINE_ID not in {variant.variant_id for variant in variants}
            and not worker
        ):
            raise ValueError("The size screen must include the 96x96 baseline.")
        invalid = [
            variant.variant_id
            for variant in variants
            if variant.geometry != "pad" or variant.rgb_interpolation != "bilinear"
        ]
        if invalid:
            raise ValueError(
                "The size screen permits only padded-bilinear variants: "
                + ", ".join(invalid)
            )
    if phase == "finalist_confirmation" and not worker:
        if BASELINE_ID not in {variant.variant_id for variant in variants}:
            raise ValueError("Final confirmation must include the 96x96 baseline.")
        if len(variants) < 2:
            raise ValueError("Final confirmation requires at least one finalist.")
    audit_path = args.output_dir / "audit_summary.json"
    if phase == "finalist_confirmation" and audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        downsampled_pct = {
            int(row["input_size"]): float(row["downsampled_pct"])
            for row in audit["geometry_summary"]
        }
        immaterial_area = [
            variant.variant_id
            for variant in variants
            if variant.rgb_interpolation == "area"
            and downsampled_pct[variant.input_size] < 20.0
        ]
        if immaterial_area:
            raise ValueError(
                "Area interpolation affects less than 20% of TRAIN-30% for: "
                + ", ".join(immaterial_area)
            )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(base.json_ready(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def required_source_paths(data_root: Path) -> dict[str, dict[str, Path]]:
    return {
        orthomosaic: {
            "imagery": tie.imagery_path(data_root, orthomosaic),
            "annotation": tie.annotation_path(data_root, orthomosaic),
        }
        for orthomosaic in tie.ALL_ORTHOMOSAICS
    }


def validate_fixed_boundary(
    manifest_path: Path, leakage_audit_path: Path
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    rows = read_csv(manifest_path)
    if len(rows) != EXPECTED_TOTAL:
        raise ValueError(f"Expected {EXPECTED_TOTAL} fixed rows, found {len(rows)}.")
    roles = Counter(row["role"] for row in rows)
    if roles != Counter({"train": EXPECTED_TRAIN, "evaluation": EXPECTED_EVALUATION}):
        raise ValueError(f"The fixed role counts changed: {dict(roles)}.")
    if any(row["official_source_split"] != "Train" for row in rows):
        raise ValueError("The fixed manifest contains a non-Train official source.")
    if {row["orthomosaic"] for row in rows} != set(tie.ALL_ORTHOMOSAICS):
        raise ValueError("The fixed manifest no longer uses the approved four sources.")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs exist in the fixed manifest.")
    if len({row["building_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate building IDs exist in the fixed manifest.")
    if any(float(row["polygon_alpha_invalid_fraction"]) > 0.50 for row in rows):
        raise ValueError("A fixed row now violates the confirmed UAV-P01 threshold.")
    train = [row for row in rows if row["role"] == "train"]
    evaluation = [row for row in rows if row["role"] == "evaluation"]
    overlap_fields = (
        "sample_id",
        "building_id",
        "orthomosaic_group",
        "flight_group",
        "sequence_group",
        "exact_duplicate_group",
        "perceptual_duplicate_group",
    )
    for field in overlap_fields:
        overlap = {row[field] for row in train} & {row[field] for row in evaluation}
        if overlap:
            raise ValueError(f"Fixed leakage overlap in {field}: {sorted(overlap)}")
    leakage = json.loads(leakage_audit_path.read_text(encoding="utf-8"))
    if leakage.get("status") != "pass":
        raise RuntimeError("The reused UAV-P04 leakage audit is not passing.")
    if any(int(value) != 0 for value in leakage.get("overlap_counts", {}).values()):
        raise RuntimeError("The reused leakage audit reports prohibited overlap.")
    for field in (
        "internal_test_rows_read",
        "internal_test_annotation_objects_read",
        "internal_test_pixel_reads",
        "final_event_reads",
    ):
        if int(leakage.get(field, 0)) != 0:
            raise RuntimeError(f"The reused leakage audit reports {field}.")
    return rows, leakage


def load_fixed_samples(
    data_root: Path, manifest_rows: Sequence[dict[str, str]]
) -> list[base.Sample]:
    requested: dict[str, set[int]] = defaultdict(set)
    for row in manifest_rows:
        requested[row["orthomosaic"]].add(int(row["record_index"]))
    annotations = {
        orthomosaic: base.selected_json_array_records(
            tie.annotation_path(data_root, orthomosaic), indices
        )
        for orthomosaic, indices in requested.items()
    }
    samples: list[base.Sample] = []
    for row in manifest_rows:
        orthomosaic = row["orthomosaic"]
        record_index = int(row["record_index"])
        record = annotations[orthomosaic][record_index]
        for field, expected in (
            ("id", row["sample_id"]),
            ("building_id", row["building_id"]),
            ("label", row["label"]),
        ):
            if str(record.get(field)) != expected:
                raise ValueError(
                    f"Manifest/annotation mismatch for {row['sample_id']}: {field}."
                )
        points = base.points_from_record(record)
        bounds = base.Bounds(
            int(row["polygon_min_x"]),
            int(row["polygon_min_y"]),
            int(row["polygon_max_x"]),
            int(row["polygon_max_y"]),
        )
        samples.append(
            base.Sample(
                sample_id=row["sample_id"],
                building_id=row["building_id"],
                record_index=record_index,
                event=row["event"],
                orthomosaic=orthomosaic,
                label=row["label"],
                class_id=int(row["class_id"]),
                legacy_split=row["role"],
                subset_names=(SUBSET,) if row["role"] == "train" else (),
                points=points,
                base_bounds=bounds,
            )
        )
    samples.sort(key=lambda sample: sample.sample_id)
    if len(samples) != EXPECTED_TOTAL:
        raise ValueError("The reconstructed fixed sample count changed.")
    return samples


def validate_inputs(
    args: argparse.Namespace,
) -> tuple[list[dict[str, str]], list[base.Sample]]:
    if args.data_root.name != base.DATASET_NAME:
        raise ValueError(f"--data-root must be the {base.DATASET_NAME} directory.")
    missing = [
        str(path)
        for paths in required_source_paths(args.data_root).values()
        for path in paths.values()
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing approved local source files: " + ", ".join(missing)
        )
    rows, _ = validate_fixed_boundary(args.manifest, args.leakage_audit)
    return rows, load_fixed_samples(args.data_root, rows)


def output_dimensions(bounds: base.Bounds, variant: InputVariant) -> tuple[int, int]:
    if variant.geometry == "stretch":
        return variant.input_size, variant.input_size
    side = max(bounds.width, bounds.height)
    width = max(1, int(round(variant.input_size * bounds.width / side)))
    height = max(1, int(round(variant.input_size * bounds.height / side)))
    return width, height


def rgb_resampling(bounds: base.Bounds, variant: InputVariant) -> Resampling:
    if variant.rgb_interpolation == "bilinear":
        return Resampling.bilinear
    width, height = output_dimensions(bounds, variant)
    return (
        Resampling.average
        if width < bounds.width or height < bounds.height
        else Resampling.bilinear
    )


def render_input(
    sample: base.Sample, variant: InputVariant, source: rasterio.io.DatasetReader,
) -> tuple[np.ndarray, dict[str, Any]]:
    bounds = sample.base_bounds
    width, height = output_dimensions(bounds, variant)
    resampling = rgb_resampling(bounds, variant)
    rgb = source.read(
        [1, 2, 3],
        window=bounds.window(),
        out_shape=(3, height, width),
        resampling=resampling,
    ).transpose(1, 2, 0)
    alpha = source.read(
        base.alpha_band_index(source),
        window=bounds.window(),
        out_shape=(height, width),
        resampling=Resampling.nearest,
    )
    rgb = np.asarray(rgb, dtype=np.uint8)
    rgb[alpha == 0] = 0
    canvas = np.zeros((variant.input_size, variant.input_size, 3), dtype=np.uint8)
    offset_x = (variant.input_size - width) // 2
    offset_y = (variant.input_size - height) // 2
    canvas[offset_y : offset_y + height, offset_x : offset_x + width] = rgb
    native_side = max(bounds.width, bounds.height)
    scale = variant.input_size / native_side
    return (
        canvas,
        {
            "sample_id": sample.sample_id,
            "role": sample.legacy_split,
            "event": sample.event,
            "orthomosaic": sample.orthomosaic,
            "label": sample.label,
            "variant": variant.variant_id,
            "input_size": variant.input_size,
            "geometry": variant.geometry,
            "rgb_interpolation": variant.rgb_interpolation,
            "effective_rgb_resampling": resampling.name,
            "native_width": bounds.width,
            "native_height": bounds.height,
            "native_area": bounds.width * bounds.height,
            "native_aspect_ratio": max(bounds.width, bounds.height)
            / min(bounds.width, bounds.height),
            "rendered_width": width,
            "rendered_height": height,
            "is_downsampled": scale < 1.0,
            "is_upsampled": scale > 1.0,
            "is_native_scale": scale == 1.0,
            "uniform_scale_factor": scale if variant.geometry == "pad" else "",
            "width_scale_factor": width / bounds.width,
            "height_scale_factor": height / bounds.height,
            "stretch_anisotropy": max(width / bounds.width, height / bounds.height)
            / min(width / bounds.width, height / bounds.height),
            "padding_fraction_canvas": 1.0
            - (width * height) / (variant.input_size * variant.input_size),
            "alpha_invalid_fraction_rendered_content": float((alpha == 0).mean()),
        },
    )


def source_fingerprint(data_root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for orthomosaic, paths in required_source_paths(data_root).items():
        result[orthomosaic] = {
            kind: {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns,}
            for kind, path in paths.items()
        }
    return result


def cache_paths(
    cache_dir: Path, variant: InputVariant, manifest_sha: str
) -> tuple[Path, Path]:
    stem = f"{variant.variant_id}__{manifest_sha[:12]}"
    return cache_dir / f"{stem}.npy", cache_dir / f"{stem}.json"


def ensure_cache(
    args: argparse.Namespace,
    samples: Sequence[base.Sample],
    variant: InputVariant,
    manifest_sha: str,
) -> tuple[np.memmap, dict[str, Any]]:
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    array_path, metadata_path = cache_paths(args.cache_dir, variant, manifest_sha)
    expected = {
        "experiment_id": EXPERIMENT_ID,
        "variant": asdict(variant),
        "manifest_sha256": manifest_sha,
        "sample_count": len(samples),
        "sample_ids_sha256": hashlib.sha256(
            "\n".join(sample.sample_id for sample in samples).encode("utf-8")
        ).hexdigest(),
        "shape": [len(samples), variant.input_size, variant.input_size, 3],
        "dtype": "uint8",
        "source_fingerprint": source_fingerprint(args.data_root),
    }
    if array_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise RuntimeError(
                    f"Stale or incompatible cache metadata for {variant.variant_id}: {key}."
                )
        cached = np.load(array_path, mmap_mode="r")
        if list(cached.shape) != expected["shape"] or str(cached.dtype) != "uint8":
            raise RuntimeError(f"Invalid cache array for {variant.variant_id}.")
        return cached, metadata

    temporary = array_path.with_suffix(".partial.npy")
    if temporary.exists():
        temporary.unlink()
    rendered = open_memmap(
        temporary, mode="w+", dtype=np.uint8, shape=tuple(expected["shape"]),
    )
    diagnostics: list[dict[str, Any]] = []
    started = time.perf_counter()
    sources = {
        orthomosaic: rasterio.open(tie.imagery_path(args.data_root, orthomosaic))
        for orthomosaic in tie.ALL_ORTHOMOSAICS
    }
    digest = hashlib.sha256()
    try:
        for index, sample in enumerate(samples):
            image, row = render_input(sample, variant, sources[sample.orthomosaic])
            rendered[index] = image
            digest.update(sample.sample_id.encode("utf-8"))
            digest.update(image.tobytes())
            diagnostics.append(row)
            if (index + 1) % 50 == 0 or index + 1 == len(samples):
                logger.info(
                    f"render {variant.variant_id}: {index + 1}/{len(samples)}",
                    extra={"flush": True},
                )
        rendered.flush()
    finally:
        for source in sources.values():
            source.close()
        del rendered
    os.replace(temporary, array_path)
    metadata = {
        **expected,
        "render_seconds": time.perf_counter() - started,
        "rendered_input_sha256": digest.hexdigest(),
        "diagnostics": diagnostics,
    }
    atomic_json(metadata_path, metadata)
    return np.load(array_path, mmap_mode="r"), metadata


def geometry_audit_rows(samples: Sequence[base.Sample]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample in samples:
        if sample.legacy_split != "train":
            continue
        for size in ALLOWED_SIZES:
            variant = parse_variant(f"size_{size}_pad_bilinear")
            width, height = output_dimensions(sample.base_bounds, variant)
            side = max(sample.base_bounds.width, sample.base_bounds.height)
            scale = size / side
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "event": sample.event,
                    "orthomosaic": sample.orthomosaic,
                    "label": sample.label,
                    "input_size": size,
                    "native_width": sample.base_bounds.width,
                    "native_height": sample.base_bounds.height,
                    "native_long_side": side,
                    "native_area": sample.base_bounds.width * sample.base_bounds.height,
                    "native_aspect_ratio": side
                    / min(sample.base_bounds.width, sample.base_bounds.height),
                    "rendered_width": width,
                    "rendered_height": height,
                    "scale_factor": scale,
                    "downsampled": scale < 1.0,
                    "upsampled": scale > 1.0,
                    "padding_fraction_canvas": 1.0 - (width * height) / (size * size),
                }
            )
    return rows


def summarize_geometry(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for size in ALLOWED_SIZES:
        selected = [row for row in rows if int(row["input_size"]) == size]
        scales = [float(row["scale_factor"]) for row in selected]
        padding = [float(row["padding_fraction_canvas"]) for row in selected]
        output.append(
            {
                "input_size": size,
                "train_samples": len(selected),
                "downsampled_count": sum(bool(row["downsampled"]) for row in selected),
                "downsampled_pct": 100
                * sum(bool(row["downsampled"]) for row in selected)
                / len(selected),
                "upsampled_count": sum(bool(row["upsampled"]) for row in selected),
                "upsampled_pct": 100
                * sum(bool(row["upsampled"]) for row in selected)
                / len(selected),
                "scale_factor_mean": statistics.fmean(scales),
                "scale_factor_median": statistics.median(scales),
                "scale_factor_min": min(scales),
                "scale_factor_max": max(scales),
                "padding_fraction_mean": statistics.fmean(padding),
                "padding_fraction_median": statistics.median(padding),
            }
        )
    return output


def select_visual_samples(samples: Sequence[base.Sample]) -> list[base.Sample]:
    train = [sample for sample in samples if sample.legacy_split == "train"]
    selected: list[base.Sample] = []
    for label in base.LABELS:
        candidates = [sample for sample in train if sample.label == label]
        candidates.sort(
            key=lambda sample: (
                sample.base_bounds.width * sample.base_bounds.height,
                sample.sample_id,
            )
        )
        selected.append(candidates[0])
        elongated = max(
            candidates,
            key=lambda sample: (
                max(sample.base_bounds.width, sample.base_bounds.height)
                / min(sample.base_bounds.width, sample.base_bounds.height),
                sample.sample_id,
            ),
        )
        if elongated.sample_id != candidates[0].sample_id:
            selected.append(elongated)
    unique = {sample.sample_id: sample for sample in selected}
    return [unique[sample_id] for sample_id in sorted(unique)]


def create_local_visual(
    path: Path, samples: Sequence[base.Sample], data_root: Path,
) -> None:
    variants = [parse_variant(f"size_{size}_pad_bilinear") for size in ALLOWED_SIZES]
    sources = {
        orthomosaic: rasterio.open(tie.imagery_path(data_root, orthomosaic))
        for orthomosaic in tie.ALL_ORTHOMOSAICS
    }
    figure, axes = plt.subplots(
        len(samples), len(variants), figsize=(3.0 * len(variants), 2.7 * len(samples))
    )
    axes = np.atleast_2d(axes)
    try:
        for row_index, sample in enumerate(samples):
            for column_index, variant in enumerate(variants):
                image, _ = render_input(sample, variant, sources[sample.orthomosaic])
                axis = axes[row_index, column_index]
                axis.imshow(image)
                axis.set_axis_off()
                if row_index == 0:
                    axis.set_title(f"{variant.input_size}×{variant.input_size}")
                if column_index == 0:
                    axis.set_ylabel(sample.label, rotation=90)
    finally:
        for source in sources.values():
            source.close()
    figure.suptitle(
        "UAV-P06 local-only comparison · same TRAIN-30% buildings", fontsize=15,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def run_audit(args: argparse.Namespace) -> None:
    manifest_rows, samples = validate_inputs(args)
    rows = geometry_audit_rows(samples)
    summary = summarize_geometry(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base.write_csv(args.output_dir / "geometry_audit.csv", rows)
    base.write_csv(args.output_dir / "geometry_summary.csv", summary)
    visual_samples = select_visual_samples(samples)
    base.write_csv(
        args.output_dir / "visual_samples.csv",
        [
            {
                "sample_id": sample.sample_id,
                "event": sample.event,
                "orthomosaic": sample.orthomosaic,
                "label": sample.label,
                "native_width": sample.base_bounds.width,
                "native_height": sample.base_bounds.height,
            }
            for sample in visual_samples
        ],
    )
    visual_path = args.local_visual_dir / "UAV-P06_visual-comparison.png"
    create_local_visual(visual_path, visual_samples, args.data_root)
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "status": "pass",
        "selection_statistics_scope": "fixed TRAIN-30% only",
        "manifest_sha256": sha256_file(args.manifest),
        "fixed_counts": {
            "train": EXPECTED_TRAIN,
            "evaluation": EXPECTED_EVALUATION,
            "internal_test_rows_read": 0,
            "official_test_sources_read": 0,
            "final_event_reads": 0,
        },
        "geometry_summary": summary,
        "visual_sample_count": len(visual_samples),
        "local_visual_path": str(visual_path),
        "manifest_rows_validated": len(manifest_rows),
    }
    atomic_json(args.output_dir / "audit_summary.json", payload)
    logger.info(f"AUDIT COMPLETE: {args.output_dir / 'audit_summary.json'}", extra={"flush": True})


def peak_rss_bytes() -> int:
    return _platform.peak_rss_bytes()


def normalized_batch(array: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.array(array, copy=True)).permute(0, 3, 1, 2).float()
    return tensor.div_(127.5).sub_(1.0)


def event_outputs(
    run_row: dict[str, Any], predictions: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    event_rows, matrix_rows = tie.event_metrics_for_run(run_row, predictions)
    ordinal_values: list[float] = []
    for event_row in event_rows:
        selected = [row for row in predictions if row["event"] == event_row["event"]]
        ordinal = statistics.fmean(
            abs(int(row["predicted_class_id"]) - int(row["true_class_id"]))
            for row in selected
        )
        event_row["ordinal_mae"] = ordinal
        ordinal_values.append(ordinal)
    run_row["equal_event_ordinal_mae"] = statistics.fmean(ordinal_values)
    return event_rows, matrix_rows


def _train_resolution_model(seed, args, labels, phase, variant, epochs, train_indices, cache):
    """Train at the selected resolution and retain the loss curve and initialization hash."""
    base.seed_everything(seed)
    model = base.SmallDamageCNN(dropout=args.dropout)
    initialization_hash = base.model_initialization_hash(model)
    weights = torch.from_numpy(base.class_weights(labels))
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    generator = np.random.default_rng(seed)
    run_id = f"{phase}__{variant.variant_id}__seed{seed}__epochs{epochs}"
    curve_rows: list[dict[str, Any]] = []
    training_started = time.perf_counter()
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        permutation = generator.permutation(len(train_indices))
        total_loss = 0.0
        correct = 0
        seen = 0
        for offset in range(0, len(permutation), args.batch_size):
            local_indices = permutation[offset : offset + args.batch_size]
            cache_indices = [train_indices[int(index)] for index in local_indices]
            images = normalized_batch(cache[cache_indices])
            batch_labels = torch.from_numpy(labels[local_indices])
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            count = len(local_indices)
            total_loss += float(loss.item()) * count
            correct += int((logits.argmax(dim=1) == batch_labels).sum().item())
            seen += count
        curve_rows.append(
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
            f"{run_id}: epoch {epoch:02d}/{epochs} "
            f"loss={curve_rows[-1]['train_loss']:.4f}",
            extra={"flush": True},
        )
    training_seconds = time.perf_counter() - training_started
    return (
        curve_rows, initialization_hash, model, run_id,
        training_seconds,
    )


def _collect_predictions(
    evaluation_samples, predicted, probabilities, run_id, phase, variant, seed,
    prediction_rows,
):
    """Pair each evaluation sample with its predicted class and probabilities for reporting."""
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
        prediction_rows.append(row)
    matrix_rows: list[dict[str, Any]] = []
    return matrix_rows


def train_once(
    args: argparse.Namespace,
    samples: Sequence[base.Sample],
    cache: np.memmap,
    cache_metadata: dict[str, Any],
    variant: InputVariant,
    seed: int,
    phase: str,
    epochs: int,
) -> dict[str, Any]:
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
        curve_rows, initialization_hash, model, run_id,
        training_seconds,
    ) = _train_resolution_model(seed, args, labels, phase, variant, epochs, train_indices, cache)

    model.eval()
    probability_batches: list[np.ndarray] = []
    inference_started = time.perf_counter()
    with torch.no_grad():
        for offset in range(0, len(evaluation_indices), args.batch_size):
            selected = evaluation_indices[offset : offset + args.batch_size]
            logits = model(normalized_batch(cache[selected]))
            probability_batches.append(torch.softmax(logits, dim=1).cpu().numpy())
    inference_seconds = time.perf_counter() - inference_started
    probabilities = np.concatenate(probability_batches, axis=0)
    predicted = probabilities.argmax(axis=1)
    metrics, matrix = base.evaluate_predictions(
        evaluation_labels, predicted, probabilities
    )
    ordinal_mae = float(np.mean(np.abs(predicted - evaluation_labels)))
    run_row: dict[str, Any] = {
        "run_id": run_id,
        "phase": phase,
        "variant": variant.variant_id,
        "variant_name": variant.display_name,
        "input_size": variant.input_size,
        "geometry": variant.geometry,
        "rgb_interpolation": variant.rgb_interpolation,
        "subset": SUBSET,
        "direction": DIRECTION,
        "train_event": "Hurricane Ian + Hurricane Ida",
        "eval_event": "Hurricane Ian + Hurricane Ida",
        "seed": seed,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "train_count": len(train_samples),
        "eval_count": len(evaluation_samples),
        "initialization_hash": initialization_hash,
        "class_weights": json.dumps(base.class_weights(labels).tolist()),
        "final_train_loss": curve_rows[-1]["train_loss"],
        "final_train_accuracy": curve_rows[-1]["train_accuracy"],
        "training_seconds": training_seconds,
        "seconds_per_epoch": training_seconds / epochs,
        "inference_seconds": inference_seconds,
        "inference_milliseconds_per_building": 1000
        * inference_seconds
        / len(evaluation_samples),
        "peak_rss_bytes": peak_rss_bytes(),
        "render_seconds": cache_metadata["render_seconds"],
        "ordinal_mae": ordinal_mae,
        **metrics,
    }
    prediction_rows: list[dict[str, Any]] = []
    matrix_rows = _collect_predictions(
        evaluation_samples, predicted, probabilities, run_id, phase, variant, seed, prediction_rows
    )
    for true_index, true_label in enumerate(base.LABELS):
        for predicted_index, predicted_label in enumerate(base.LABELS):
            matrix_rows.append(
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
    event_rows, event_matrix_rows = event_outputs(run_row, prediction_rows)
    return {
        "metadata": {
            "experiment_id": EXPERIMENT_ID,
            "created_date": CREATED_DATE,
            "phase": phase,
            "variant": asdict(variant),
            "seed": seed,
            "epochs": epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "manifest_sha256": sha256_file(args.manifest),
            "historical_baseline": False,
            "device": "cpu",
        },
        "run": run_row,
        "predictions": prediction_rows,
        "curves": curve_rows,
        "confusion": matrix_rows,
        "events": event_rows,
        "event_confusion": event_matrix_rows,
    }


def run_payload_path(
    output_dir: Path, phase: str, variant: InputVariant, seed: int, epochs: int
) -> Path:
    return (
        output_dir
        / "raw_runs"
        / f"{phase}__{variant.variant_id}__seed{seed}__epochs{epochs}.json"
    )


def validate_existing_payload(
    path: Path,
    phase: str,
    variant: InputVariant,
    seed: int,
    epochs: int,
    manifest_sha: str,
) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metadata = payload["metadata"]
    expected = {
        "experiment_id": EXPERIMENT_ID,
        "phase": phase,
        "variant": asdict(variant),
        "seed": seed,
        "epochs": epochs,
        "manifest_sha256": manifest_sha,
    }
    mismatches = {
        key: {"expected": value, "actual": metadata.get(key)}
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Existing run is incompatible: {path}: {mismatches}")


def _check_baseline_config(frozen, args):
    """Compare historical training parameters with the requested baseline and locate its render hash."""
    config_checks = {
        "input_size_96": int(frozen["input_size"]) == 96,
        "epochs_25": int(frozen["epochs"]) == 25,
        "batch_size_16": int(frozen["batch_size"]) == 16,
        "learning_rate_0p001": float(frozen["learning_rate"]) == 1e-3,
        "weight_decay_0p0001": float(frozen["weight_decay"]) == 1e-4,
        "dropout_0p20": float(frozen["dropout"]) == 0.20,
        "no_augmentation": frozen["augmentation"] == "none",
        "no_scheduler": frozen["scheduler"] == "none",
        "final_epoch_checkpoint": frozen["checkpoint_policy"]
        == "final epoch; no early stopping",
        "cpu_device": frozen["device"] == "cpu",
    }
    p05_timing_path = (
        args.baseline_dir.parent / "uav_p05_polygon_alignment/classifier_timing.csv"
    )
    p05_timing = read_csv(p05_timing_path)
    historical_render_hash = next(
        row["rendered_input_sha256"]
        for row in p05_timing
        if row["variant"] == "original_0pct" and row["operation"] == "roi_rendering"
    )
    return config_checks, historical_render_hash


def import_historical_baseline(
    args: argparse.Namespace, phase: str, seeds: Sequence[int]
) -> None:
    variant = parse_variant(BASELINE_ID)
    baseline_config = json.loads(
        (args.baseline_dir / "training_config.json").read_text(encoding="utf-8")
    )
    frozen = baseline_config["config"]
    config_checks, historical_render_hash = _check_baseline_config(frozen, args)
    manifest_sha = sha256_file(args.manifest)
    _, cache_metadata_path = cache_paths(args.cache_dir, variant, manifest_sha)
    if not cache_metadata_path.is_file():
        raise FileNotFoundError(
            "The 96x96 equivalence cache is missing. Run the feasibility stage "
            "for size_96_pad_bilinear before importing the historical baseline."
        )
    cache_metadata = json.loads(cache_metadata_path.read_text(encoding="utf-8"))
    render_hash_matches = (
        cache_metadata["rendered_input_sha256"] == historical_render_hash
    )
    equivalence = {
        "status": "pass"
        if all(config_checks.values()) and render_hash_matches
        else "blocked",
        "historical_experiment": "UAV-P04-CLASSIFIER-TIEBREAK",
        "historical_render_reference": "UAV-P05 original_0pct",
        "configuration_checks": config_checks,
        "historical_rendered_input_sha256": historical_render_hash,
        "uav_p06_rendered_input_sha256": cache_metadata["rendered_input_sha256"],
        "rendered_inputs_are_byte_identical": render_hash_matches,
        "reuse_conclusion": (
            "The existing five 96x96 runs are eligible for paired UAV-P06 reuse."
            if all(config_checks.values()) and render_hash_matches
            else "Historical baseline reuse is blocked."
        ),
    }
    atomic_json(args.output_dir / "baseline_equivalence.json", equivalence)
    if equivalence["status"] != "pass":
        raise RuntimeError(json.dumps(equivalence, indent=2))
    filenames = {
        "run": "run_metrics.csv",
        "predictions": "predictions.csv",
        "curves": "training_curves.csv",
        "confusion": "confusion_matrices.csv",
        "events": "event_metrics.csv",
        "event_confusion": "event_confusion_matrices.csv",
    }
    source_rows = {
        key: read_csv(args.baseline_dir / filename)
        for key, filename in filenames.items()
    }
    for seed in seeds:
        source_run = next(
            row
            for row in source_rows["run"]
            if row["variant"] == "margin_0" and int(row["seed"]) == seed
        )
        source_run_id = source_run["run_id"]
        run_id = f"{phase}__{variant.variant_id}__seed{seed}__epochs25"

        def converted(rows: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
            output: list[dict[str, Any]] = []
            for original in rows:
                if original.get("run_id") != source_run_id:
                    continue
                row: dict[str, Any] = dict(original)
                row["run_id"] = run_id
                row["phase"] = phase
                row["variant"] = variant.variant_id
                row["variant_name"] = variant.display_name
                row["input_size"] = variant.input_size
                row["geometry"] = variant.geometry
                row["rgb_interpolation"] = variant.rgb_interpolation
                row["epochs"] = 25
                row["batch_size"] = 16
                row["historical_source_run_id"] = source_run_id
                output.append(row)
            return output

        run_rows = converted([source_run])
        run_rows[0]["training_seconds"] = run_rows[0].get("duration_seconds", "")
        run_rows[0]["seconds_per_epoch"] = float(run_rows[0]["duration_seconds"]) / 25
        run_rows[0]["inference_seconds"] = ""
        run_rows[0]["inference_milliseconds_per_building"] = ""
        run_rows[0]["peak_rss_bytes"] = ""
        run_rows[0]["render_seconds"] = ""
        prediction_rows = converted(source_rows["predictions"])
        run_rows[0]["ordinal_mae"] = statistics.fmean(
            abs(int(row["predicted_class_id"]) - int(row["true_class_id"]))
            for row in prediction_rows
        )
        event_rows = converted(source_rows["events"])
        ordinal_events = []
        for event_row in event_rows:
            selected = [
                row for row in prediction_rows if row["event"] == event_row["event"]
            ]
            value = statistics.fmean(
                abs(int(row["predicted_class_id"]) - int(row["true_class_id"]))
                for row in selected
            )
            event_row["ordinal_mae"] = value
            ordinal_events.append(value)
        run_rows[0]["equal_event_ordinal_mae"] = statistics.fmean(ordinal_events)
        payload = {
            "metadata": {
                "experiment_id": EXPERIMENT_ID,
                "created_date": CREATED_DATE,
                "phase": phase,
                "variant": asdict(variant),
                "seed": seed,
                "epochs": 25,
                "batch_size": 16,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
                "dropout": 0.20,
                "manifest_sha256": manifest_sha,
                "historical_baseline": True,
                "historical_source_experiment": "UAV-P04-CLASSIFIER-TIEBREAK",
                "baseline_equivalence_status": equivalence["status"],
                "device": "cpu",
            },
            "run": run_rows[0],
            "predictions": prediction_rows,
            "curves": converted(source_rows["curves"]),
            "confusion": converted(source_rows["confusion"]),
            "events": event_rows,
            "event_confusion": converted(source_rows["event_confusion"]),
        }
        path = run_payload_path(args.output_dir, phase, variant, seed, 25)
        atomic_json(path, payload)


def worker_command(
    args: argparse.Namespace, phase: str, variant: InputVariant, seed: int, epochs: int,
) -> list[str]:
    return [
        sys.executable,
        "-m", "uavdamage.experiments.preprocessing.run_uav_p06_input_resolution_experiment",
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
        "--phase",
        phase,
        "--variants",
        variant.variant_id,
        "--seeds",
        str(seed),
        "--epochs",
        str(epochs),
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
    if len(variants) != 1 or len(seeds) != 1:
        raise ValueError("Worker stage requires exactly one variant and one seed.")
    validate_training_configuration(
        args, args.phase, variants, seeds, args.epochs, worker=True,
    )
    _, samples = validate_inputs(args)
    variant = variants[0]
    manifest_sha = sha256_file(args.manifest)
    cache, cache_metadata = ensure_cache(args, samples, variant, manifest_sha)
    payload = train_once(
        args,
        samples,
        cache,
        cache_metadata,
        variant,
        seeds[0],
        args.phase,
        args.epochs,
    )
    path = run_payload_path(args.output_dir, args.phase, variant, seeds[0], args.epochs)
    atomic_json(path, payload)
    logger.info(f"RUN COMPLETE: {path}", extra={"flush": True})


def collect_payloads(
    args: argparse.Namespace,
    phase: str,
    variants: Sequence[InputVariant],
    seeds: Sequence[int],
    epochs: int,
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    manifest_sha = sha256_file(args.manifest)
    missing: list[str] = []
    for variant in variants:
        run_epochs = (
            25
            if variant.variant_id == BASELINE_ID and phase != "feasibility"
            else epochs
        )
        for seed in seeds:
            path = run_payload_path(args.output_dir, phase, variant, seed, run_epochs)
            if not path.is_file():
                missing.append(str(path))
                continue
            validate_existing_payload(
                path, phase, variant, seed, run_epochs, manifest_sha
            )
            payloads.append(json.loads(path.read_text(encoding="utf-8")))
    if missing:
        raise FileNotFoundError(
            "Missing required completed runs: " + ", ".join(missing)
        )
    return payloads


def aggregate_runs(
    run_rows: Sequence[dict[str, Any]], variants: Sequence[InputVariant]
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
            "input_size": variant.input_size,
            "geometry": variant.geometry,
            "rgb_interpolation": variant.rgb_interpolation,
            "seed_count": len(rows),
            "train_count": int(rows[0]["train_count"]),
            "evaluation_count": int(rows[0]["eval_count"]),
        }
        for metric in METRICS_FOR_COMPARISON:
            summary = base.summarize_values([float(row[metric]) for row in rows])
            for statistic, value in summary.items():
                if statistic != "seed_count":
                    result[f"{metric}_{statistic}"] = value
        for field in (
            "seconds_per_epoch",
            "inference_milliseconds_per_building",
            "peak_rss_bytes",
        ):
            values = [
                float(row[field]) for row in rows if row.get(field) not in (None, "")
            ]
            if values:
                result[f"{field}_mean"] = statistics.fmean(values)
                result[f"{field}_max"] = max(values)
            else:
                result[f"{field}_mean"] = ""
                result[f"{field}_max"] = ""
        output.append(result)
    return output


def paired_comparisons(
    run_rows: Sequence[dict[str, Any]], variants: Sequence[InputVariant]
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


def aggregate_events(event_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in event_rows:
        grouped[(str(row["variant"]), str(row["event"]))].append(row)
    output: list[dict[str, Any]] = []
    for (variant, event), rows in sorted(grouped.items()):
        output.append(
            {
                "variant": variant,
                "event": event,
                "seed_count": len(rows),
                "evaluation_count": int(rows[0]["evaluation_count"]),
                "macro_f1_mean": statistics.fmean(
                    float(row["macro_f1"]) for row in rows
                ),
                "macro_f1_std": statistics.stdev(float(row["macro_f1"]) for row in rows)
                if len(rows) > 1
                else 0.0,
                "recall_major_damage_mean": statistics.fmean(
                    float(row["recall_major_damage"]) for row in rows
                ),
                "recall_destroyed_mean": statistics.fmean(
                    float(row["recall_destroyed"]) for row in rows
                ),
                "ordinal_mae_mean": statistics.fmean(
                    float(row["ordinal_mae"]) for row in rows
                ),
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


def select_screen_finalists(
    variants: Sequence[InputVariant], paired_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    eligible: list[tuple[InputVariant, float]] = []
    checks: dict[str, Any] = {}
    for variant in variants:
        if variant.variant_id == BASELINE_ID:
            continue
        primary = paired_row(paired_rows, variant.variant_id, PRIMARY_METRIC)
        major = paired_row(
            paired_rows, variant.variant_id, "equal_event_recall_major_damage"
        )
        destroyed = paired_row(
            paired_rows, variant.variant_id, "equal_event_recall_destroyed"
        )
        variant_checks = {
            "positive_mean_macro_f1_difference": float(primary["mean"]) > 0,
            "major_recall_drop_within_5_points": float(major["mean"])
            >= -RELEVANT_RECALL_DROP,
            "destroyed_recall_drop_within_5_points": float(destroyed["mean"])
            >= -RELEVANT_RECALL_DROP,
        }
        checks[variant.variant_id] = variant_checks
        if all(variant_checks.values()):
            eligible.append((variant, float(primary["mean"])))
    eligible.sort(key=lambda item: (-item[1], item[0].input_size))
    promoted = [variant.variant_id for variant, _ in eligible[:2]]
    return {
        "decision": "CONTINUE" if promoted else "STOP_AND_RETAIN_96",
        "promoted_variants": promoted,
        "promotion_limit": 2,
        "checks": checks,
        "rule": (
            "Promote at most two larger sizes with a positive three-seed mean "
            "paired macro-F1 difference and no >0.05 mean recall drop for major "
            "or destroyed. Rank by paired macro-F1 difference, then smaller size."
        ),
    }


def select_confirmed_result(
    variants: Sequence[InputVariant],
    run_rows: Sequence[dict[str, Any]],
    paired_rows: Sequence[dict[str, Any]],
    event_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    lookup = {(str(row["variant"]), int(row["seed"])): row for row in run_rows}
    seeds = sorted({int(row["seed"]) for row in run_rows})
    event_lookup = {(str(row["variant"]), str(row["event"])): row for row in event_rows}
    passing: list[InputVariant] = []
    checks: dict[str, Any] = {}
    for variant in variants:
        if variant.variant_id == BASELINE_ID:
            continue
        primary = paired_row(paired_rows, variant.variant_id, PRIMARY_METRIC)
        major = paired_row(
            paired_rows, variant.variant_id, "equal_event_recall_major_damage"
        )
        destroyed = paired_row(
            paired_rows, variant.variant_id, "equal_event_recall_destroyed"
        )
        variant_checks = {
            "positive_paired_95pct_ci": float(primary["ci95_low"]) > 0,
            "wins_both_events": all(
                float(event_lookup[(variant.variant_id, event)]["macro_f1_mean"])
                > float(event_lookup[(BASELINE_ID, event)]["macro_f1_mean"])
                for event in (base.EVENT_IAN, base.EVENT_IDA)
            ),
            "wins_every_paired_seed": all(
                float(lookup[(variant.variant_id, seed)][PRIMARY_METRIC])
                > float(lookup[(BASELINE_ID, seed)][PRIMARY_METRIC])
                for seed in seeds
            ),
            "major_recall_drop_within_5_points": float(major["mean"])
            >= -RELEVANT_RECALL_DROP,
            "destroyed_recall_drop_within_5_points": float(destroyed["mean"])
            >= -RELEVANT_RECALL_DROP,
        }
        checks[variant.variant_id] = variant_checks
        if all(variant_checks.values()):
            passing.append(variant)
    passing.sort(key=lambda variant: variant.input_size)
    selected = passing[0].variant_id if passing else BASELINE_ID
    return {
        "decision": "KEEP",
        "selected_variant": selected,
        "added_configuration_proved_better": bool(passing),
        "passing_variants": [variant.variant_id for variant in passing],
        "checks": checks,
        "rule": (
            "An added configuration must have a positive paired 95% CI, win "
            "both events and every paired seed, and keep major/destroyed recall "
            "drops within 0.05. Choose the smallest passing configuration."
        ),
    }


def persist_phase_tables(
    args: argparse.Namespace,
    phase: str,
    payloads: Sequence[dict[str, Any]],
    variants: Sequence[InputVariant],
    seeds: Sequence[int],
) -> dict[str, Any]:
    run_rows = [payload["run"] for payload in payloads]
    prediction_rows = [row for payload in payloads for row in payload["predictions"]]
    curve_rows = [row for payload in payloads for row in payload["curves"]]
    matrix_rows = [row for payload in payloads for row in payload["confusion"]]
    event_rows_raw = [row for payload in payloads for row in payload["events"]]
    event_matrix_rows = [
        row for payload in payloads for row in payload["event_confusion"]
    ]
    aggregates = aggregate_runs(run_rows, variants)
    paired = (
        paired_comparisons(run_rows, variants)
        if BASELINE_ID in {variant.variant_id for variant in variants}
        and len(variants) > 1
        else []
    )
    events = aggregate_events(event_rows_raw)
    initialization_hashes: dict[int, set[str]] = defaultdict(set)
    for row in run_rows:
        initialization_hashes[int(row["seed"])].add(str(row["initialization_hash"]))
    checks = {
        "complete_grid": len(run_rows) == len(variants) * len(seeds),
        "all_runs_train_30pct": all(row["subset"] == SUBSET for row in run_rows),
        "fixed_train_count": all(
            int(row["train_count"]) == EXPECTED_TRAIN for row in run_rows
        ),
        "fixed_evaluation_count": all(
            int(row["eval_count"]) == EXPECTED_EVALUATION for row in run_rows
        ),
        "same_initialization_within_each_paired_seed": all(
            len(values) == 1 for values in initialization_hashes.values()
        ),
        "prediction_count_per_run": len(prediction_rows)
        == len(run_rows) * EXPECTED_EVALUATION,
        "curve_count_matches_epochs": all(
            sum(row["run_id"] == run["run_id"] for row in curve_rows)
            == int(run["epochs"])
            for run in run_rows
        ),
        "confusion_cells_per_run": len(matrix_rows)
        == len(run_rows) * len(base.LABELS) ** 2,
        "event_rows_per_run": len(event_rows_raw) == len(run_rows) * 2,
        "event_confusion_cells_per_run": len(event_matrix_rows)
        == len(run_rows) * 2 * len(base.LABELS) ** 2,
    }
    if phase == "size_screen":
        selection = select_screen_finalists(variants, paired)
    elif phase == "finalist_confirmation" and len(seeds) == 5:
        selection = select_confirmed_result(variants, run_rows, paired, events)
    else:
        selection = {
            "decision": "NO_SCIENTIFIC_SELECTION_FROM_FEASIBILITY",
            "rule": "One-epoch feasibility results measure operation only.",
        }
    prefix = phase
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base.write_csv(args.output_dir / f"{prefix}_run_metrics.csv", run_rows)
    base.write_csv(args.output_dir / f"{prefix}_variant_comparison.csv", aggregates)
    if paired:
        base.write_csv(args.output_dir / f"{prefix}_paired_differences.csv", paired)
    base.write_csv(args.output_dir / f"{prefix}_event_comparison.csv", events)
    base.write_csv(args.output_dir / f"{prefix}_confusion_matrices.csv", matrix_rows)
    validation = {
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
        "counts": {
            "runs": len(run_rows),
            "predictions": len(prediction_rows),
            "training_curve_rows": len(curve_rows),
            "confusion_cells": len(matrix_rows),
            "event_rows": len(event_rows_raw),
            "event_confusion_cells": len(event_matrix_rows),
        },
    }
    if validation["status"] != "pass":
        raise RuntimeError(json.dumps(validation, indent=2))
    handoff = {
        "experiment_id": EXPERIMENT_ID,
        "created_date": CREATED_DATE,
        "phase": phase,
        "status": "ready_for_codex_review",
        "manifest_sha256": sha256_file(args.manifest),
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
    path = args.output_dir / f"handoff_{phase}.json"
    atomic_json(path, handoff)
    logger.info(f"HANDOFF READY: {path.resolve()}", extra={"flush": True})
    return handoff


def run_orchestrator(args: argparse.Namespace) -> None:
    validate_inputs(args)
    variants = parse_variants(args.variants)
    seeds = base.parse_seeds(args.seeds)
    if args.stage == "feasibility":
        phase = "feasibility"
        seeds = (17,)
        epochs = 1
    else:
        phase = args.phase
        epochs = args.epochs
    validate_training_configuration(args, phase, variants, seeds, epochs)
    if (
        args.stage == "train"
        and phase == "size_screen"
        and BASELINE_ID in {variant.variant_id for variant in variants}
    ):
        import_historical_baseline(args, phase, seeds)
    if (
        args.stage == "train"
        and phase == "finalist_confirmation"
        and BASELINE_ID in {variant.variant_id for variant in variants}
    ):
        import_historical_baseline(args, phase, seeds)
    atomic_json(
        args.output_dir / f"handoff_{phase}.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "phase": phase,
            "status": "in_progress",
            "variants": [asdict(variant) for variant in variants],
            "seeds": list(seeds),
            "epochs": epochs,
            "resume_instruction": "Rerun the identical command with --resume.",
        },
    )
    manifest_sha = sha256_file(args.manifest)
    for variant in variants:
        if variant.variant_id == BASELINE_ID and phase != "feasibility":
            continue
        for seed in seeds:
            path = run_payload_path(args.output_dir, phase, variant, seed, epochs)
            if path.is_file():
                validate_existing_payload(
                    path, phase, variant, seed, epochs, manifest_sha
                )
                if args.resume:
                    logger.info(f"SKIP completed run: {path.name}", extra={"flush": True})
                    continue
                raise FileExistsError(
                    f"Completed run already exists: {path}. Use --resume."
                )
            logger.info(
                f"START {phase} {variant.variant_id} seed={seed} epochs={epochs}",
                extra={"flush": True},
            )
            subprocess.run(
                worker_command(args, phase, variant, seed, epochs), check=True
            )
    payloads = collect_payloads(args, phase, variants, seeds, epochs)
    persist_phase_tables(args, phase, payloads, variants, seeds)


def run_summarize(args: argparse.Namespace) -> None:
    validate_inputs(args)
    variants = parse_variants(args.variants)
    seeds = base.parse_seeds(args.seeds)
    validate_training_configuration(args, args.phase, variants, seeds, args.epochs)
    if args.phase == "size_screen" and BASELINE_ID in {
        variant.variant_id for variant in variants
    }:
        import_historical_baseline(args, args.phase, seeds)
    if args.phase == "finalist_confirmation" and BASELINE_ID in {
        variant.variant_id for variant in variants
    }:
        import_historical_baseline(args, args.phase, seeds)
    payloads = collect_payloads(args, args.phase, variants, seeds, args.epochs)
    persist_phase_tables(args, args.phase, payloads, variants, seeds)


def _stored_confusion(
    rows: Sequence[dict[str, Any]], *, event: str | None = None
) -> np.ndarray:
    selected = [row for row in rows if event is None or row.get("event") == event]
    counts = {
        (str(row["true_label"]), str(row["predicted_label"])): int(row["count"])
        for row in selected
    }
    return np.asarray(
        [
            [counts[(true_label, predicted_label)] for predicted_label in base.LABELS]
            for true_label in base.LABELS
        ],
        dtype=np.int64,
    )


def _verify_prediction_metrics(predictions, checks, compare_metric, run, payload):
    """Recompute scores from saved predictions and update the caller's checks in place."""
    labels = np.asarray(
        [int(row["true_class_id"]) for row in predictions], dtype=np.int64
    )
    predicted = np.asarray(
        [int(row["predicted_class_id"]) for row in predictions], dtype=np.int64
    )
    probabilities = np.asarray(
        [
            [
                float(row[f"probability_{label.replace(' ', '_')}"])
                for label in base.LABELS
            ]
            for row in predictions
        ],
        dtype=np.float64,
    )
    checks["probabilities_are_finite_and_normalized"] &= bool(
        np.isfinite(probabilities).all()
        and (probabilities >= 0).all()
        and (probabilities <= 1).all()
        and np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    )
    checks["predicted_class_matches_probability_argmax"] &= bool(
        np.array_equal(predicted, probabilities.argmax(axis=1))
    )

    recomputed, matrix = base.evaluate_predictions(labels, predicted, probabilities)
    recomputed["ordinal_mae"] = float(np.mean(np.abs(predicted - labels)))
    for metric, value in recomputed.items():
        try:
            compare_metric(run[metric], value)
        except (KeyError, TypeError, ValueError):
            checks["overall_metrics_recomputed"] = False
    checks["confusion_matrices_recomputed"] &= bool(
        np.array_equal(matrix, _stored_confusion(payload["confusion"]))
    )

    recomputed_events: list[dict[str, Any]] = []
    for event in (base.EVENT_IAN, base.EVENT_IDA):
        event_mask = np.asarray(
            [row["event"] == event for row in predictions], dtype=bool
        )
        event_metrics, event_matrix = base.evaluate_predictions(
            labels[event_mask], predicted[event_mask], probabilities[event_mask]
        )
        event_metrics["ordinal_mae"] = float(
            np.mean(np.abs(predicted[event_mask] - labels[event_mask]))
        )
        stored_event = next(
            row for row in payload["events"] if row["event"] == event
        )
        for metric, value in event_metrics.items():
            try:
                compare_metric(stored_event[metric], value)
            except (KeyError, TypeError, ValueError):
                checks["event_metrics_recomputed"] = False
        checks["event_confusion_matrices_recomputed"] &= bool(
            np.array_equal(
                event_matrix,
                _stored_confusion(payload["event_confusion"], event=event),
            )
        )
        recomputed_events.append(event_metrics)
    return recomputed_events


def validate_screen_predictions(
    payloads: Sequence[dict[str, Any]],
    variants: Sequence[InputVariant],
    seeds: Sequence[int],
    manifest_sha: str,
) -> dict[str, Any]:
    """Recompute the completed screen from raw per-building predictions."""

    expected_grid = {
        (variant.variant_id, int(seed)) for variant in variants for seed in seeds
    }
    actual_grid = {
        (
            str(payload["metadata"]["variant"]["variant_id"]),
            int(payload["metadata"]["seed"]),
        )
        for payload in payloads
    }
    run_ids = [str(payload["run"]["run_id"]) for payload in payloads]
    initialization_hashes: dict[int, set[str]] = defaultdict(set)
    reference_truth: dict[str, tuple[int, str, str, str]] | None = None
    maximum_absolute_error = 0.0
    metric_values_recomputed = 0
    checks = {
        "complete_expected_grid": actual_grid == expected_grid,
        "unique_run_ids": len(run_ids) == len(set(run_ids)),
        "metadata_matches_frozen_protocol": True,
        "fixed_payload_shape": True,
        "same_evaluation_rows_and_truth_across_runs": True,
        "probabilities_are_finite_and_normalized": True,
        "predicted_class_matches_probability_argmax": True,
        "overall_metrics_recomputed": True,
        "event_metrics_recomputed": True,
        "confusion_matrices_recomputed": True,
        "event_confusion_matrices_recomputed": True,
        "same_initialization_within_each_paired_seed": True,
    }

    def compare_metric(stored: Any, computed: Any) -> None:
        nonlocal maximum_absolute_error, metric_values_recomputed
        metric_values_recomputed += 1
        if isinstance(computed, (bool, np.bool_)):
            normalized = (
                stored.lower() == "true" if isinstance(stored, str) else bool(stored)
            )
            if normalized != bool(computed):
                raise ValueError("Boolean metric mismatch during recomputation.")
        elif isinstance(computed, (int, np.integer)):
            if int(stored) != int(computed):
                raise ValueError("Integer metric mismatch during recomputation.")
        else:
            maximum_absolute_error = max(
                maximum_absolute_error, abs(float(stored) - float(computed))
            )

    for payload in payloads:
        metadata = payload["metadata"]
        run = payload["run"]
        predictions = payload["predictions"]
        initialization_hashes[int(metadata["seed"])].add(
            str(run["initialization_hash"])
        )
        checks["metadata_matches_frozen_protocol"] &= all(
            (
                metadata["experiment_id"] == EXPERIMENT_ID,
                metadata["phase"] == "size_screen",
                metadata["manifest_sha256"] == manifest_sha,
                int(metadata["epochs"]) == 25,
                int(metadata["batch_size"]) == 16,
                float(metadata["learning_rate"]) == 1e-3,
                float(metadata["weight_decay"]) == 1e-4,
                float(metadata["dropout"]) == 0.20,
                run["subset"] == SUBSET,
                int(run["train_count"]) == EXPECTED_TRAIN,
                int(run["eval_count"]) == EXPECTED_EVALUATION,
            )
        )
        checks["fixed_payload_shape"] &= all(
            (
                len(predictions) == EXPECTED_EVALUATION,
                len(payload["curves"]) == 25,
                len(payload["confusion"]) == len(base.LABELS) ** 2,
                len(payload["events"]) == 2,
                len(payload["event_confusion"]) == 2 * len(base.LABELS) ** 2,
            )
        )
        truth = {
            str(row["sample_id"]): (
                int(row["true_class_id"]),
                str(row["event"]),
                str(row["building_id"]),
                str(row["orthomosaic"]),
            )
            for row in predictions
        }
        if reference_truth is None:
            reference_truth = truth
        else:
            checks["same_evaluation_rows_and_truth_across_runs"] &= (
                truth == reference_truth
            )

        recomputed_events = _verify_prediction_metrics(predictions, checks, compare_metric, run, payload)

        equal_event_metrics = (
            "macro_f1",
            "weighted_f1",
            "balanced_accuracy",
            "multiclass_brier",
            "ece_10bin",
            "ordinal_mae",
        )
        for metric in equal_event_metrics:
            expected = statistics.fmean(
                float(event[metric]) for event in recomputed_events
            )
            maximum_absolute_error = max(
                maximum_absolute_error,
                abs(float(run[f"equal_event_{metric}"]) - expected),
            )
        for label in base.LABELS:
            label_key = label.replace(" ", "_")
            for metric in ("precision", "recall", "f1"):
                key = f"{metric}_{label_key}"
                expected = statistics.fmean(
                    float(event[key]) for event in recomputed_events
                )
                maximum_absolute_error = max(
                    maximum_absolute_error,
                    abs(float(run[f"equal_event_{key}"]) - expected),
                )

    checks["same_initialization_within_each_paired_seed"] = all(
        len(values) == 1 for values in initialization_hashes.values()
    ) and set(initialization_hashes) == set(seeds)
    checks["metrics_within_numeric_tolerance"] = (
        maximum_absolute_error <= RECOMPUTATION_TOLERANCE
    )
    status = "pass" if all(checks.values()) else "blocked"
    return {
        "status": status,
        "checks": checks,
        "counts": {
            "raw_runs": len(payloads),
            "predictions": sum(len(payload["predictions"]) for payload in payloads),
            "metric_values_recomputed": metric_values_recomputed,
        },
        "maximum_absolute_metric_difference": maximum_absolute_error,
        "numeric_tolerance": RECOMPUTATION_TOLERANCE,
    }


def final_screen_decision(handoff: dict[str, Any]) -> dict[str, Any]:
    selection = handoff["selection"]
    if selection["decision"] != "STOP_AND_RETAIN_96" or selection["promoted_variants"]:
        raise ValueError(
            "The size screen did not satisfy the preregistered stop condition."
        )
    return {
        "decision": "KEEP",
        "selected_variant": BASELINE_ID,
        "selected_configuration": {
            "input_size": 96,
            "geometry": "preserve aspect ratio with symmetric black square padding",
            "rgb_interpolation": "bilinear",
            "alpha_and_categorical_mask_interpolation": "nearest-neighbor",
        },
        "rejected_as_replacements": [
            variant["variant_id"]
            for variant in handoff["variants"]
            if variant["variant_id"] != BASELINE_ID
        ],
        "not_trained": {
            "size_1024_pad_bilinear": (
                "Excluded before training because it would upscale 203/207 "
                "TRAIN-30% buildings; this is not evidence of worse accuracy."
            ),
            "area_and_stretch_controls": (
                "Not run because the preregistered finalist gate did not promote "
                "any larger size."
            ),
        },
        "reason": (
            "No larger padded-bilinear input had a positive three-seed mean "
            "paired equal-event macro-F1 difference, and every larger input "
            "reduced mean major-damage recall by more than 0.05."
        ),
        "additional_training_required": False,
    }


def plot_screen_metrics(
    aggregates: Sequence[dict[str, Any]], output_path: Path
) -> None:
    rows = sorted(aggregates, key=lambda row: int(row["input_size"]))
    labels = [str(row["input_size"]) for row in rows]
    x = np.arange(len(rows))
    colors = ["#143D59"] + ["#4F86C6"] * (len(rows) - 1)
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    panels = (
        ("equal_event_macro_f1", "Equal-event macro F1", (0.0, 0.55)),
        (
            "equal_event_balanced_accuracy",
            "Equal-event balanced accuracy",
            (0.0, 0.55),
        ),
    )
    for axis, (metric, title, limits) in zip(axes[:2], panels):
        means = [float(row[f"{metric}_mean"]) for row in rows]
        errors = [float(row[f"{metric}_std"]) for row in rows]
        axis.bar(x, means, yerr=errors, capsize=4, color=colors)
        axis.set_title(title)
        axis.set_ylim(*limits)
        axis.set_xticks(x, labels)
        axis.set_xlabel("Input size (px)")
        axis.grid(axis="y", alpha=0.25)

    width = 0.36
    major = [float(row["equal_event_recall_major_damage_mean"]) for row in rows]
    destroyed = [float(row["equal_event_recall_destroyed_mean"]) for row in rows]
    axes[2].bar(x - width / 2, major, width, label="Major damage", color="#D17A22")
    axes[2].bar(x + width / 2, destroyed, width, label="Destroyed", color="#7A5195")
    axes[2].axhline(
        major[0] - RELEVANT_RECALL_DROP,
        color="#D17A22",
        linestyle="--",
        linewidth=1,
        label="96 major − 0.05",
    )
    axes[2].set_title("Minority-class recall")
    axes[2].set_ylim(0.0, 0.7)
    axes[2].set_xticks(x, labels)
    axes[2].set_xlabel("Input size (px)")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)
    figure.suptitle("UAV-P06 TRAIN-30% size screen (mean ± SD, 3 paired seeds)")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_screen_confusions(
    payloads: Sequence[dict[str, Any]], output_path: Path
) -> None:
    grouped: dict[str, np.ndarray] = defaultdict(
        lambda: np.zeros((len(base.LABELS), len(base.LABELS)), dtype=np.int64)
    )
    for payload in payloads:
        grouped[str(payload["run"]["variant"])] += _stored_confusion(
            payload["confusion"]
        )
    variants = sorted(grouped, key=lambda value: parse_variant(value).input_size)
    figure, axes = plt.subplots(
        1, len(variants), figsize=(18, 4.1), sharex=True, sharey=True
    )
    image = None
    short_labels = ("No", "Minor", "Major", "Destroyed")
    for axis, variant_id in zip(axes, variants):
        matrix = grouped[variant_id].astype(np.float64)
        matrix /= matrix.sum(axis=1, keepdims=True)
        image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="Blues")
        size = parse_variant(variant_id).input_size
        axis.set_title(f"{size}×{size}" + (" · KEEP" if size == 96 else ""))
        axis.set_xticks(range(len(short_labels)), short_labels, rotation=45, ha="right")
        axis.set_yticks(range(len(short_labels)), short_labels)
        axis.set_xlabel("Predicted")
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                value = matrix[row_index, column_index]
                axis.text(
                    column_index,
                    row_index,
                    f"{value:.0%}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if value > 0.55 else "black",
                )
    axes[0].set_ylabel("True class")
    figure.suptitle("UAV-P06 row-normalized confusion matrices (3 seeds combined)")
    figure.subplots_adjust(left=0.055, right=0.91, bottom=0.23, top=0.79, wspace=0.26)
    if image is not None:
        color_axis = figure.add_axes((0.93, 0.22, 0.012, 0.56))
        figure.colorbar(image, cax=color_axis)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_finalize(args: argparse.Namespace) -> None:
    if args.phase != "size_screen":
        raise ValueError("UAV-P06 finalization requires --phase size_screen.")
    variants = parse_variants(args.variants)
    seeds = base.parse_seeds(args.seeds)
    validate_training_configuration(args, args.phase, variants, seeds, args.epochs)
    payloads = collect_payloads(args, args.phase, variants, seeds, args.epochs)
    handoff_path = args.output_dir / "handoff_size_screen.json"
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    validation = validate_screen_predictions(
        payloads, variants, seeds, sha256_file(args.manifest)
    )
    run_rows = [payload["run"] for payload in payloads]
    event_rows = [row for payload in payloads for row in payload["events"]]
    recomputed_aggregates = aggregate_runs(run_rows, variants)
    recomputed_paired = paired_comparisons(run_rows, variants)
    recomputed_events = aggregate_events(event_rows)
    leakage = json.loads(args.leakage_audit.read_text(encoding="utf-8"))
    boundary = handoff["data_boundary"]
    additional_checks = {
        "handoff_artifact_validation_passed": handoff["artifact_validation"]["status"]
        == "pass",
        "aggregate_table_reproduced": recomputed_aggregates
        == handoff["variant_comparison"],
        "paired_table_reproduced": recomputed_paired == handoff["paired_differences"],
        "event_table_reproduced": recomputed_events == handoff["event_comparison"],
        "selection_rule_reproduced": select_screen_finalists(
            variants, recomputed_paired
        )
        == handoff["selection"],
        "leakage_audit_passed": leakage["status"] == "pass",
        "all_group_overlap_counts_zero": all(
            int(value) == 0 for value in leakage["overlap_counts"].values()
        ),
        "no_internal_test_or_final_event_reads": all(
            int(boundary[key]) == 0
            for key in (
                "internal_test_rows_read",
                "official_test_sources_read",
                "final_event_reads",
            )
        ),
    }
    validation["checks"].update(additional_checks)
    validation["status"] = "pass" if all(validation["checks"].values()) else "blocked"
    validation["manifest_sha256"] = sha256_file(args.manifest)
    validation["validated_date"] = FINALIZED_DATE
    atomic_json(args.output_dir / "final_validation.json", validation)
    if validation["status"] != "pass":
        raise RuntimeError(json.dumps(validation, indent=2))

    decision = final_screen_decision(handoff)
    paired_by_variant = {
        variant.variant_id: {
            row["metric"]: row
            for row in recomputed_paired
            if row["left_variant"] == variant.variant_id
        }
        for variant in variants
        if variant.variant_id != BASELINE_ID
    }
    results = []
    for row in recomputed_aggregates:
        variant_id = str(row["variant"])
        paired = paired_by_variant.get(variant_id, {})
        results.append(
            {
                "variant": variant_id,
                "input_size": int(row["input_size"]),
                "seed_count": int(row["seed_count"]),
                "equal_event_macro_f1_mean": row["equal_event_macro_f1_mean"],
                "equal_event_macro_f1_std": row["equal_event_macro_f1_std"],
                "equal_event_balanced_accuracy_mean": row[
                    "equal_event_balanced_accuracy_mean"
                ],
                "equal_event_recall_major_damage_mean": row[
                    "equal_event_recall_major_damage_mean"
                ],
                "equal_event_recall_destroyed_mean": row[
                    "equal_event_recall_destroyed_mean"
                ],
                "equal_event_ordinal_mae_mean": row["equal_event_ordinal_mae_mean"],
                "paired_macro_f1_difference": (
                    paired.get(PRIMARY_METRIC, {}).get("mean")
                ),
                "paired_macro_f1_ci95": (
                    [
                        paired[PRIMARY_METRIC]["ci95_low"],
                        paired[PRIMARY_METRIC]["ci95_high"],
                    ]
                    if PRIMARY_METRIC in paired
                    else None
                ),
                "paired_major_recall_difference": paired.get(
                    "equal_event_recall_major_damage", {}
                ).get("mean"),
                "paired_destroyed_recall_difference": paired.get(
                    "equal_event_recall_destroyed", {}
                ).get("mean"),
            }
        )
    event_winners = {
        event: max(
            (row for row in recomputed_events if row["event"] == event),
            key=lambda row: float(row["macro_f1_mean"]),
        )["variant"]
        for event in (base.EVENT_IAN, base.EVENT_IDA)
    }
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "status": "complete",
        "finalized_date": FINALIZED_DATE,
        "decision": decision,
        "data_boundary": handoff["data_boundary"],
        "manifest_sha256": handoff["manifest_sha256"],
        "screen_results": results,
        "event_winners": event_winners,
        "validation": validation,
        "limitations": [
            "The approved protocol uses TRAIN-30% only, so no 10%/20% learning-curve evidence exists for UAV-P06.",
            "The screen uses three paired seeds because no candidate reached the finalist gate.",
            "The fixed evaluation set contains four orthomosaics from two events and is not the untouched final event.",
            "The SmallDamageCNN reference is a controlled preprocessing probe, not the final architecture.",
            "The result selects among 96, 256, 384, 512, and 768 padded-bilinear inputs; it does not "
            "prove that every untested size or interpolation is inferior.",
        ],
        "confidence_assessment": {
            "rating": "ready_for_internal_scientific_use",
            "reason": (
                "Raw predictions, metrics, confusion matrices, paired seeds, "
                "data boundary, and the preregistered decision were independently "
                "reproduced. Scope limitations remain explicit."
            ),
        },
    }
    atomic_json(args.output_dir / "summary.json", summary)
    plot_screen_metrics(
        recomputed_aggregates, args.assets_dir / "UAV-P06_metric-comparison.png",
    )
    plot_screen_confusions(
        payloads, args.assets_dir / "UAV-P06_confusion-matrix.png",
    )
    logger.info(
        f"UAV-P06 COMPLETE: KEEP 96x96; summary={args.output_dir / 'summary.json'}",
        extra={"flush": True},
    )


def run_preflight(args: argparse.Namespace) -> None:
    rows, samples = validate_inputs(args)
    variants = parse_variants(args.variants)
    free_bytes = shutil.disk_usage(args.cache_dir.parent).free
    estimated_cache = sum(
        EXPECTED_TOTAL * variant.input_size * variant.input_size * 3
        for variant in variants
    )
    payload = {
        "status": "pass" if free_bytes > estimated_cache * 1.25 else "blocked",
        "python": sys.version,
        "torch": torch.__version__,
        "rasterio": rasterio.__version__,
        "device": "cpu",
        "train_count": sum(sample.legacy_split == "train" for sample in samples),
        "evaluation_count": sum(
            sample.legacy_split == "evaluation" for sample in samples
        ),
        "manifest_rows": len(rows),
        "variants": [variant.variant_id for variant in variants],
        "estimated_cache_bytes": estimated_cache,
        "free_cache_filesystem_bytes": free_bytes,
        "cache_headroom_factor": free_bytes / estimated_cache,
    }
    atomic_json(args.output_dir / "preflight.json", payload)
    logger.info(json.dumps(payload, indent=2), extra={"flush": True})
    if payload["status"] != "pass":
        raise RuntimeError(
            "Insufficient cache-disk headroom for the requested variants."
        )


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be positive.")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    if args.stage == "preflight":
        run_preflight(args)
    elif args.stage == "audit":
        run_audit(args)
    elif args.stage in {"feasibility", "train"}:
        run_orchestrator(args)
    elif args.stage == "summarize":
        run_summarize(args)
    elif args.stage == "finalize":
        run_finalize(args)
    elif args.stage == "worker":
        run_worker(args)
    else:  # pragma: no cover - argparse prevents this branch.
        raise ValueError(args.stage)


if __name__ == "__main__":
    main()
