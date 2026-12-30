#!/usr/bin/env python3

"""Run the leakage-safe UAV-A01 geometric-augmentation experiment.

The approved protocol uses only the fixed TRAIN-30% subset and the existing
cross-orthomosaic evaluation set. Augmentation is generated in memory for
training samples only. Evaluation images, internal-test rows, official-Test
sources, and the reserved final event are never augmented or read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
import torch
from PIL import Image, ImageDraw
from torch import nn

from uavdamage._logging import get_logger

logger = get_logger(__name__)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uavdamage import _platform
from uavdamage.experiments.preprocessing import run_uav_p04_classifier_experiment as base
from uavdamage.experiments.preprocessing import run_uav_p04_tiebreak_experiment as tie  # noqa: F401 - keep the original module import and its initialization.
from uavdamage.experiments.preprocessing import run_uav_p06_input_resolution_experiment as p06


EXPERIMENT_ID = "UAV-A01-GEOMETRIC-AUGMENTATION"
CREATED_DATE = "2026-08-02"
SUBSET = "train_30pct"
DIRECTION = p06.DIRECTION
EXPECTED_TRAIN = p06.EXPECTED_TRAIN
EXPECTED_EVALUATION = p06.EXPECTED_EVALUATION
SCREEN_SEEDS = (17, 29, 43)
EXTENSION_SEEDS = (59, 71)
CONFIRMATION_SEEDS = SCREEN_SEEDS + EXTENSION_SEEDS
BASELINE_ID = "none"
EXACT_VARIANT_IDS = (BASELINE_ID, "hflip", "hvflips", "d4")
PRIMARY_METRIC = p06.PRIMARY_METRIC
RELEVANT_RECALL_DROP = 0.05
CONTINUOUS_BUILDING_RETENTION = 0.99
CONTINUOUS_SAMPLE_PASS_RATE = 0.95
RECOMPUTATION_TOLERANCE = 1e-7
METRICS_FOR_COMPARISON = p06.METRICS_FOR_COMPARISON + (
    "evaluation_accuracy",
    "train_evaluation_accuracy_gap",
)

DEFAULT_MANIFEST = p06.DEFAULT_MANIFEST
DEFAULT_LEAKAGE_AUDIT = p06.DEFAULT_LEAKAGE_AUDIT
DEFAULT_BASELINE_DIR = p06.DEFAULT_BASELINE_DIR
DEFAULT_OUTPUT_DIR = Path("reports/preprocessing/uav_a01_geometric_augmentation")
DEFAULT_VISUAL_DIR = Path("outputs/local_context/uav_a01_geometric_augmentation")
DEFAULT_CACHE_DIR = _platform.input_cache("uav_a01_input_cache")
DEFAULT_ASSETS_DIR = Path("docs/assets/uav-preprocessing")


@dataclass(frozen=True)
class AugmentationVariant:
    variant_id: str
    exact_mode: str
    continuous_degrees: int

    @property
    def display_name(self) -> str:
        names = {
            "none": "None",
            "hflip": "Horizontal flip",
            "hvflips": "Horizontal + vertical flips",
            "d4": "Flips + right-angle rotations",
        }
        if self.continuous_degrees:
            return (
                f"{names[self.exact_mode]} + continuous " f"±{self.continuous_degrees}°"
            )
        return names[self.exact_mode]

    @property
    def theoretical_exact_changed_fraction(self) -> float:
        return {"none": 0.0, "hflip": 0.5, "hvflips": 0.75, "d4": 0.875,}[
            self.exact_mode
        ]


def parse_variant(value: str) -> AugmentationVariant:
    if value in EXACT_VARIANT_IDS:
        return AugmentationVariant(value, value, 0)
    if value.startswith("rot15_from_"):
        exact = value.removeprefix("rot15_from_")
        degrees = 15
    elif value.startswith("rot40_from_"):
        exact = value.removeprefix("rot40_from_")
        degrees = 40
    else:
        raise ValueError(f"Unsupported UAV-A01 variant: {value!r}.")
    if exact not in EXACT_VARIANT_IDS:
        raise ValueError(f"Unsupported exact base for {value!r}: {exact!r}.")
    return AugmentationVariant(value, exact, degrees)


def parse_variants(value: str) -> tuple[AugmentationVariant, ...]:
    variants = tuple(
        parse_variant(item.strip()) for item in value.split(",") if item.strip()
    )
    if not variants:
        raise ValueError("At least one UAV-A01 variant is required.")
    if len({variant.variant_id for variant in variants}) != len(variants):
        raise ValueError("UAV-A01 variant IDs must be unique.")
    return variants


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or summarize the preregistered UAV-A01 experiment."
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
        choices=("screen_exact", "screen_continuous", "confirmation_extension"),
        default="screen_exact",
    )
    parser.add_argument("--variants", default=",".join(EXACT_VARIANT_IDS))
    parser.add_argument("--seeds", default=",".join(map(str, SCREEN_SEEDS)))
    parser.add_argument("--finalist", default="")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(base.json_ready(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    return p06.sha256_file(path)


def validate_configuration(
    args: argparse.Namespace,
    phase: str,
    variants: Sequence[AugmentationVariant],
    seeds: Sequence[int],
    *,
    worker: bool = False,
) -> None:
    checks = {
        "epochs_25": args.epochs == 25,
        "batch_size_16": args.batch_size == 16,
        "learning_rate_0p001": args.learning_rate == 1e-3,
        "weight_decay_0p0001": args.weight_decay == 1e-4,
        "dropout_0p20": args.dropout == 0.20,
    }
    if not all(checks.values()):
        raise ValueError(f"Frozen UAV-A01 configuration changed: {checks}")
    if not worker:
        required = SCREEN_SEEDS if phase.startswith("screen_") else EXTENSION_SEEDS
        if tuple(seeds) != required:
            raise ValueError(f"{phase} requires paired seeds {required}.")
    if worker:
        if len(variants) != 1 or variants[0].variant_id == BASELINE_ID:
            raise ValueError("A worker requires one non-baseline variant.")
        if variants[0].continuous_degrees:
            handoff = json.loads(
                (args.output_dir / "handoff_screen_exact.json").read_text(
                    encoding="utf-8"
                )
            )
            if handoff["selection"]["selected_exact_base"] != variants[0].exact_mode:
                raise ValueError("Continuous worker uses the wrong exact base.")
            audit = json.loads(
                (args.output_dir / "audit_summary.json").read_text(encoding="utf-8")
            )
            gate = audit["continuous_rotation_gates"][
                str(variants[0].continuous_degrees)
            ]
            if gate["decision"] != "PASS_TO_CLASSIFIER":
                raise ValueError(
                    "Continuous worker candidate failed its geometric gate."
                )
        return
    if (
        phase == "screen_exact"
        and tuple(variant.variant_id for variant in variants) != EXACT_VARIANT_IDS
    ):
        raise ValueError(
            f"screen_exact requires variants in this order: {EXACT_VARIANT_IDS}."
        )
    if phase == "screen_continuous":
        continuous = [variant for variant in variants if variant.continuous_degrees]
        if not continuous or BASELINE_ID not in {
            variant.variant_id for variant in variants
        }:
            raise ValueError("screen_continuous requires baseline and candidates.")
        exact_bases = {variant.exact_mode for variant in continuous}
        if len(exact_bases) != 1:
            raise ValueError("Continuous candidates must share one exact base.")
        handoff_path = args.output_dir / "handoff_screen_exact.json"
        if not handoff_path.is_file():
            raise FileNotFoundError("Complete screen_exact before continuous training.")
        handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        if handoff["selection"]["selected_exact_base"] not in exact_bases:
            raise ValueError(
                "Continuous candidates do not use the selected exact base."
            )
        audit = json.loads(
            (args.output_dir / "audit_summary.json").read_text(encoding="utf-8")
        )
        for variant in continuous:
            gate = audit["continuous_rotation_gates"][str(variant.continuous_degrees)]
            if gate["decision"] != "PASS_TO_CLASSIFIER":
                raise ValueError(
                    f"{variant.variant_id} failed its geometric gate and cannot train."
                )
    if phase == "confirmation_extension":
        nonbaseline = [
            variant for variant in variants if variant.variant_id != BASELINE_ID
        ]
        if len(variants) != 2 or len(nonbaseline) != 1:
            raise ValueError(
                "Confirmation extension requires baseline plus one finalist."
            )


def deterministic_rng(
    variant_id: str, seed: int, epoch: int, sample_id: str
) -> np.random.Generator:
    digest = hashlib.sha256(
        f"{EXPERIMENT_ID}|{variant_id}|{seed}|{epoch}|{sample_id}".encode("utf-8")
    ).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def apply_exact_state(image: np.ndarray, mode: str, state: int) -> np.ndarray:
    if mode == "none":
        if state != 0:
            raise ValueError("The none transform accepts only state 0.")
        result = image
    elif mode == "hflip":
        if state not in (0, 1):
            raise ValueError("Horizontal flip state must be 0 or 1.")
        result = np.flip(image, axis=1) if state else image
    elif mode == "hvflips":
        if state not in range(4):
            raise ValueError("H/V flip state must be in [0, 3].")
        result = image
        if state & 1:
            result = np.flip(result, axis=1)
        if state & 2:
            result = np.flip(result, axis=0)
    elif mode == "d4":
        if state not in range(8):
            raise ValueError("D4 state must be in [0, 7].")
        result = np.rot90(image, k=state % 4)
        if state >= 4:
            result = np.flip(result, axis=1)
    else:
        raise ValueError(f"Unknown exact transform mode: {mode}.")
    return np.ascontiguousarray(result)


def draw_exact_state(mode: str, rng: np.random.Generator) -> int:
    return {
        "none": 0,
        "hflip": int(rng.integers(0, 2)),
        "hvflips": int(rng.integers(0, 4)),
        "d4": int(rng.integers(0, 8)),
    }[mode]


def rotate_continuous(
    image: np.ndarray, angle: float, *, nearest: bool = False,
) -> np.ndarray:
    pil = Image.fromarray(np.ascontiguousarray(image))
    resampling_namespace = getattr(Image, "Resampling", Image)
    resampling = (
        resampling_namespace.NEAREST if nearest else resampling_namespace.BILINEAR
    )
    fill: int | tuple[int, int, int] = 0 if image.ndim == 2 else (0, 0, 0)
    rotated = pil.rotate(angle, resample=resampling, expand=False, fillcolor=fill,)
    return np.asarray(rotated, dtype=image.dtype)


def augment_image(
    image: np.ndarray,
    variant: AugmentationVariant,
    seed: int,
    epoch: int,
    sample_id: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    if image.shape != (96, 96, 3) or image.dtype != np.uint8:
        raise ValueError("UAV-A01 expects a 96x96 uint8 RGB image.")
    rng = deterministic_rng(variant.variant_id, seed, epoch, sample_id)
    exact_state = draw_exact_state(variant.exact_mode, rng)
    result = apply_exact_state(image, variant.exact_mode, exact_state)
    continuous_applied = False
    angle = 0.0
    if variant.continuous_degrees and float(rng.random()) < 0.5:
        angle = float(
            rng.uniform(-variant.continuous_degrees, variant.continuous_degrees)
        )
        result = rotate_continuous(result, angle)
        continuous_applied = True
    return (
        np.ascontiguousarray(result),
        {
            "exact_state": exact_state,
            "exact_changed": exact_state != 0,
            "continuous_applied": continuous_applied,
            "continuous_angle": angle,
        },
    )


def baseline_variant() -> p06.InputVariant:
    return p06.parse_variant(p06.BASELINE_ID)


def ensure_baseline_cache(
    args: argparse.Namespace, samples: Sequence[base.Sample]
) -> tuple[np.memmap, dict[str, Any]]:
    return p06.ensure_cache(
        args, samples, baseline_variant(), sha256_file(args.manifest)
    )


def baseline_equivalence(
    args: argparse.Namespace, cache_metadata: dict[str, Any],
) -> dict[str, Any]:
    config = json.loads(
        (args.baseline_dir / "training_config.json").read_text(encoding="utf-8")
    )["config"]
    checks = {
        "input_size_96": int(config["input_size"]) == 96,
        "epochs_25": int(config["epochs"]) == 25,
        "batch_size_16": int(config["batch_size"]) == 16,
        "learning_rate_0p001": float(config["learning_rate"]) == 1e-3,
        "weight_decay_0p0001": float(config["weight_decay"]) == 1e-4,
        "dropout_0p20": float(config["dropout"]) == 0.20,
        "no_augmentation": config["augmentation"] == "none",
        "no_scheduler": config["scheduler"] == "none",
        "final_epoch_checkpoint": config["checkpoint_policy"]
        == "final epoch; no early stopping",
        "cpu_device": config["device"] == "cpu",
    }
    timing = p06.read_csv(
        args.baseline_dir.parent / "uav_p05_polygon_alignment/classifier_timing.csv"
    )
    historical_hash = next(
        row["rendered_input_sha256"]
        for row in timing
        if row["variant"] == "original_0pct" and row["operation"] == "roi_rendering"
    )
    render_matches = cache_metadata["rendered_input_sha256"] == historical_hash
    payload = {
        "status": "pass" if all(checks.values()) and render_matches else "blocked",
        "historical_experiment": "UAV-P04-CLASSIFIER-TIEBREAK",
        "configuration_checks": checks,
        "historical_rendered_input_sha256": historical_hash,
        "uav_a01_rendered_input_sha256": cache_metadata["rendered_input_sha256"],
        "rendered_inputs_are_byte_identical": render_matches,
        "reuse_conclusion": (
            "Five historical no-augmentation runs are eligible for paired reuse."
            if all(checks.values()) and render_matches
            else "Historical baseline reuse is blocked."
        ),
    }
    atomic_json(args.output_dir / "baseline_equivalence.json", payload)
    if payload["status"] != "pass":
        raise RuntimeError(json.dumps(payload, indent=2))
    return payload


def polygon_orientation_degrees(sample: base.Sample) -> float:
    points = np.asarray(sample.points, dtype=np.float64)
    centered = points - points.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered
    values, vectors = np.linalg.eigh(covariance)
    vector = vectors[:, int(np.argmax(values))]
    return float(np.degrees(np.arctan2(vector[1], vector[0])) % 180.0)


def building_mask(sample: base.Sample) -> np.ndarray:
    variant = baseline_variant()
    width, height = p06.output_dimensions(sample.base_bounds, variant)
    offset_x = (96 - width) // 2
    offset_y = (96 - height) // 2
    x_denominator = max(1, sample.base_bounds.width - 1)
    y_denominator = max(1, sample.base_bounds.height - 1)
    points = [
        (
            offset_x
            + (x - sample.base_bounds.min_x) * max(0, width - 1) / x_denominator,
            offset_y
            + (y - sample.base_bounds.min_y) * max(0, height - 1) / y_denominator,
        )
        for x, y in sample.points
    ]
    image = Image.new("L", (96, 96), color=0)
    ImageDraw.Draw(image).polygon(points, fill=1)
    return np.asarray(image, dtype=np.uint8)


def retention_at_angle(mask: np.ndarray, angle: float) -> float:
    original = int(mask.sum())
    if original == 0:
        raise ValueError("A building mask unexpectedly contains zero pixels.")
    rotated = rotate_continuous(mask, angle, nearest=True)
    return min(1.0, float(rotated.sum()) / original)


def orientation_summary(samples: Sequence[base.Sample]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for sample in samples:
        if sample.legacy_split != "train":
            continue
        angle = polygon_orientation_degrees(sample)
        groups[("all", "all")].append(angle)
        groups[("event", sample.event)].append(angle)
        groups[("class", sample.label)].append(angle)
        groups[("orthomosaic", sample.orthomosaic)].append(angle)
    for (group_type, group_value), angles in sorted(groups.items()):
        bins = np.histogram(angles, bins=np.arange(0, 181, 15))[0]
        probabilities = bins[bins > 0] / len(angles)
        entropy = float(-(probabilities * np.log2(probabilities)).sum())
        maximum_entropy = float(np.log2(12))
        rows.append(
            {
                "group_type": group_type,
                "group_value": group_value,
                "sample_count": len(angles),
                "dominant_15deg_bin_count": int(bins.max()),
                "dominant_15deg_bin_fraction": float(bins.max() / len(angles)),
                "orientation_entropy_bits": entropy,
                "normalized_orientation_entropy": entropy / maximum_entropy,
            }
        )
    return rows


def continuous_audit(
    samples: Sequence[base.Sample], degrees: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    angles = (-degrees, -degrees / 2, degrees / 2, degrees)
    rows: list[dict[str, Any]] = []
    for sample in samples:
        if sample.legacy_split != "train":
            continue
        mask = building_mask(sample)
        retentions = [retention_at_angle(mask, angle) for angle in angles]
        rows.append(
            {
                "sample_id": sample.sample_id,
                "event": sample.event,
                "orthomosaic": sample.orthomosaic,
                "label": sample.label,
                "degrees": degrees,
                "minimum_building_area_retention": min(retentions),
                "passes_99pct_retention": min(retentions)
                >= CONTINUOUS_BUILDING_RETENTION,
            }
        )
    passing = sum(bool(row["passes_99pct_retention"]) for row in rows)
    pass_rate = passing / len(rows)
    class_rates = {
        label: statistics.fmean(
            float(row["passes_99pct_retention"])
            for row in rows
            if row["label"] == label
        )
        for label in base.LABELS
    }
    summary = {
        "degrees": degrees,
        "train_samples": len(rows),
        "passing_samples": passing,
        "sample_pass_rate": pass_rate,
        "required_building_area_retention": CONTINUOUS_BUILDING_RETENTION,
        "required_sample_pass_rate": CONTINUOUS_SAMPLE_PASS_RATE,
        "minimum_observed_retention": min(
            float(row["minimum_building_area_retention"]) for row in rows
        ),
        "median_minimum_retention": statistics.median(
            float(row["minimum_building_area_retention"]) for row in rows
        ),
        "class_pass_rates": class_rates,
        "decision": (
            "PASS_TO_CLASSIFIER"
            if pass_rate >= CONTINUOUS_SAMPLE_PASS_RATE
            else "REJECT_GEOMETRIC_ARTIFACT"
        ),
    }
    return rows, summary


def visual_transform(image: np.ndarray, name: str) -> np.ndarray:
    if name == "Original":
        return image
    if name == "H flip":
        return apply_exact_state(image, "hflip", 1)
    if name == "V flip":
        return apply_exact_state(image, "hvflips", 2)
    if name == "90°":
        return apply_exact_state(image, "d4", 1)
    if name == "270° + flip":
        return apply_exact_state(image, "d4", 7)
    return rotate_continuous(image, float(name.removesuffix("°")))


def create_local_visual(
    args: argparse.Namespace, samples: Sequence[base.Sample], cache: np.memmap,
) -> Path:
    names = (
        "Original",
        "H flip",
        "V flip",
        "90°",
        "270° + flip",
        "15°",
        "-15°",
        "40°",
        "-40°",
    )
    sample_index = {sample.sample_id: index for index, sample in enumerate(samples)}
    selected = p06.select_visual_samples(samples)
    figure, axes = plt.subplots(
        len(selected), len(names), figsize=(2.15 * len(names), 2.05 * len(selected))
    )
    axes = np.atleast_2d(axes)
    for row_index, sample in enumerate(selected):
        original = np.asarray(cache[sample_index[sample.sample_id]])
        for column_index, name in enumerate(names):
            axis = axes[row_index, column_index]
            axis.imshow(visual_transform(original, name))
            axis.set_axis_off()
            if row_index == 0:
                axis.set_title(name, fontsize=9)
            if column_index == 0:
                axis.set_ylabel(sample.label, fontsize=8)
    figure.suptitle("UAV-A01 local-only geometric augmentation audit", fontsize=14)
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    path = args.local_visual_dir / "UAV-A01_visual-comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def run_preflight(args: argparse.Namespace) -> None:
    rows, samples = p06.validate_inputs(args)
    cache, metadata = ensure_baseline_cache(args, samples)
    equivalence = baseline_equivalence(args, metadata)
    leakage = json.loads(args.leakage_audit.read_text(encoding="utf-8"))
    checks = {
        "fixed_manifest_rows": len(rows) == EXPECTED_TRAIN + EXPECTED_EVALUATION,
        "train_30_only": sum(sample.legacy_split == "train" for sample in samples)
        == EXPECTED_TRAIN,
        "fixed_evaluation": sum(
            sample.legacy_split == "evaluation" for sample in samples
        )
        == EXPECTED_EVALUATION,
        "leakage_audit_passed": leakage["status"] == "pass",
        "historical_baseline_equivalent": equivalence["status"] == "pass",
        "cache_shape": list(cache.shape) == [538, 96, 96, 3],
    }
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
        "manifest_sha256": sha256_file(args.manifest),
        "data_boundary": {
            "train_subset": "TRAIN-30% only",
            "train_count": EXPECTED_TRAIN,
            "evaluation_count": EXPECTED_EVALUATION,
            "internal_test_rows_read": 0,
            "official_test_sources_read": 0,
            "final_event_reads": 0,
        },
    }
    atomic_json(args.output_dir / "preflight.json", payload)
    logger.info(json.dumps(payload, indent=2), extra={"flush": True})
    if payload["status"] != "pass":
        raise RuntimeError("UAV-A01 preflight is blocked.")


def run_audit(args: argparse.Namespace) -> None:
    _, samples = p06.validate_inputs(args)
    cache, _ = ensure_baseline_cache(args, samples)
    orientation = orientation_summary(samples)
    rows_15, summary_15 = continuous_audit(samples, 15)
    rows_40, summary_40 = continuous_audit(samples, 40)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base.write_csv(args.output_dir / "orientation_audit.csv", orientation)
    base.write_csv(
        args.output_dir / "continuous_rotation_geometry_audit.csv", rows_15 + rows_40
    )
    visual_path = create_local_visual(args, samples, cache)
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "status": "pass",
        "selection_statistics_scope": "fixed TRAIN-30% only",
        "exact_transform_schedule": {
            variant.variant_id: {
                "theoretical_changed_fraction_per_epoch": variant.theoretical_exact_changed_fraction,
                "interpolation": False,
            }
            for variant in map(parse_variant, EXACT_VARIANT_IDS)
        },
        "continuous_probability_when_eligible": 0.5,
        "continuous_rotation_gates": {"15": summary_15, "40": summary_40},
        "orientation_summary": orientation,
        "visual_sample_count": len(p06.select_visual_samples(samples)),
        "local_visual_path": str(visual_path),
        "source_imagery_version_controlled": False,
    }
    atomic_json(args.output_dir / "audit_summary.json", payload)
    logger.info(json.dumps(payload["continuous_rotation_gates"], indent=2), extra={"flush": True})


def run_payload_path(
    output_dir: Path, phase: str, variant: AugmentationVariant, seed: int,
) -> Path:
    return output_dir / "raw_runs" / f"{phase}__{variant.variant_id}__seed{seed}.json"


def converted_rows(
    rows: Sequence[dict[str, str]],
    source_run_id: str,
    run_id: str,
    phase: str,
    variant: AugmentationVariant,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for original in rows:
        if original.get("run_id") != source_run_id:
            continue
        row: dict[str, Any] = dict(original)
        row["run_id"] = run_id
        row["phase"] = phase
        row["variant"] = variant.variant_id
        row["variant_name"] = variant.display_name
        row["exact_mode"] = variant.exact_mode
        row["continuous_degrees"] = variant.continuous_degrees
        row["epochs"] = 25
        row["batch_size"] = 16
        row["historical_source_run_id"] = source_run_id
        output.append(row)
    return output


def import_historical_baseline(
    args: argparse.Namespace, phase: str, seeds: Sequence[int]
) -> None:
    equivalence = json.loads(
        (args.output_dir / "baseline_equivalence.json").read_text(encoding="utf-8")
    )
    if equivalence["status"] != "pass":
        raise RuntimeError("Historical baseline equivalence is not passing.")
    variant = parse_variant(BASELINE_ID)
    filenames = {
        "run": "run_metrics.csv",
        "predictions": "predictions.csv",
        "curves": "training_curves.csv",
        "confusion": "confusion_matrices.csv",
        "events": "event_metrics.csv",
        "event_confusion": "event_confusion_matrices.csv",
    }
    source_rows = {
        key: p06.read_csv(args.baseline_dir / filename)
        for key, filename in filenames.items()
    }
    for seed in seeds:
        source_run = next(
            row
            for row in source_rows["run"]
            if row["variant"] == "margin_0" and int(row["seed"]) == seed
        )
        source_run_id = source_run["run_id"]
        run_id = f"{phase}__{BASELINE_ID}__seed{seed}"
        predictions = converted_rows(
            source_rows["predictions"], source_run_id, run_id, phase, variant
        )
        runs = converted_rows([source_run], source_run_id, run_id, phase, variant)
        evaluation_accuracy = statistics.fmean(
            1.0 if str(row["correct"]).strip().lower() in {"1", "true"} else 0.0
            for row in predictions
        )
        runs[0]["evaluation_accuracy"] = evaluation_accuracy
        runs[0]["train_evaluation_accuracy_gap"] = (
            float(runs[0]["final_train_accuracy"]) - evaluation_accuracy
        )
        runs[0]["augmentation_changed_fraction"] = 0.0
        runs[0]["continuous_applied_fraction"] = 0.0
        runs[0]["training_seconds"] = runs[0].get("duration_seconds", "")
        runs[0]["seconds_per_epoch"] = float(runs[0]["duration_seconds"]) / 25
        events = converted_rows(
            source_rows["events"], source_run_id, run_id, phase, variant
        )
        ordinal_events: list[float] = []
        for event_row in events:
            selected = [
                row for row in predictions if row["event"] == event_row["event"]
            ]
            value = statistics.fmean(
                abs(int(row["predicted_class_id"]) - int(row["true_class_id"]))
                for row in selected
            )
            event_row["ordinal_mae"] = value
            ordinal_events.append(value)
        runs[0]["ordinal_mae"] = statistics.fmean(
            abs(int(row["predicted_class_id"]) - int(row["true_class_id"]))
            for row in predictions
        )
        runs[0]["equal_event_ordinal_mae"] = statistics.fmean(ordinal_events)
        payload = {
            "metadata": {
                "experiment_id": EXPERIMENT_ID,
                "phase": phase,
                "variant": asdict(variant),
                "seed": seed,
                "manifest_sha256": sha256_file(args.manifest),
                "historical_baseline": True,
                "historical_source_experiment": "UAV-P04-CLASSIFIER-TIEBREAK",
            },
            "run": runs[0],
            "predictions": predictions,
            "curves": converted_rows(
                source_rows["curves"], source_run_id, run_id, phase, variant
            ),
            "confusion": converted_rows(
                source_rows["confusion"], source_run_id, run_id, phase, variant
            ),
            "events": events,
            "event_confusion": converted_rows(
                source_rows["event_confusion"], source_run_id, run_id, phase, variant
            ),
        }
        atomic_json(run_payload_path(args.output_dir, phase, variant, seed), payload)


def normalized_batch(array: np.ndarray) -> torch.Tensor:
    return p06.normalized_batch(array)


def _train_geometric_model(seed, args, labels, phase, variant, train_indices, train_samples, cache):
    """Train one seeded variant and count the geometric transforms applied during training."""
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
    transform_counts: Counter[str] = Counter()
    started = time.perf_counter()
    model.train()
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        permutation = order_rng.permutation(len(train_indices))
        total_loss = 0.0
        correct = 0
        seen = 0
        for offset in range(0, len(permutation), args.batch_size):
            local_indices = permutation[offset : offset + args.batch_size]
            images: list[np.ndarray] = []
            for local_index in local_indices:
                sample = train_samples[int(local_index)]
                cache_index = train_indices[int(local_index)]
                transformed, trace = augment_image(
                    np.asarray(cache[cache_index]),
                    variant,
                    seed,
                    epoch,
                    sample.sample_id,
                )
                images.append(transformed)
                transform_counts["appearances"] += 1
                transform_counts["exact_changed"] += int(trace["exact_changed"])
                transform_counts["continuous_applied"] += int(
                    trace["continuous_applied"]
                )
            batch_images = normalized_batch(np.stack(images))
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
    training_seconds = time.perf_counter() - started
    return (
        curves, initialization_hash, model, run_id,
        training_seconds, transform_counts,
    )


def train_once(
    args: argparse.Namespace,
    samples: Sequence[base.Sample],
    cache: np.memmap,
    variant: AugmentationVariant,
    seed: int,
    phase: str,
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
        curves, initialization_hash, model, run_id,
        training_seconds, transform_counts,
    ) = _train_geometric_model(seed, args, labels, phase, variant, train_indices, train_samples, cache)

    model.eval()
    probability_batches: list[np.ndarray] = []
    with torch.no_grad():
        for offset in range(0, len(evaluation_indices), args.batch_size):
            selected = evaluation_indices[offset : offset + args.batch_size]
            logits = model(normalized_batch(cache[selected]))
            probability_batches.append(torch.softmax(logits, dim=1).cpu().numpy())
    probabilities = np.concatenate(probability_batches, axis=0)
    predicted = probabilities.argmax(axis=1)
    metrics, matrix = base.evaluate_predictions(
        evaluation_labels, predicted, probabilities
    )
    evaluation_accuracy = float(np.mean(predicted == evaluation_labels))
    run_row: dict[str, Any] = {
        "run_id": run_id,
        "phase": phase,
        "variant": variant.variant_id,
        "variant_name": variant.display_name,
        "exact_mode": variant.exact_mode,
        "continuous_degrees": variant.continuous_degrees,
        "subset": SUBSET,
        "direction": DIRECTION,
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
        "augmentation_appearances": transform_counts["appearances"],
        "augmentation_changed_fraction": transform_counts["exact_changed"]
        / transform_counts["appearances"],
        "continuous_applied_fraction": transform_counts["continuous_applied"]
        / transform_counts["appearances"],
        "training_seconds": training_seconds,
        "seconds_per_epoch": training_seconds / args.epochs,
        "ordinal_mae": float(np.mean(np.abs(predicted - evaluation_labels))),
        **metrics,
    }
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
            "phase": phase,
            "variant": asdict(variant),
            "seed": seed,
            "manifest_sha256": sha256_file(args.manifest),
            "historical_baseline": False,
        },
        "run": run_row,
        "predictions": predictions,
        "curves": curves,
        "confusion": confusion,
        "events": events,
        "event_confusion": event_confusion,
    }


def validate_existing_payload(
    path: Path, phase: str, variant: AugmentationVariant, seed: int, manifest_sha: str,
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


def worker_command(
    args: argparse.Namespace, phase: str, variant: AugmentationVariant, seed: int,
) -> list[str]:
    return [
        sys.executable,
        "-m", "uavdamage.experiments.preprocessing.run_uav_a01_geometric_augmentation_experiment",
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
    if len(variants) != 1 or len(seeds) != 1:
        raise ValueError("A worker requires exactly one variant and one seed.")
    validate_configuration(args, args.phase, variants, seeds, worker=True)
    _, samples = p06.validate_inputs(args)
    cache, _ = ensure_baseline_cache(args, samples)
    payload = train_once(args, samples, cache, variants[0], seeds[0], args.phase)
    path = run_payload_path(args.output_dir, args.phase, variants[0], seeds[0])
    atomic_json(path, payload)
    logger.info(f"RUN COMPLETE: {path}", extra={"flush": True})


def collect_payloads(
    args: argparse.Namespace,
    phase: str,
    variants: Sequence[AugmentationVariant],
    seeds: Sequence[int],
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    missing: list[str] = []
    manifest_sha = sha256_file(args.manifest)
    for variant in variants:
        for seed in seeds:
            path = run_payload_path(args.output_dir, phase, variant, seed)
            if not path.is_file():
                missing.append(str(path))
                continue
            validate_existing_payload(path, phase, variant, seed, manifest_sha)
            payloads.append(json.loads(path.read_text(encoding="utf-8")))
    if missing:
        raise FileNotFoundError("Missing completed UAV-A01 runs: " + ", ".join(missing))
    return payloads


def aggregate_runs(
    run_rows: Sequence[dict[str, Any]], variants: Sequence[AugmentationVariant],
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
            "exact_mode": variant.exact_mode,
            "continuous_degrees": variant.continuous_degrees,
            "seed_count": len(rows),
            "train_count": int(rows[0]["train_count"]),
            "evaluation_count": int(rows[0]["eval_count"]),
            "augmentation_changed_fraction_mean": statistics.fmean(
                float(row["augmentation_changed_fraction"]) for row in rows
            ),
            "continuous_applied_fraction_mean": statistics.fmean(
                float(row["continuous_applied_fraction"]) for row in rows
            ),
            "seconds_per_epoch_mean": statistics.fmean(
                float(row["seconds_per_epoch"]) for row in rows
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
    run_rows: Sequence[dict[str, Any]], variants: Sequence[AugmentationVariant],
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
    variants: Sequence[AugmentationVariant], paired: Sequence[dict[str, Any]],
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
    eligible.sort(key=lambda item: (-item[1], item[0]))
    selected = eligible[0][0] if eligible else BASELINE_ID
    return {
        "decision": "CONTINUE" if eligible else "NO_EXACT_OR_CONTINUOUS_PROMOTION",
        "selected_variant": selected,
        "selected_exact_base": selected,
        "eligible_variants": [variant for variant, _ in eligible],
        "checks": checks,
        "rule": (
            "Positive three-seed paired mean, at least two seed wins, and no "
            ">0.05 mean major/destroyed recall drop; rank by paired macro F1."
        ),
    }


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
    }
    selection = screen_selection(variants, paired)
    if phase == "screen_exact" and selection["selected_variant"] == BASELINE_ID:
        selection["selected_exact_base"] = BASELINE_ID
    validation = {
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
    }
    if validation["status"] != "pass":
        raise RuntimeError(json.dumps(validation, indent=2))
    prefix = phase
    base.write_csv(args.output_dir / f"{prefix}_run_metrics.csv", runs)
    base.write_csv(args.output_dir / f"{prefix}_event_comparison.csv", events)
    handoff = {
        "experiment_id": EXPERIMENT_ID,
        "phase": phase,
        "status": "ready_for_review",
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
    atomic_json(args.output_dir / f"handoff_{phase}.json", handoff)
    logger.info(f"HANDOFF READY: {args.output_dir / f'handoff_{phase}.json'}", extra={"flush": True})
    return handoff


def run_orchestrator(args: argparse.Namespace) -> None:
    p06.validate_inputs(args)
    variants = parse_variants(args.variants)
    seeds = base.parse_seeds(args.seeds)
    validate_configuration(args, args.phase, variants, seeds)
    import_historical_baseline(args, args.phase, seeds)
    manifest_sha = sha256_file(args.manifest)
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
    variants = parse_variants(args.variants)
    seeds = base.parse_seeds(args.seeds)
    validate_configuration(args, args.phase, variants, seeds)
    import_historical_baseline(args, args.phase, seeds)
    payloads = collect_payloads(args, args.phase, variants, seeds)
    persist_phase(args, args.phase, payloads, variants, seeds)


def recompute_payload(payload: dict[str, Any]) -> tuple[bool, float, int]:
    predictions = payload["predictions"]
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
    valid = bool(
        len(predictions) == EXPECTED_EVALUATION
        and np.isfinite(probabilities).all()
        and np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
        and np.array_equal(predicted, probabilities.argmax(axis=1))
    )
    metrics, _ = base.evaluate_predictions(labels, predicted, probabilities)
    maximum = 0.0
    count = 0
    for metric, value in metrics.items():
        if isinstance(value, bool):
            continue
        maximum = max(maximum, abs(float(payload["run"][metric]) - float(value)))
        count += 1
    maximum = max(
        maximum,
        abs(
            float(payload["run"]["ordinal_mae"])
            - float(np.mean(np.abs(predicted - labels)))
        ),
    )
    return valid and maximum <= RECOMPUTATION_TOLERANCE, maximum, count + 1


def confirmation_decision(
    finalist: AugmentationVariant,
    runs: Sequence[dict[str, Any]],
    paired: Sequence[dict[str, Any]],
    events: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    primary = paired_row(paired, finalist.variant_id, PRIMARY_METRIC)
    major = paired_row(paired, finalist.variant_id, "equal_event_recall_major_damage")
    destroyed = paired_row(paired, finalist.variant_id, "equal_event_recall_destroyed")
    lookup = {(str(row["variant"]), int(row["seed"])): row for row in runs}
    event_lookup = {(str(row["variant"]), str(row["event"])): row for row in events}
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
    }
    passed = all(checks.values())
    return {
        "decision": "KEEP" if passed else "REJECT",
        "selected_variant": finalist.variant_id if passed else BASELINE_ID,
        "added_augmentation_proved_better": passed,
        "finalist": finalist.variant_id,
        "checks": checks,
        "rule": (
            "KEEP requires a positive paired 95% CI, wins in both events and "
            "all five seeds, and no >0.05 major/destroyed mean recall drop."
        ),
    }


def plot_metrics(aggregates: Sequence[dict[str, Any]], output_path: Path) -> None:
    labels = [str(row["variant_name"]) for row in aggregates]
    x = np.arange(len(labels))
    figure, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for axis, metric, title in (
        (axes[0], PRIMARY_METRIC, "Equal-event macro F1"),
        (axes[1], "equal_event_balanced_accuracy", "Balanced accuracy"),
    ):
        values = [float(row[f"{metric}_mean"]) for row in aggregates]
        errors = [float(row[f"{metric}_std"]) for row in aggregates]
        axis.bar(x, values, yerr=errors, capsize=4, color="#4F86C6")
        axis.set_title(title)
        axis.set_ylim(0, max(0.55, max(values) + 0.1))
        axis.set_xticks(x, labels, rotation=28, ha="right")
        axis.grid(axis="y", alpha=0.25)
    width = 0.36
    major = [float(row["equal_event_recall_major_damage_mean"]) for row in aggregates]
    destroyed = [float(row["equal_event_recall_destroyed_mean"]) for row in aggregates]
    axes[2].bar(x - width / 2, major, width, label="Major", color="#D17A22")
    axes[2].bar(x + width / 2, destroyed, width, label="Destroyed", color="#7A5195")
    axes[2].set_title("Severe-class recall")
    axes[2].set_ylim(0, 0.8)
    axes[2].set_xticks(x, labels, rotation=28, ha="right")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.25)
    figure.suptitle("UAV-A01 TRAIN-30% geometric-augmentation screen")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def confusion_from_payloads(payloads: Sequence[dict[str, Any]]) -> np.ndarray:
    matrix = np.zeros((len(base.LABELS), len(base.LABELS)), dtype=np.int64)
    for payload in payloads:
        for row in payload["confusion"]:
            true_index = base.LABEL_TO_ID[str(row["true_label"])]
            predicted_index = base.LABEL_TO_ID[str(row["predicted_label"])]
            matrix[true_index, predicted_index] += int(row["count"])
    return matrix


def plot_confusions(
    grouped_payloads: Sequence[tuple[str, Sequence[dict[str, Any]]]], output_path: Path,
) -> None:
    figure, axes = plt.subplots(
        1, len(grouped_payloads), figsize=(5.2 * len(grouped_payloads), 4.5)
    )
    axes = np.atleast_1d(axes)
    short = ("No", "Minor", "Major", "Destroyed")
    for axis, (title, payloads) in zip(axes, grouped_payloads):
        matrix = confusion_from_payloads(payloads).astype(np.float64)
        matrix /= matrix.sum(axis=1, keepdims=True)
        axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        axis.set_title(title)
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
    figure.suptitle("UAV-A01 row-normalized confusion matrices")
    figure.subplots_adjust(left=0.04, right=0.98, bottom=0.18, top=0.82, wspace=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _validate_artifacts(
    validation_payloads, args, screen_aggregates, screen_paired, confusion_groups, audit,
):
    """Check saved evidence against the experiment protocol before reporting a decision."""
    recomputed = [recompute_payload(payload) for payload in validation_payloads]
    initialization: dict[int, set[str]] = defaultdict(set)
    for payload in validation_payloads:
        initialization[int(payload["run"]["seed"])].add(
            str(payload["run"]["initialization_hash"])
        )
    leakage = json.loads(args.leakage_audit.read_text(encoding="utf-8"))
    checks = {
        "all_raw_probabilities_and_metrics_recomputed": all(
            row[0] for row in recomputed
        ),
        "maximum_metric_difference_within_tolerance": max(row[1] for row in recomputed)
        <= RECOMPUTATION_TOLERANCE,
        "paired_initialization": all(
            len(values) == 1 for values in initialization.values()
        ),
        "leakage_audit_passed": leakage["status"] == "pass",
        "no_prohibited_group_overlap": all(
            int(value) == 0 for value in leakage["overlap_counts"].values()
        ),
        "train_30_only": True,
        "evaluation_unaugmented": True,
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
    atomic_json(args.output_dir / "final_validation.json", validation)
    base.write_csv(args.output_dir / "screen_variant_comparison.csv", screen_aggregates)
    base.write_csv(args.output_dir / "screen_paired_differences.csv", screen_paired)
    plot_metrics(screen_aggregates, args.assets_dir / "UAV-A01_metric-comparison.png")
    plot_confusions(confusion_groups, args.assets_dir / "UAV-A01_confusion-matrix.png")
    rejected_continuous = {
        degrees: gate["decision"]
        for degrees, gate in audit["continuous_rotation_gates"].items()
        if gate["decision"] != "PASS_TO_CLASSIFIER"
    }
    return (
        rejected_continuous, validation,
    )


def _write_summary(
    *,
    decision, exact_handoff, combined_selection, screen_aggregates, final_comparison, audit,
    rejected_continuous, validation, continuous_handoff, args,
):
    """Persist the experiment decision together with the evidence needed to interpret it."""
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "status": "complete",
        "completed_date": CREATED_DATE,
        "protocol_exception": (
            "Miguel approved TRAIN-30% only; TRAIN-10% and TRAIN-20% were not run."
        ),
        "decision": decision,
        "data_boundary": exact_handoff["data_boundary"],
        "screen_selection": combined_selection,
        "screen_variant_comparison": screen_aggregates,
        "final_comparison": final_comparison,
        "continuous_rotation_gates": audit["continuous_rotation_gates"],
        "continuous_candidates_rejected_before_training": rejected_continuous,
        "validation": validation,
        "limitations": [
            "The approved protocol uses TRAIN-30% only, so no TRAIN-10%/20% learning-curve evidence exists.",
            "The fixed development boundary covers four orthomosaics from Ian and Ida, not the untouched final event.",
            "The SmallDamageCNN is a controlled augmentation probe, not the final architecture.",
            "Only one screen leader can receive five-seed confirmation.",
        ],
        "staged_artifacts": {
            "exact_handoff": "handoff_screen_exact.json",
            "exact_handoff_status": exact_handoff["status"],
            "continuous_handoff": (
                "handoff_screen_continuous.json" if continuous_handoff else None
            ),
        },
    }
    atomic_json(args.output_dir / "summary.json", summary)
    logger.info(
        f"UAV-A01 COMPLETE: {decision['decision']} "
        f"selected={decision['selected_variant']}",
        extra={"flush": True},
    )


def run_finalize(args: argparse.Namespace) -> None:
    exact_variants = tuple(map(parse_variant, EXACT_VARIANT_IDS))
    exact_payloads = collect_payloads(
        args, "screen_exact", exact_variants, SCREEN_SEEDS
    )
    exact_handoff = json.loads(
        (args.output_dir / "handoff_screen_exact.json").read_text(encoding="utf-8")
    )
    audit = json.loads(
        (args.output_dir / "audit_summary.json").read_text(encoding="utf-8")
    )
    all_screen_payloads = list(exact_payloads)
    all_screen_variants = list(exact_variants)
    continuous_handoff = None
    continuous_candidates = [
        variant
        for variant in parse_variants(args.variants)
        if variant.continuous_degrees
    ]
    if continuous_candidates:
        continuous_variants = (parse_variant(BASELINE_ID), *continuous_candidates)
        continuous_payloads = collect_payloads(
            args, "screen_continuous", continuous_variants, SCREEN_SEEDS
        )
        all_screen_payloads.extend(
            payload
            for payload in continuous_payloads
            if payload["run"]["variant"] != BASELINE_ID
        )
        all_screen_variants.extend(continuous_candidates)
        continuous_handoff = json.loads(
            (args.output_dir / "handoff_screen_continuous.json").read_text(
                encoding="utf-8"
            )
        )
    screen_runs = [payload["run"] for payload in all_screen_payloads]
    screen_aggregates = aggregate_runs(screen_runs, all_screen_variants)
    screen_paired = paired_comparisons(screen_runs, all_screen_variants)
    combined_selection = screen_selection(all_screen_variants, screen_paired)
    expected_finalist = combined_selection["selected_variant"]
    if args.finalist and args.finalist != expected_finalist:
        raise ValueError(
            f"Preregistered screen selects {expected_finalist}, not {args.finalist}."
        )
    validation_payloads = list(all_screen_payloads)
    final_comparison = None
    if expected_finalist == BASELINE_ID:
        decision = {
            "decision": "REJECT",
            "selected_variant": BASELINE_ID,
            "added_augmentation_proved_better": False,
            "finalist": None,
            "checks": combined_selection["checks"],
            "rule": "No three-seed candidate passed the preregistered screen.",
        }
        confusion_groups = [
            (
                f"{variant.display_name} (3 seeds)",
                [
                    payload
                    for payload in exact_payloads
                    if payload["run"]["variant"] == variant.variant_id
                ],
            )
            for variant in exact_variants
        ]
    else:
        finalist = parse_variant(expected_finalist)
        extension_variants = (parse_variant(BASELINE_ID), finalist)
        extension_payloads = collect_payloads(
            args, "confirmation_extension", extension_variants, EXTENSION_SEEDS
        )
        screen_final_payloads = [
            payload
            for payload in all_screen_payloads
            if payload["run"]["variant"] in {BASELINE_ID, finalist.variant_id}
        ]
        final_payloads = screen_final_payloads + extension_payloads
        validation_payloads.extend(extension_payloads)
        final_runs = [payload["run"] for payload in final_payloads]
        final_aggregates = aggregate_runs(final_runs, extension_variants)
        final_paired = paired_comparisons(final_runs, extension_variants)
        final_events = p06.aggregate_events(
            [row for payload in final_payloads for row in payload["events"]]
        )
        decision = confirmation_decision(
            finalist, final_runs, final_paired, final_events
        )
        final_comparison = {
            "variant_comparison": final_aggregates,
            "paired_differences": final_paired,
            "event_comparison": final_events,
        }
        base.write_csv(
            args.output_dir / "final_variant_comparison.csv", final_aggregates
        )
        base.write_csv(args.output_dir / "final_paired_differences.csv", final_paired)
        base.write_csv(args.output_dir / "final_event_comparison.csv", final_events)
        confusion_groups = [
            (
                "No augmentation (5 seeds)",
                [
                    payload
                    for payload in final_payloads
                    if payload["run"]["variant"] == BASELINE_ID
                ],
            ),
            (
                f"{finalist.display_name} (5 seeds)",
                [
                    payload
                    for payload in final_payloads
                    if payload["run"]["variant"] == finalist.variant_id
                ],
            ),
        ]

    (
        rejected_continuous, validation,
    ) = _validate_artifacts(
        validation_payloads, args, screen_aggregates, screen_paired, confusion_groups,
        audit,
    )
    _write_summary(
        decision=decision,
        exact_handoff=exact_handoff,
        combined_selection=combined_selection,
        screen_aggregates=screen_aggregates,
        final_comparison=final_comparison,
        audit=audit,
        rejected_continuous=rejected_continuous,
        validation=validation,
        continuous_handoff=continuous_handoff,
        args=args,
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
    elif args.stage == "worker":
        run_worker(args)
    elif args.stage == "finalize":
        run_finalize(args)
    else:  # pragma: no cover
        raise ValueError(args.stage)


if __name__ == "__main__":
    main()
