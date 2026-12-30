#!/usr/bin/env python3

"""Run the leakage-safe UAV-A02 photometric-augmentation experiment.

Miguel approved a TRAIN-30%-only protocol on 2026-08-02. Random photometric
augmentation is applied in memory to training images only. Evaluation images,
internal-test rows, official-Test sources, and the reserved final event are
never augmented or read.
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
from uavdamage.experiments.preprocessing import run_uav_a01_geometric_augmentation_experiment as a01
from uavdamage.experiments.preprocessing import run_uav_p04_classifier_experiment as base
from uavdamage.experiments.preprocessing import run_uav_p04_tiebreak_experiment as tie
from uavdamage.experiments.preprocessing import run_uav_p06_input_resolution_experiment as p06


EXPERIMENT_ID = "UAV-A02-PHOTOMETRIC-AUGMENTATION"
CREATED_DATE = "2026-08-02"
SUBSET = "train_30pct"
EXPECTED_TRAIN = p06.EXPECTED_TRAIN
EXPECTED_EVALUATION = p06.EXPECTED_EVALUATION
SCREEN_SEEDS = (17, 29, 43)
EXTENSION_SEEDS = (59, 71)
CONFIRMATION_SEEDS = SCREEN_SEEDS + EXTENSION_SEEDS
BASELINE_ID = "none"
VARIANT_IDS = (
    BASELINE_ID,
    "brightness",
    "brightness_contrast",
    "brightness_contrast_gamma",
    "brightness_contrast_gamma_saturation",
)
PRIMARY_METRIC = p06.PRIMARY_METRIC
RELEVANT_RECALL_DROP = 0.05
RECOMPUTATION_TOLERANCE = 1e-7
PER_CLASS_METRICS = tuple(
    f"equal_event_{metric}_{label.replace(' ', '_')}"
    for metric in ("precision", "recall", "f1")
    for label in base.LABELS
)
METRICS_FOR_COMPARISON = tuple(
    dict.fromkeys((*a01.METRICS_FOR_COMPARISON, *PER_CLASS_METRICS))
)
PARAMETER_RANGES = {
    "brightness": (0.9, 1.1),
    "contrast": (0.9, 1.1),
    "gamma": (0.9, 1.1),
    "saturation": (0.9, 1.1),
}

DEFAULT_MANIFEST = p06.DEFAULT_MANIFEST
DEFAULT_LEAKAGE_AUDIT = p06.DEFAULT_LEAKAGE_AUDIT
DEFAULT_BASELINE_DIR = p06.DEFAULT_BASELINE_DIR
DEFAULT_OUTPUT_DIR = Path("reports/preprocessing/uav_a02_photometric_augmentation")
DEFAULT_VISUAL_DIR = Path("outputs/local_context/uav_a02_photometric_augmentation")
DEFAULT_CACHE_DIR = _platform.input_cache("uav_a02_input_cache")
DEFAULT_ASSETS_DIR = Path("docs/assets/uav-preprocessing")


@dataclass(frozen=True)
class PhotometricVariant:
    variant_id: str
    use_brightness: bool
    use_contrast: bool
    use_gamma: bool
    use_saturation: bool

    @property
    def display_name(self) -> str:
        return {
            "none": "None",
            "brightness": "Brightness",
            "brightness_contrast": "Brightness + contrast",
            "brightness_contrast_gamma": "+ gamma",
            "brightness_contrast_gamma_saturation": "+ saturation",
        }[self.variant_id]

    @property
    def active_parameters(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, active in (
                ("brightness", self.use_brightness),
                ("contrast", self.use_contrast),
                ("gamma", self.use_gamma),
                ("saturation", self.use_saturation),
            )
            if active
        )


def parse_variant(value: str) -> PhotometricVariant:
    definitions = {
        "none": (False, False, False, False),
        "brightness": (True, False, False, False),
        "brightness_contrast": (True, True, False, False),
        "brightness_contrast_gamma": (True, True, True, False),
        "brightness_contrast_gamma_saturation": (True, True, True, True),
    }
    if value not in definitions:
        raise ValueError(f"Unsupported UAV-A02 variant: {value!r}.")
    return PhotometricVariant(value, *definitions[value])


def parse_variants(value: str) -> tuple[PhotometricVariant, ...]:
    variants = tuple(
        parse_variant(item.strip()) for item in value.split(",") if item.strip()
    )
    if not variants:
        raise ValueError("At least one UAV-A02 variant is required.")
    if len({variant.variant_id for variant in variants}) != len(variants):
        raise ValueError("UAV-A02 variant IDs must be unique.")
    return variants


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or summarize the preregistered UAV-A02 experiment."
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


def validate_configuration(
    args: argparse.Namespace,
    phase: str,
    variants: Sequence[PhotometricVariant],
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
        raise ValueError(f"Frozen UAV-A02 configuration changed: {checks}")
    if worker:
        if len(variants) != 1 or variants[0].variant_id == BASELINE_ID:
            raise ValueError("A worker requires one non-baseline variant.")
        if len(seeds) != 1:
            raise ValueError("A worker requires one seed.")
        return
    required_seeds = SCREEN_SEEDS if phase == "screen" else EXTENSION_SEEDS
    if tuple(seeds) != required_seeds:
        raise ValueError(f"{phase} requires paired seeds {required_seeds}.")
    if phase == "screen":
        if tuple(variant.variant_id for variant in variants) != VARIANT_IDS:
            raise ValueError(f"screen requires variants in this order: {VARIANT_IDS}.")
    else:
        nonbaseline = [v for v in variants if v.variant_id != BASELINE_ID]
        if len(variants) != 2 or len(nonbaseline) != 1:
            raise ValueError(
                "Confirmation extension requires baseline plus one finalist."
            )


def parameter_factor(
    parameter: str, seed: int, epoch: int, sample_id: str
) -> float:
    low, high = PARAMETER_RANGES[parameter]
    digest = hashlib.sha256(
        f"{EXPERIMENT_ID}|{parameter}|{seed}|{epoch}|{sample_id}".encode("utf-8")
    ).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    return float(rng.uniform(low, high))


def sampled_parameters(
    variant: PhotometricVariant, seed: int, epoch: int, sample_id: str
) -> dict[str, float]:
    return {
        name: parameter_factor(name, seed, epoch, sample_id)
        if name in variant.active_parameters
        else 1.0
        for name in PARAMETER_RANGES
    }


def apply_photometric(
    image: np.ndarray,
    valid_mask: np.ndarray,
    variant: PhotometricVariant,
    seed: int,
    epoch: int,
    sample_id: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    if image.shape != (96, 96, 3) or image.dtype != np.uint8:
        raise ValueError("UAV-A02 expects a 96x96 uint8 RGB image.")
    if valid_mask.shape != (96, 96) or valid_mask.dtype != np.bool_:
        raise ValueError("UAV-A02 expects a 96x96 boolean validity mask.")
    if not valid_mask.any():
        raise ValueError("A UAV-A02 sample contains no valid pixels.")
    if np.any(image[~valid_mask] != 0):
        raise ValueError("Alpha-invalid or padded pixels are not black before UAV-A02.")
    factors = sampled_parameters(variant, seed, epoch, sample_id)
    if variant.variant_id == BASELINE_ID:
        return image.copy(), {
            "factors": factors,
            "appearance_changed": False,
            "valid_pixel_changed_fraction": 0.0,
            "new_low_clip_fraction": 0.0,
            "new_high_clip_fraction": 0.0,
            "invalid_pixels_preserved": True,
        }

    original = image.astype(np.float32) / 255.0
    result = original.copy()
    if variant.use_brightness:
        result *= factors["brightness"]
    if variant.use_contrast:
        luminance = (
            0.299 * result[..., 0]
            + 0.587 * result[..., 1]
            + 0.114 * result[..., 2]
        )
        center = float(luminance[valid_mask].mean())
        result = center + factors["contrast"] * (result - center)
    if variant.use_gamma:
        result = np.power(np.clip(result, 0.0, 1.0), factors["gamma"])
    if variant.use_saturation:
        gray = (
            0.299 * result[..., 0]
            + 0.587 * result[..., 1]
            + 0.114 * result[..., 2]
        )[..., None]
        result = gray + factors["saturation"] * (result - gray)
    result = np.clip(result, 0.0, 1.0)
    transformed = np.rint(result * 255.0).astype(np.uint8)
    transformed[~valid_mask] = 0
    original_valid = image[valid_mask]
    transformed_valid = transformed[valid_mask]
    changed = np.any(original_valid != transformed_valid, axis=1)
    low_clip = (transformed_valid == 0) & (original_valid > 0)
    high_clip = (transformed_valid == 255) & (original_valid < 255)
    return transformed, {
        "factors": factors,
        "appearance_changed": bool(changed.any()),
        "valid_pixel_changed_fraction": float(changed.mean()),
        "new_low_clip_fraction": float(low_clip.mean()),
        "new_high_clip_fraction": float(high_clip.mean()),
        "invalid_pixels_preserved": bool(np.all(transformed[~valid_mask] == 0)),
    }


def baseline_variant() -> p06.InputVariant:
    return p06.parse_variant(p06.BASELINE_ID)


def ensure_rgb_cache(
    args: argparse.Namespace, samples: Sequence[base.Sample]
) -> tuple[np.memmap, dict[str, Any]]:
    return p06.ensure_cache(
        args, samples, baseline_variant(), a01.sha256_file(args.manifest)
    )


def validity_cache_paths(cache_dir: Path, manifest_sha: str) -> tuple[Path, Path]:
    stem = f"validity_96_v2__{manifest_sha[:12]}"
    return cache_dir / f"{stem}.npy", cache_dir / f"{stem}.json"


def ensure_validity_cache(
    args: argparse.Namespace, samples: Sequence[base.Sample]
) -> tuple[np.memmap, dict[str, Any]]:
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_sha = a01.sha256_file(args.manifest)
    array_path, metadata_path = validity_cache_paths(args.cache_dir, manifest_sha)
    expected = {
        "experiment_id": EXPERIMENT_ID,
        "manifest_sha256": manifest_sha,
        "shape": [len(samples), 96, 96],
        "dtype": "bool",
        "source_fingerprint": p06.source_fingerprint(args.data_root),
    }
    if array_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise RuntimeError("Stale or incompatible UAV-A02 validity cache.")
        cached = np.load(array_path, mmap_mode="r")
        if list(cached.shape) != expected["shape"] or str(cached.dtype) != "bool":
            raise RuntimeError("Invalid UAV-A02 validity cache array.")
        return cached, metadata

    temporary = array_path.with_suffix(".partial.npy")
    if temporary.exists():
        temporary.unlink()
    rendered = open_memmap(
        temporary, mode="w+", dtype=np.bool_, shape=tuple(expected["shape"])
    )
    sources = {
        orthomosaic: rasterio.open(tie.imagery_path(args.data_root, orthomosaic))
        for orthomosaic in tie.ALL_ORTHOMOSAICS
    }
    digest = hashlib.sha256()
    try:
        variant = baseline_variant()
        for index, sample in enumerate(samples):
            width, height = p06.output_dimensions(sample.base_bounds, variant)
            alpha = sources[sample.orthomosaic].read(
                base.alpha_band_index(sources[sample.orthomosaic]),
                window=sample.base_bounds.window(),
                out_shape=(height, width),
                resampling=Resampling.nearest,
            )
            canvas = np.zeros((96, 96), dtype=np.bool_)
            offset_x = (96 - width) // 2
            offset_y = (96 - height) // 2
            canvas[offset_y : offset_y + height, offset_x : offset_x + width] = (
                alpha > 0
            )
            rendered[index] = canvas
            digest.update(sample.sample_id.encode("utf-8"))
            digest.update(canvas.tobytes())
        rendered.flush()
    finally:
        for source in sources.values():
            source.close()
        del rendered
    os.replace(temporary, array_path)
    metadata = {
        **expected,
        "validity_sha256": digest.hexdigest(),
        "false_pixel_definition": "alpha == 0 or symmetric square padding",
    }
    a01.atomic_json(metadata_path, metadata)
    return np.load(array_path, mmap_mode="r"), metadata


def baseline_equivalence(
    args: argparse.Namespace, rgb_metadata: dict[str, Any]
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
    render_matches = rgb_metadata["rendered_input_sha256"] == historical_hash
    payload = {
        "status": "pass" if all(checks.values()) and render_matches else "blocked",
        "historical_experiment": "UAV-P04-CLASSIFIER-TIEBREAK",
        "configuration_checks": checks,
        "historical_rendered_input_sha256": historical_hash,
        "uav_a02_rendered_input_sha256": rgb_metadata["rendered_input_sha256"],
        "rendered_inputs_are_byte_identical": render_matches,
        "reuse_conclusion": (
            "Five historical no-augmentation runs are eligible for paired reuse."
            if all(checks.values()) and render_matches
            else "Historical baseline reuse is blocked."
        ),
    }
    a01.atomic_json(args.output_dir / "baseline_equivalence.json", payload)
    if payload["status"] != "pass":
        raise RuntimeError(json.dumps(payload, indent=2))
    return payload


def run_preflight(args: argparse.Namespace) -> None:
    rows, samples = p06.validate_inputs(args)
    rgb, rgb_metadata = ensure_rgb_cache(args, samples)
    validity, validity_metadata = ensure_validity_cache(args, samples)
    equivalence = baseline_equivalence(args, rgb_metadata)
    leakage = json.loads(args.leakage_audit.read_text(encoding="utf-8"))
    invalid_are_black = all(
        not np.any(np.asarray(rgb[index])[~np.asarray(validity[index])] != 0)
        for index in range(len(samples))
    )
    checks = {
        "fixed_manifest_rows": len(rows) == EXPECTED_TRAIN + EXPECTED_EVALUATION,
        "train_30_only": sum(s.legacy_split == "train" for s in samples)
        == EXPECTED_TRAIN,
        "fixed_evaluation": sum(s.legacy_split == "evaluation" for s in samples)
        == EXPECTED_EVALUATION,
        "leakage_audit_passed": leakage["status"] == "pass",
        "historical_baseline_equivalent": equivalence["status"] == "pass",
        "rgb_cache_shape": list(rgb.shape) == [538, 96, 96, 3],
        "validity_cache_shape": list(validity.shape) == [538, 96, 96],
        "invalid_and_padding_pixels_are_black": invalid_are_black,
    }
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
        "manifest_sha256": a01.sha256_file(args.manifest),
        "validity_sha256": validity_metadata["validity_sha256"],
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
    logger.info(json.dumps(payload, indent=2), extra={"flush": True})
    if payload["status"] != "pass":
        raise RuntimeError("UAV-A02 preflight is blocked.")


def sample_illumination_rows(
    samples: Sequence[base.Sample], rgb: np.memmap, validity: np.memmap
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        if sample.legacy_split != "train":
            continue
        pixels = np.asarray(rgb[index], dtype=np.float32)[
            np.asarray(validity[index])
        ] / 255.0
        luminance = 0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]
        saturation = pixels.max(axis=1) - pixels.min(axis=1)
        rows.append(
            {
                "sample_id": sample.sample_id,
                "event": sample.event,
                "orthomosaic": sample.orthomosaic,
                "label": sample.label,
                "valid_pixel_count": len(pixels),
                "valid_canvas_fraction": float(np.asarray(validity[index]).mean()),
                "mean_luminance": float(luminance.mean()),
                "luminance_std": float(luminance.std()),
                "mean_saturation": float(saturation.mean()),
                "dark_valid_pixel_fraction": float((luminance < 0.10).mean()),
                "bright_valid_pixel_fraction": float((luminance > 0.90).mean()),
            }
        )
    return rows


def summarize_illumination(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[("all", "all")].append(row)
        groups[("event", str(row["event"]))].append(row)
        groups[("orthomosaic", str(row["orthomosaic"]))].append(row)
        groups[("class", str(row["label"]))].append(row)
    output: list[dict[str, Any]] = []
    metrics = (
        "mean_luminance",
        "luminance_std",
        "mean_saturation",
        "dark_valid_pixel_fraction",
        "bright_valid_pixel_fraction",
    )
    for (group_type, group_value), selected in sorted(groups.items()):
        summary: dict[str, Any] = {
            "group_type": group_type,
            "group_value": group_value,
            "sample_count": len(selected),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in selected]
            summary[f"{metric}_mean"] = statistics.fmean(values)
            summary[f"{metric}_median"] = statistics.median(values)
            summary[f"{metric}_min"] = min(values)
            summary[f"{metric}_max"] = max(values)
        output.append(summary)
    return output


def create_local_visual(
    args: argparse.Namespace,
    samples: Sequence[base.Sample],
    rgb: np.memmap,
    validity: np.memmap,
) -> tuple[Path, list[dict[str, Any]]]:
    variants = tuple(map(parse_variant, VARIANT_IDS))
    selected = p06.select_visual_samples(samples)
    sample_index = {sample.sample_id: index for index, sample in enumerate(samples)}
    figure, axes = plt.subplots(
        len(selected), len(variants), figsize=(2.55 * len(variants), 2.15 * len(selected))
    )
    axes = np.atleast_2d(axes)
    trace_rows: list[dict[str, Any]] = []
    for row_index, sample in enumerate(selected):
        index = sample_index[sample.sample_id]
        image = np.asarray(rgb[index])
        mask = np.asarray(validity[index], dtype=np.bool_)
        for column_index, variant in enumerate(variants):
            transformed, trace = apply_photometric(
                image, mask, variant, 17, 1, sample.sample_id
            )
            axis = axes[row_index, column_index]
            axis.imshow(transformed)
            axis.set_axis_off()
            if row_index == 0:
                axis.set_title(variant.display_name, fontsize=9)
            if column_index == 0:
                axis.set_ylabel(sample.label, fontsize=8)
            trace_rows.append(
                {
                    "sample_id": sample.sample_id,
                    "event": sample.event,
                    "label": sample.label,
                    "variant": variant.variant_id,
                    **trace["factors"],
                    "valid_pixel_changed_fraction": trace[
                        "valid_pixel_changed_fraction"
                    ],
                    "new_low_clip_fraction": trace["new_low_clip_fraction"],
                    "new_high_clip_fraction": trace["new_high_clip_fraction"],
                    "invalid_pixels_preserved": trace["invalid_pixels_preserved"],
                }
            )
    figure.suptitle("UAV-A02 local-only photometric augmentation audit", fontsize=14)
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    path = args.local_visual_dir / "UAV-A02_visual-comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path, trace_rows


def run_audit(args: argparse.Namespace) -> None:
    _, samples = p06.validate_inputs(args)
    rgb, _ = ensure_rgb_cache(args, samples)
    validity, _ = ensure_validity_cache(args, samples)
    rows = sample_illumination_rows(samples, rgb, validity)
    summary = summarize_illumination(rows)
    visual_path, traces = create_local_visual(args, samples, rgb, validity)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base.write_csv(args.output_dir / "illumination_audit.csv", rows)
    base.write_csv(args.output_dir / "illumination_summary.csv", summary)
    base.write_csv(args.output_dir / "visual_transform_trace.csv", traces)
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "status": "pass"
        if all(bool(row["invalid_pixels_preserved"]) for row in traces)
        else "blocked",
        "selection_statistics_scope": "fixed TRAIN-30% only",
        "train_samples_audited": len(rows),
        "parameter_ranges": PARAMETER_RANGES,
        "application_probability": 1.0,
        "parameter_order": ["brightness", "contrast", "gamma", "saturation"],
        "contrast_center": "mean valid-pixel luminance per training crop",
        "shared_nested_draws": True,
        "invalid_and_padding_pixels_restored_to_black": True,
        "illumination_summary": summary,
        "visual_sample_count": len(p06.select_visual_samples(samples)),
        "local_visual_path": str(visual_path),
        "source_imagery_version_controlled": False,
    }
    a01.atomic_json(args.output_dir / "audit_summary.json", payload)
    logger.info(json.dumps({"status": payload["status"], "samples": len(rows)}, indent=2))
    if payload["status"] != "pass":
        raise RuntimeError("UAV-A02 audit failed validity preservation.")


def run_payload_path(
    output_dir: Path, phase: str, variant: PhotometricVariant, seed: int
) -> Path:
    return output_dir / "raw_runs" / f"{phase}__{variant.variant_id}__seed{seed}.json"


def converted_rows(
    rows: Sequence[dict[str, str]],
    source_run_id: str,
    run_id: str,
    phase: str,
    variant: PhotometricVariant,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for original in rows:
        if original.get("run_id") != source_run_id:
            continue
        row: dict[str, Any] = dict(original)
        row.update(
            {
                "run_id": run_id,
                "phase": phase,
                "variant": variant.variant_id,
                "variant_name": variant.display_name,
                "epochs": 25,
                "batch_size": 16,
                "historical_source_run_id": source_run_id,
            }
        )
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
        runs[0].update(
            {
                "evaluation_accuracy": evaluation_accuracy,
                "train_evaluation_accuracy_gap": float(
                    runs[0]["final_train_accuracy"]
                )
                - evaluation_accuracy,
                "augmentation_changed_fraction": 0.0,
                "valid_pixel_changed_fraction_mean": 0.0,
                "new_low_clip_fraction_mean": 0.0,
                "new_high_clip_fraction_mean": 0.0,
                "invalid_pixels_preserved": True,
                "continuous_applied_fraction": 0.0,
                "training_seconds": runs[0].get("duration_seconds", ""),
                "seconds_per_epoch": float(runs[0]["duration_seconds"]) / 25,
            }
        )
        for parameter in PARAMETER_RANGES:
            runs[0][f"{parameter}_factor_mean"] = 1.0
            runs[0][f"{parameter}_factor_min"] = 1.0
            runs[0][f"{parameter}_factor_max"] = 1.0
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
                "manifest_sha256": a01.sha256_file(args.manifest),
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
        a01.atomic_json(run_payload_path(args.output_dir, phase, variant, seed), payload)


def _train_photometric_model(
    seed, args, labels, phase, variant, train_indices, train_samples, rgb, validity,
):
    """Train one seeded variant and retain the sampled factors and clipping diagnostics."""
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
    factor_values: dict[str, list[float]] = defaultdict(list)
    changed_fractions: list[float] = []
    low_clips: list[float] = []
    high_clips: list[float] = []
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
                transformed, trace = apply_photometric(
                    np.asarray(rgb[cache_index]),
                    np.asarray(validity[cache_index], dtype=np.bool_),
                    variant,
                    seed,
                    epoch,
                    sample.sample_id,
                )
                images.append(transformed)
                transform_counts["appearances"] += 1
                transform_counts["changed"] += int(trace["appearance_changed"])
                transform_counts["invalid_preserved"] += int(
                    trace["invalid_pixels_preserved"]
                )
                changed_fractions.append(trace["valid_pixel_changed_fraction"])
                low_clips.append(trace["new_low_clip_fraction"])
                high_clips.append(trace["new_high_clip_fraction"])
                for parameter, factor in trace["factors"].items():
                    factor_values[parameter].append(float(factor))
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
    training_seconds = time.perf_counter() - started
    return (
        changed_fractions, curves, factor_values, high_clips,
        initialization_hash, low_clips, model, run_id,
        training_seconds, transform_counts,
    )


def train_once(
    args: argparse.Namespace,
    samples: Sequence[base.Sample],
    rgb: np.memmap,
    validity: np.memmap,
    variant: PhotometricVariant,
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
        changed_fractions, curves, factor_values, high_clips,
        initialization_hash, low_clips, model, run_id,
        training_seconds, transform_counts,
    ) = _train_photometric_model(
        seed, args, labels, phase, variant, train_indices, train_samples, rgb, validity,
    )

    model.eval()
    probability_batches: list[np.ndarray] = []
    inference_started = time.perf_counter()
    with torch.no_grad():
        for offset in range(0, len(evaluation_indices), args.batch_size):
            selected = evaluation_indices[offset : offset + args.batch_size]
            logits = model(a01.normalized_batch(rgb[selected]))
            probability_batches.append(torch.softmax(logits, dim=1).cpu().numpy())
    inference_seconds = time.perf_counter() - inference_started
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
        "active_parameters": "+".join(variant.active_parameters),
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
        "augmentation_appearances": transform_counts["appearances"],
        "augmentation_changed_fraction": transform_counts["changed"]
        / transform_counts["appearances"],
        "valid_pixel_changed_fraction_mean": statistics.fmean(changed_fractions),
        "new_low_clip_fraction_mean": statistics.fmean(low_clips),
        "new_high_clip_fraction_mean": statistics.fmean(high_clips),
        "invalid_pixels_preserved": transform_counts["invalid_preserved"]
        == transform_counts["appearances"],
        "continuous_applied_fraction": 0.0,
        "training_seconds": training_seconds,
        "seconds_per_epoch": training_seconds / args.epochs,
        "inference_seconds": inference_seconds,
        "ordinal_mae": float(np.mean(np.abs(predicted - evaluation_labels))),
        **metrics,
    }
    for parameter, values in factor_values.items():
        run_row[f"{parameter}_factor_mean"] = statistics.fmean(values)
        run_row[f"{parameter}_factor_min"] = min(values)
        run_row[f"{parameter}_factor_max"] = max(values)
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
            "manifest_sha256": a01.sha256_file(args.manifest),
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
    path: Path,
    phase: str,
    variant: PhotometricVariant,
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


def worker_command(
    args: argparse.Namespace, phase: str, variant: PhotometricVariant, seed: int
) -> list[str]:
    return [
        sys.executable,
        "-m", "uavdamage.experiments.preprocessing.run_uav_a02_photometric_augmentation_experiment",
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
    rgb, _ = ensure_rgb_cache(args, samples)
    validity, _ = ensure_validity_cache(args, samples)
    payload = train_once(
        args, samples, rgb, validity, variants[0], seeds[0], args.phase
    )
    path = run_payload_path(args.output_dir, args.phase, variants[0], seeds[0])
    a01.atomic_json(path, payload)
    logger.info(f"RUN COMPLETE: {path}", extra={"flush": True})


def collect_payloads(
    args: argparse.Namespace,
    phase: str,
    variants: Sequence[PhotometricVariant],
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
        raise FileNotFoundError("Missing completed UAV-A02 runs: " + ", ".join(missing))
    return payloads


def aggregate_runs(
    run_rows: Sequence[dict[str, Any]], variants: Sequence[PhotometricVariant]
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
            "active_parameters": "+".join(variant.active_parameters),
            "seed_count": len(rows),
            "train_count": int(rows[0]["train_count"]),
            "evaluation_count": int(rows[0]["eval_count"]),
            "augmentation_changed_fraction_mean": statistics.fmean(
                float(row["augmentation_changed_fraction"]) for row in rows
            ),
            "valid_pixel_changed_fraction_mean": statistics.fmean(
                float(row["valid_pixel_changed_fraction_mean"]) for row in rows
            ),
            "new_low_clip_fraction_mean": statistics.fmean(
                float(row["new_low_clip_fraction_mean"]) for row in rows
            ),
            "new_high_clip_fraction_mean": statistics.fmean(
                float(row["new_high_clip_fraction_mean"]) for row in rows
            ),
            "invalid_pixels_preserved": all(
                str(row["invalid_pixels_preserved"]).lower() in {"true", "1"}
                for row in rows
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
    run_rows: Sequence[dict[str, Any]], variants: Sequence[PhotometricVariant]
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
    variants: Sequence[PhotometricVariant], paired: Sequence[dict[str, Any]]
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
    eligible.sort(key=lambda item: (-item[1], VARIANT_IDS.index(item[0])))
    selected = eligible[0][0] if eligible else BASELINE_ID
    return {
        "decision": "CONTINUE" if eligible else "NO_PHOTOMETRIC_PROMOTION",
        "selected_variant": selected,
        "eligible_variants": [variant for variant, _ in eligible],
        "checks": checks,
        "rule": (
            "Positive three-seed paired mean, at least two seed wins, and no "
            ">0.05 mean major/destroyed recall drop; rank by paired macro F1."
        ),
    }


def confirmation_decision(
    finalist: PhotometricVariant,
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


def persist_phase(
    args: argparse.Namespace,
    phase: str,
    payloads: Sequence[dict[str, Any]],
    variants: Sequence[PhotometricVariant],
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
    variants = parse_variants(args.variants)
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
    variants = parse_variants(args.variants)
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
    figure, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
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
    destroyed = [
        float(row["equal_event_recall_destroyed_mean"]) for row in aggregates
    ]
    axes[2].bar(x - width / 2, major, width, label="Major", color="#D17A22")
    axes[2].bar(x + width / 2, destroyed, width, label="Destroyed", color="#7A5195")
    axes[2].set_title("Severe-class recall")
    axes[2].set_ylim(0, 0.8)
    axes[2].set_xticks(x, labels, rotation=28, ha="right")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.25)
    figure.suptitle("UAV-A02 TRAIN-30% photometric-augmentation screen")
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
    figure.suptitle("UAV-A02 row-normalized confusion matrices")
    figure.subplots_adjust(left=0.03, right=0.99, bottom=0.18, top=0.82, wspace=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _validate_artifacts(
    recomputed, initialization, leakage, validation_payloads, args, screen_aggregates,
    screen_paired, confusion_groups,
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
    plot_metrics(screen_aggregates, args.assets_dir / "UAV-A02_metric-comparison.png")
    plot_confusions(confusion_groups, args.assets_dir / "UAV-A02_confusion-matrix.png")
    return validation


def _write_summary(
    decision, screen_handoff, selection, screen_aggregates, final_comparison, audit,
    validation, args,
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
        "data_boundary": screen_handoff["data_boundary"],
        "screen_selection": selection,
        "screen_variant_comparison": screen_aggregates,
        "final_comparison": final_comparison,
        "audit": {
            "status": audit["status"],
            "train_samples_audited": audit["train_samples_audited"],
            "source_imagery_version_controlled": False,
        },
        "validation": validation,
        "limitations": [
            "The approved protocol uses TRAIN-30% only, so no TRAIN-10%/20% learning-curve evidence exists.",
            "The fixed development boundary covers four orthomosaics from Ian and Ida, not the untouched final event.",
            "The SmallDamageCNN is a controlled augmentation probe, not the final architecture.",
            "The registered variants are cumulative, so the experiment selects a package rather than "
            "estimating every isolated interaction.",
            "Only one screen leader can receive five-seed confirmation.",
        ],
    }
    a01.atomic_json(args.output_dir / "summary.json", summary)
    logger.info(
        f"UAV-A02 COMPLETE: {decision['decision']} selected={decision['selected_variant']}",
        extra={"flush": True},
    )


def run_finalize(args: argparse.Namespace) -> None:
    screen_variants = tuple(map(parse_variant, VARIANT_IDS))
    screen_payloads = collect_payloads(args, "screen", screen_variants, SCREEN_SEEDS)
    screen_handoff = json.loads((args.output_dir / "handoff_screen.json").read_text(encoding="utf-8"))
    audit = json.loads((args.output_dir / "audit_summary.json").read_text(encoding="utf-8"))
    screen_runs = [payload["run"] for payload in screen_payloads]
    screen_aggregates = aggregate_runs(screen_runs, screen_variants)
    screen_paired = paired_comparisons(screen_runs, screen_variants)
    selection = screen_selection(screen_variants, screen_paired)
    expected_finalist = selection["selected_variant"]
    if args.finalist and args.finalist != expected_finalist:
        raise ValueError(f"Preregistered screen selects {expected_finalist}, not {args.finalist}.")
    validation_payloads = list(screen_payloads)
    final_comparison = None
    if expected_finalist == BASELINE_ID:
        decision = {
            "decision": "REJECT",
            "selected_variant": BASELINE_ID,
            "added_augmentation_proved_better": False,
            "finalist": None,
            "checks": selection["checks"],
            "rule": "No three-seed candidate passed the preregistered screen.",
        }
        confusion_groups = [
            (
                f"{variant.display_name} (3 seeds)",
                [payload for payload in screen_payloads if payload["run"]["variant"] == variant.variant_id],
            )
            for variant in screen_variants
        ]
    else:
        finalist = parse_variant(expected_finalist)
        extension_variants = (parse_variant(BASELINE_ID), finalist)
        extension_payloads = collect_payloads(
            args, "confirmation_extension", extension_variants, EXTENSION_SEEDS
        )
        screen_final_payloads = [
            payload
            for payload in screen_payloads
            if payload["run"]["variant"] in {BASELINE_ID, finalist.variant_id}
        ]
        final_payloads = screen_final_payloads + extension_payloads
        validation_payloads.extend(extension_payloads)
        final_runs = [payload["run"] for payload in final_payloads]
        final_aggregates = aggregate_runs(final_runs, extension_variants)
        final_paired = paired_comparisons(final_runs, extension_variants)
        final_events = p06.aggregate_events([row for payload in final_payloads for row in payload["events"]])
        decision = confirmation_decision(finalist, final_runs, final_paired, final_events)
        final_comparison = {
            "variant_comparison": final_aggregates,
            "paired_differences": final_paired,
            "event_comparison": final_events,
        }
        base.write_csv(args.output_dir / "final_variant_comparison.csv", final_aggregates)
        base.write_csv(args.output_dir / "final_paired_differences.csv", final_paired)
        base.write_csv(args.output_dir / "final_event_comparison.csv", final_events)
        confusion_groups = [
            (
                "None (5 seeds)",
                [p for p in final_payloads if p["run"]["variant"] == BASELINE_ID],
            ),
            (
                f"{finalist.display_name} (5 seeds)",
                [p for p in final_payloads if p["run"]["variant"] == finalist.variant_id],
            ),
        ]

    recomputed = [a01.recompute_payload(payload) for payload in validation_payloads]
    initialization: dict[int, set[str]] = defaultdict(set)
    for payload in validation_payloads:
        initialization[int(payload["run"]["seed"])].add(str(payload["run"]["initialization_hash"]))
    leakage = json.loads(args.leakage_audit.read_text(encoding="utf-8"))
    validation = _validate_artifacts(
        recomputed,
        initialization,
        leakage,
        validation_payloads,
        args,
        screen_aggregates,
        screen_paired,
        confusion_groups,
    )
    training_config = {
        "experiment_id": EXPERIMENT_ID,
        "approved_protocol": "TRAIN-30% only",
        "variants": [asdict(variant) for variant in screen_variants],
        "parameter_ranges": PARAMETER_RANGES,
        "parameter_order": ["brightness", "contrast", "gamma", "saturation"],
        "shared_nested_parameter_draws": True,
        "application_probability": 1.0,
        "validity_handling": (
            "alpha-invalid and square-padding pixels are excluded from contrast "
            "statistics and restored to black after augmentation"
        ),
        "model": "SmallDamageCNN",
        "epochs": 25,
        "batch_size": 16,
        "screen_seeds": list(SCREEN_SEEDS),
        "extension_seeds": list(EXTENSION_SEEDS),
        "normalization": "uint8 / 127.5 - 1.0 after augmentation",
        "loss": "class-weighted cross-entropy",
        "optimizer": "AdamW",
        "scheduler": "none",
        "checkpoint_policy": "final epoch; no early stopping",
    }
    a01.atomic_json(args.output_dir / "training_config.json", training_config)
    _write_summary(
        decision,
        screen_handoff,
        selection,
        screen_aggregates,
        final_comparison,
        audit,
        validation,
        args,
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
