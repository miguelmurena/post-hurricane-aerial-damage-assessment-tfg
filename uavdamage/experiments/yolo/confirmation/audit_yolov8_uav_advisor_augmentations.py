#!/usr/bin/env python3
"""Prepare no-training evidence for the three advisor-requested candidates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import (
    PROTOCOL_VERSION,
    apply_gaussian_noise,
    deterministic_rng,
    flip_parameters,
    noise_parameters,
    rotation_matrix,
    rotation_parameters,
    transform_points,
    validate_profile,
)

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_advisor_augmentations.json"
DEFAULT_MANIFEST = (
    ROOT
    / "outputs/local_context/yolov8_uav_phase10/resolution_160/materialized_manifest.csv"
)
CLASS_COLORS = {
    0: (54, 162, 235),
    1: (245, 190, 48),
    2: (239, 118, 33),
    3: (209, 54, 54),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_polygon(path: Path, size: int = 160) -> tuple[int, np.ndarray]:
    tokens = path.read_text(encoding="utf-8").strip().split()
    require(len(tokens) >= 7 and len(tokens) % 2 == 1, f"Malformed polygon: {path}")
    class_id = int(tokens[0])
    points = np.asarray([float(value) for value in tokens[1:]], dtype=np.float64).reshape(-1, 2)
    return class_id, points * float(size)


def polygon_mask(points: np.ndarray, size: int = 160) -> np.ndarray:
    image = Image.new("L", (size, size), 0)
    ImageDraw.Draw(image).polygon([tuple(point) for point in points], fill=1)
    return np.asarray(image, dtype=bool)


def load_train_sample(
    dataset_root: Path, row: dict[str, str]
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    require(row["future_split"] == "TRAIN", "Parameter audit attempted to load non-TRAIN imagery")
    image = np.asarray(Image.open(dataset_root / row["image_path"]).convert("RGB")).copy()
    valid = np.asarray(Image.open(dataset_root / row["validity_path"]).convert("L")) > 0
    class_id, points = parse_polygon(dataset_root / row["label_path"])
    require(image.shape == (160, 160, 3), "R160 image shape changed")
    require(valid.shape == (160, 160), "R160 validity shape changed")
    require(bool(np.all(image[~valid] == 0)), "UAV-P01 black fill changed")
    return image, valid, class_id, points


def eroded_interior(mask: np.ndarray) -> np.ndarray:
    interior = mask[1:-1, 1:-1].copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            interior &= mask[1 + dy : mask.shape[0] - 1 + dy, 1 + dx : mask.shape[1] - 1 + dx]
    return interior


def robust_smooth_region_sigma(
    image: np.ndarray, valid: np.ndarray, building: np.ndarray
) -> tuple[float, int] | None:
    support = eroded_interior(valid & building)
    if int(support.sum()) < 32:
        return None
    rgb = image.astype(np.float64)
    gray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    center_gray = gray[1:-1, 1:-1]
    neighbors_gray = (
        gray[:-2, 1:-1],
        gray[2:, 1:-1],
        gray[1:-1, :-2],
        gray[1:-1, 2:],
    )
    gradient = np.maximum.reduce([np.abs(center_gray - item) for item in neighbors_gray])
    threshold = float(np.quantile(gradient[support], 0.25))
    selected = support & (gradient <= threshold)
    if int(selected.sum()) < 16:
        return None
    center = rgb[1:-1, 1:-1]
    neighbor_mean = (
        rgb[:-2, 1:-1]
        + rgb[2:, 1:-1]
        + rgb[1:-1, :-2]
        + rgb[1:-1, 2:]
    ) / 4.0
    residual = (center - neighbor_mean)[selected].reshape(-1)
    median = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median)))
    sigma = 1.4826 * mad / math.sqrt(1.25)
    return sigma, int(selected.sum())


def training_noise_inventory(
    rows: list[dict[str, str]], manifest: Path
) -> dict[str, Any]:
    dataset_root = manifest.parent
    estimates: list[dict[str, Any]] = []
    for row in rows:
        if row["future_split"] != "TRAIN":
            continue
        image, valid, _class_id, points = load_train_sample(dataset_root, row)
        result = robust_smooth_region_sigma(image, valid, polygon_mask(points))
        if result is None:
            continue
        sigma, selected_pixels = result
        estimates.append(
            {
                "source": row["source_file"],
                "label": row["label"],
                "sigma": sigma,
                "selected_pixels": selected_pixels,
            }
        )
    require(len(estimates) >= 2200, "Too few TRAIN images supported the noise estimate")
    values = np.asarray([item["sigma"] for item in estimates], dtype=np.float64)
    q25 = float(np.quantile(values, 0.25))
    q75 = float(np.quantile(values, 0.75))
    selected_sigma = int(np.clip(np.ceil(q75), 1, 8))

    def grouped_summary(field: str) -> dict[str, Any]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for item in estimates:
            grouped[str(item[field])].append(float(item["sigma"]))
        return {
            key: {
                "samples": len(group),
                "median_sigma_uint8": float(np.median(group)),
                "q25_sigma_uint8": float(np.quantile(group, 0.25)),
                "q75_sigma_uint8": float(np.quantile(group, 0.75)),
            }
            for key, group in sorted(grouped.items())
        }

    return {
        "selection_role": "TRAIN_ONLY",
        "train_rows_considered": sum(row["future_split"] == "TRAIN" for row in rows),
        "train_images_with_estimate": len(estimates),
        "validation_images_read_for_selection": 0,
        "final_event_images_read_for_selection": 0,
        "estimator": (
            "MAD-corrected four-neighbor residual on the smoothest 25% of "
            "3x3-interior alpha-valid building pixels in each R160 TRAIN image"
        ),
        "distribution_sigma_uint8": {
            "minimum": float(values.min()),
            "q25": q25,
            "median": float(np.median(values)),
            "q75": q75,
            "maximum": float(values.max()),
        },
        "selection_rule": "ceiling of TRAIN q75 robust smooth-region sigma, clipped to [1,8] uint8",
        "selected_sigma_uint8": selected_sigma,
        "by_source": grouped_summary("source"),
        "by_class": grouped_summary("label"),
    }


def visual_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["future_split"] == "TRAIN":
            grouped[(row["source_file"], row["class_id"])].append(row)
    require(len(grouped) == 19, "Expected 19 available TRAIN source/class cells")
    selected = [sorted(grouped[key], key=lambda item: item["sample_id"])[0] for key in sorted(grouped)]
    selected_ids = {row["sample_id"] for row in selected}
    extra = sorted(
        [
            row
            for row in rows
            if row["future_split"] == "TRAIN"
            and row["label"] == "destroyed"
            and row["sample_id"] not in selected_ids
        ],
        key=lambda item: item["sample_id"],
    )
    require(bool(extra), "No additional destroyed TRAIN sample exists")
    selected.append(extra[0])
    return selected


def overlay_tile(
    image: np.ndarray, points: np.ndarray, class_id: int, caption: str, size: int = 176
) -> Image.Image:
    base = Image.fromarray(image, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    color = CLASS_COLORS[class_id]
    draw.polygon([tuple(point) for point in points], fill=(*color, 46), outline=(*color, 255), width=2)
    base = Image.alpha_composite(base, overlay).convert("RGB")
    canvas = Image.new("RGB", (size, size + 24), "white")
    canvas.paste(base.resize((size, size), Image.Resampling.BILINEAR), (0, 0))
    ImageDraw.Draw(canvas).text((4, size + 4), caption, fill="black", font=ImageFont.load_default())
    return canvas


def fixed_noise_view(
    profile: dict[str, Any], image: np.ndarray, valid: np.ndarray, sample_id: str
) -> np.ndarray:
    rng = deterministic_rng(profile, sample_id, 0, "visual_pixels")
    return apply_gaussian_noise(image, valid, int(profile["sigma_uint8"]), rng)


def create_visual(config: dict[str, Any], rows: list[dict[str, str]], manifest: Path) -> list[str]:
    profiles = config["profiles"]
    selected = visual_rows(rows)
    columns = ("control", "horizontal flip", "vertical flip", "safe rotation +3°", "Gaussian noise")
    tile_width, tile_height, label_width, header_height = 176, 200, 220, 46
    sheet = Image.new(
        "RGB",
        (label_width + tile_width * len(columns), header_height + tile_height * len(selected)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, column in enumerate(columns):
        draw.text((label_width + index * tile_width + 4, 16), column, fill="black", font=font)
    sample_ids: list[str] = []
    for row_index, row in enumerate(selected):
        sample_ids.append(row["sample_id"])
        image, valid, class_id, points = load_train_sample(manifest.parent, row)
        variants: list[tuple[np.ndarray, np.ndarray, str]] = [(image, points, "unchanged")]
        h_image = np.ascontiguousarray(np.fliplr(image))
        h_valid = np.ascontiguousarray(np.fliplr(valid))
        h_image[~h_valid] = 0
        h_points = points.copy()
        h_points[:, 0] = 160.0 - h_points[:, 0]
        variants.append((h_image, h_points, "exact H"))
        v_image = np.ascontiguousarray(np.flipud(image))
        v_valid = np.ascontiguousarray(np.flipud(valid))
        v_image[~v_valid] = 0
        v_points = points.copy()
        v_points[:, 1] = 160.0 - v_points[:, 1]
        variants.append((v_image, v_points, "exact V"))
        matrix, scale = rotation_matrix(160, 3.0)
        r_image = cv2.warpAffine(
            image,
            matrix,
            (160, 160),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        r_valid = cv2.warpAffine(
            valid.astype(np.uint8),
            matrix,
            (160, 160),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)
        r_image[~r_valid] = 0
        variants.append((r_image, transform_points(points, matrix), f"+3°, scale {scale:.3f}"))
        noise_profile = profiles["Y8-UAV-A07-GAUSSIAN-R160"]
        variants.append(
            (
                fixed_noise_view(noise_profile, image, valid, row["sample_id"]),
                points,
                f"σ={noise_profile['sigma_uint8']}/255",
            )
        )
        y = header_height + row_index * tile_height
        draw.multiline_text(
            (4, y + 54),
            f"{row['source_file'][:22]}\n{row['label']}\n{row['sample_id'][:10]}",
            fill="black",
            font=font,
            spacing=3,
        )
        for column_index, (variant_image, variant_points, caption) in enumerate(variants):
            sheet.paste(
                overlay_tile(variant_image, variant_points, class_id, caption),
                (label_width + column_index * tile_width, y),
            )
    output = project_path(config["audit"]["local_visual"])
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    return sample_ids


def parameter_distribution(
    profiles: dict[str, Any], rows: list[dict[str, str]]
) -> dict[str, Any]:
    train = [row for row in rows if row["future_split"] == "TRAIN"]
    epochs = (0, 1, 7)
    flips: list[dict[str, bool]] = []
    rotations: list[dict[str, Any]] = []
    noise: list[dict[str, Any]] = []
    for epoch in epochs:
        for row in train:
            sample_id = row["sample_id"]
            flips.append(flip_parameters(profiles["Y8-UAV-A01-FLIPS-HV-R160"], sample_id, epoch))
            rotations.append(rotation_parameters(profiles["Y8-UAV-A01-ROT3-R160"], sample_id, epoch))
            noise.append(noise_parameters(profiles["Y8-UAV-A07-GAUSSIAN-R160"], sample_id, epoch))
    rotation_angles = np.asarray([item["angle_degrees"] for item in rotations if item["applied"]])
    return {
        "epochs": list(epochs),
        "draws_per_candidate": len(train) * len(epochs),
        "flips": {
            "horizontal_fraction": float(np.mean([item["horizontal"] for item in flips])),
            "vertical_fraction": float(np.mean([item["vertical"] for item in flips])),
            "identity_fraction": float(np.mean([not item["horizontal"] and not item["vertical"] for item in flips])),
        },
        "rotation": {
            "applied_fraction": float(np.mean([item["applied"] for item in rotations])),
            "minimum_applied_angle_degrees": float(rotation_angles.min()),
            "maximum_applied_angle_degrees": float(rotation_angles.max()),
            "minimum_scale": float(min(item["scale"] for item in rotations)),
        },
        "noise": {
            "applied_fraction": float(np.mean([item["applied"] for item in noise])),
            "sigma_values": sorted({int(item["sigma_uint8"]) for item in noise}),
        },
    }


def geometry_and_alpha_audit(
    config: dict[str, Any], rows: list[dict[str, str]], manifest: Path
) -> dict[str, Any]:
    rotation_profile = config["profiles"]["Y8-UAV-A01-ROT3-R160"]
    noise_profile = config["profiles"]["Y8-UAV-A07-GAUSSIAN-R160"]
    train = [row for row in rows if row["future_split"] == "TRAIN"]
    rotation_clipped = 0
    flip_clipped = 0
    invalid_nonblack = 0
    noise_applied_samples = 0
    noise_changed_samples = 0
    noise_valid_pixels = 0
    noise_changed_pixels = 0
    noise_squared_error = 0.0
    noise_changed_by_class: dict[str, dict[str, int]] = defaultdict(
        lambda: {"samples": 0, "applied_samples": 0, "changed_samples": 0}
    )
    by_class: dict[str, dict[str, int]] = defaultdict(lambda: {"samples": 0, "rotation_clipped": 0})
    min_scale = 1.0
    min_polygon_area_ratio = 1.0
    for row in train:
        image, valid, _class_id, points = load_train_sample(manifest.parent, row)
        by_class[row["label"]]["samples"] += 1
        noise_changed_by_class[row["label"]]["samples"] += 1
        for axis in (0, 1):
            transformed = points.copy()
            transformed[:, axis] = 160.0 - transformed[:, axis]
            if bool(np.any(transformed < -1e-9) or np.any(transformed > 160.0 + 1e-9)):
                flip_clipped += 1
        original_area = float(cv2.contourArea(points.astype(np.float32)))
        for angle in (-3.0, 3.0):
            matrix, scale = rotation_matrix(160, angle)
            transformed = transform_points(points, matrix)
            clipped = bool(np.any(transformed < -1e-9) or np.any(transformed > 160.0 + 1e-9))
            if clipped:
                rotation_clipped += 1
                by_class[row["label"]]["rotation_clipped"] += 1
            transformed_area = float(cv2.contourArea(transformed.astype(np.float32)))
            min_scale = min(min_scale, scale)
            min_polygon_area_ratio = min(min_polygon_area_ratio, transformed_area / original_area)
            rotated = cv2.warpAffine(
                image,
                matrix,
                (160, 160),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            rotated_valid = cv2.warpAffine(
                valid.astype(np.uint8),
                matrix,
                (160, 160),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            ).astype(bool)
            rotated[~rotated_valid] = 0
            invalid_nonblack += int(np.count_nonzero(rotated[~rotated_valid]))
        parameters = noise_parameters(noise_profile, row["sample_id"], 0)
        if parameters["applied"]:
            noise_applied_samples += 1
            noise_changed_by_class[row["label"]]["applied_samples"] += 1
            rng = deterministic_rng(noise_profile, row["sample_id"], 0, "pixels")
            noisy = apply_gaussian_noise(image, valid, int(noise_profile["sigma_uint8"]), rng)
            changed = np.any(noisy != image, axis=2) & valid
            changed_count = int(changed.sum())
            noise_valid_pixels += int(valid.sum())
            noise_changed_pixels += changed_count
            difference = noisy.astype(np.float64) - image.astype(np.float64)
            noise_squared_error += float(np.square(difference[valid]).sum())
            if changed_count:
                noise_changed_samples += 1
                noise_changed_by_class[row["label"]]["changed_samples"] += 1
            invalid_nonblack += int(np.count_nonzero(noisy[~valid]))
    checks = {
        "all_2270_train_samples_audited": len(train) == 2270,
        "flip_polygon_clipping_zero": flip_clipped == 0,
        "rotation_polygon_clipping_zero_at_both_extremes": rotation_clipped == 0,
        "rotation_linear_scale_at_least_95pct": min_scale >= rotation_profile["minimum_linear_scale_retention"],
        "alpha_invalid_rgb_remains_black": invalid_nonblack == 0,
        "validation_not_loaded_for_geometry_or_alpha": True,
    }
    return {
        "status": "PASS" if all(checks.values()) else "BLOCKED",
        "train_samples": len(train),
        "flip_states_audited_per_sample": 2,
        "rotation_extreme_angles_audited_degrees": [-3.0, 3.0],
        "flip_clipped_polygon_count": flip_clipped,
        "rotation_clipped_polygon_count": rotation_clipped,
        "minimum_rotation_linear_scale": min_scale,
        "minimum_rotation_polygon_area_ratio": min_polygon_area_ratio,
        "invalid_rgb_nonblack_values": invalid_nonblack,
        "noise_epoch0_effect": {
            "applied_samples": noise_applied_samples,
            "applied_fraction": noise_applied_samples / len(train),
            "changed_samples": noise_changed_samples,
            "valid_pixels_in_applied_samples": noise_valid_pixels,
            "changed_valid_pixels": noise_changed_pixels,
            "changed_valid_pixel_fraction": noise_changed_pixels / noise_valid_pixels,
            "rgb_rmse_uint8_over_applied_valid_values": math.sqrt(
                noise_squared_error / (noise_valid_pixels * 3)
            ),
            "by_class": dict(sorted(noise_changed_by_class.items())),
        },
        "by_class": dict(sorted(by_class.items())),
        "checks": checks,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--noise-proposal-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = project_path(args.manifest)
    rows = read_csv(manifest)
    noise = training_noise_inventory(rows, manifest)
    if args.noise_proposal_only:
        logger.info(json.dumps(noise, indent=2, sort_keys=True))
        return

    config = json.loads(project_path(args.config).read_text(encoding="utf-8"))
    require(config["protocol_version"] == PROTOCOL_VERSION, "Protocol changed")
    require(config["status"] == "PREPARED_NO_TRAINING", "Preparation status changed")
    require(config["timing_epoch_authorized"] is False, "Timing was authorized silently")
    require(config["scientific_training_authorized"] is False, "Training was authorized silently")
    require(config["external_search_authorized"] is False, "External search was authorized silently")
    require(
        config["split_protocol_decision"]["status"] == "RESOLVED_BY_MIGUEL_RETAIN_FROZEN_WITHIN_SOURCE_SPLIT",
        "Frozen within-source split decision changed",
    )
    require(
        config["split_protocol_decision"]["decision"]
        == "retain the exact frozen 2270 TRAIN / 972 VALIDATION split; do not rebuild or remap roles",
        "Frozen split roles changed",
    )
    require(
        set(config["profiles"])
        == {
            "Y8-UAV-A01-FLIPS-HV-R160",
            "Y8-UAV-A01-ROT3-R160",
            "Y8-UAV-A07-GAUSSIAN-R160",
        },
        "Candidate set changed",
    )
    for profile in config["profiles"].values():
        validate_profile(profile)
    require(
        noise["selected_sigma_uint8"] == config["profiles"]["Y8-UAV-A07-GAUSSIAN-R160"]["sigma_uint8"],
        "Frozen Gaussian sigma no longer matches the TRAIN-only selection rule",
    )
    require(len(rows) == 3242, "Frozen R160 population changed")
    require(sum(row["future_split"] == "TRAIN" for row in rows) == 2270, "TRAIN count changed")
    require(sum(row["future_split"] == "VALIDATION" for row in rows) == 972, "VALIDATION count changed")
    require(all("Laura" not in row["event"] for row in rows), "Final event entered the manifest")
    require(
        sha256(manifest) == config["dataset"]["expected_materialized_manifest_sha256"],
        "R160 manifest hash changed",
    )

    geometry = geometry_and_alpha_audit(config, rows, manifest)
    distribution = parameter_distribution(config["profiles"], rows)
    sample_ids = create_visual(config, rows, manifest)
    checks = {
        "exactly_three_logical_candidates": len(config["profiles"]) == 3,
        "noise_level_selected_from_train_only": noise["validation_images_read_for_selection"] == 0,
        "geometry_and_alpha_gate": geometry["status"] == "PASS",
        "visual_uses_same_20_train_samples": len(sample_ids) == 20,
        "validation_augmentation_none": all(
            item["validation_augmentation"] == "none" for item in config["profiles"].values()
        ),
        "no_model_loaded": True,
        "no_epoch_started": True,
        "candidate_metrics_computed_zero": True,
        "final_event_references_zero": True,
        "external_access_zero": True,
    }
    visual_approved = config["owner_visual_review"]["status"] == "APPROVED"
    report = {
        "audit_id": config["audit_id"],
        "audit_date": "2026-08-21",
        "status": (
            "PASS_VISUAL_APPROVED_NO_TRAINING"
            if all(checks.values()) and visual_approved
            else "PASS_READY_FOR_MIGUEL_VISUAL_REVIEW"
            if all(checks.values())
            else "BLOCKED"
        ),
        "control": "Y8-UAV-R160",
        "scope": {
            "train": 2270,
            "validation": 972,
            "sources": 5,
            "classes": 4,
            "models_loaded": 0,
            "timing_epochs_run": 0,
            "scientific_epochs_run": 0,
            "candidate_metrics_computed": 0,
            "final_event_references": 0,
            "final_event_source_reads": 0,
            "external_searches": 0,
        },
        "candidates": list(config["profiles"]),
        "noise_train_only_selection": noise,
        "geometry_and_alpha": geometry,
        "parameter_distribution": distribution,
        "visual": {
            "role": "TRAIN_ONLY",
            "same_samples_for_all_candidates": True,
            "samples": len(sample_ids),
            "local_only_artifact": config["audit"]["local_visual"],
            "owner_visual_review": config["owner_visual_review"],
        },
        "split_protocol_decision": config["split_protocol_decision"],
        "checks": checks,
        "next_gate": config["next_gate"],
    }
    output = project_path(config["audit"]["sanitized_report"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(f"PASS: {output}")


if __name__ == "__main__":
    main()
