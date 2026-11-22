#!/usr/bin/env python3
"""Frozen TRAIN-only transforms requested by the UAV project advisor.

The module contains exactly three logical R160 candidates: independent
horizontal/vertical flips, a geometry-safe small rotation, and one mild
Gaussian-noise level. Random draws are keyed by protocol, variant, seed,
epoch, and sample ID so they do not depend on loader order.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

try:
    from ultralytics.data.augment import BaseTransform
except ImportError:  # The raster-preparation environment has no Ultralytics.
    class BaseTransform:  # type: ignore[no-redef]
        def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
            params = self.get_params(labels)
            labels = self.apply_image(labels, params)
            labels = self.apply_instances(labels, params)
            return self.apply_semantic(labels, params)

        def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
            return {}

        def apply_image(
            self, labels: dict[str, Any], params: Any = None
        ) -> dict[str, Any]:
            return labels

        def apply_instances(
            self, labels: dict[str, Any], params: Any = None
        ) -> dict[str, Any]:
            return labels

        def apply_semantic(
            self, labels: dict[str, Any], params: Any = None
        ) -> dict[str, Any]:
            return labels


PROTOCOL_VERSION = "Y8-UAV-ADVISOR-AUGMENTATIONS-R160-v1"
REGISTERED_SEEDS = (17, 29, 43, 59, 71)
VARIANT_IDS = {
    "Y8-UAV-A01-FLIPS-HV-R160",
    "Y8-UAV-A01-ROT3-R160",
    "Y8-UAV-A07-GAUSSIAN-R160",
}


class AdvisorAugmentationError(RuntimeError):
    """Raised when an advisor-candidate invariant changes."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AdvisorAugmentationError(message)


def sample_id_from_labels(labels: Mapping[str, Any]) -> str:
    sample_id = Path(str(labels["im_file"])).stem
    require(len(sample_id) == 64, f"Unexpected R160 sample ID: {sample_id}")
    try:
        int(sample_id, 16)
    except ValueError as error:
        raise AdvisorAugmentationError(
            f"Non-hexadecimal R160 sample ID: {sample_id}"
        ) from error
    return sample_id


def deterministic_rng(
    profile: Mapping[str, Any], sample_id: str, epoch: int, stream: str
) -> np.random.Generator:
    variant_id = str(profile["variant_id"])
    require(variant_id in VARIANT_IDS, f"Unregistered advisor variant: {variant_id}")
    require(epoch >= 0, "Advisor-augmentation epoch must be nonnegative")
    payload = (
        f"{PROTOCOL_VERSION}|{variant_id}|{int(profile['seed'])}|"
        f"{epoch}|{sample_id}|{stream}"
    )
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "big"))


def validate_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(profile)
    require(
        value.get("protocol_version") == PROTOCOL_VERSION,
        "Advisor transform protocol changed",
    )
    require(value.get("variant_id") in VARIANT_IDS, "Unknown advisor variant")
    require(
        value.get("seed") in REGISTERED_SEEDS,
        "Advisor transform seed is outside the registered screen/confirmation ladder",
    )
    require(value.get("application_scope") == "train_only", "Transform is not TRAIN-only")
    require(value.get("train_only") is True, "TRAIN-only flag changed")
    require(
        value.get("validation_augmentation") == "none",
        "VALIDATION augmentation was enabled",
    )
    require(value.get("input_size") == 160, "R160 control changed")

    family = value.get("family")
    if family == "a01_flips_hv_r160":
        require(value.get("horizontal_probability") == 0.5, "Horizontal flip probability changed")
        require(value.get("vertical_probability") == 0.5, "Vertical flip probability changed")
        require(value.get("interpolation") == "none", "Flips must be exact")
    elif family == "a01_safe_small_rotation_r160":
        require(value.get("application_probability") == 0.5, "Rotation probability changed")
        require(value.get("maximum_absolute_degrees") == 3.0, "Rotation angle changed")
        require(
            value.get("fit_mode") == "full_source_canvas_inside_output",
            "Rotation fit rule changed",
        )
        require(value.get("rgb_interpolation") == "bilinear", "Rotation RGB interpolation changed")
        require(value.get("mask_interpolation") == "nearest", "Rotation mask interpolation changed")
        require(value.get("minimum_linear_scale_retention") == 0.95, "Rotation scale guard changed")
    elif family == "a07_gaussian_noise_r160":
        require(value.get("application_probability") == 0.5, "Noise probability changed")
        sigma = value.get("sigma_uint8")
        require(isinstance(sigma, int) and 1 <= sigma <= 8, "Gaussian sigma is outside the mild safety band")
        require(value.get("noise_mean_uint8") == 0.0, "Gaussian mean changed")
        require(value.get("channel_sampling") == "independent", "Gaussian channel rule changed")
        require(value.get("pixel_scope") == "alpha_valid_rgb", "Gaussian validity scope changed")
        require(
            value.get("sigma_selection_rule")
            == "ceiling of TRAIN q75 robust smooth-region sigma, clipped to [1,8] uint8",
            "Gaussian TRAIN-only selection rule changed",
        )
    else:
        raise AdvisorAugmentationError(f"Unsupported advisor family: {family}")
    return value


def flip_parameters(
    profile: Mapping[str, Any], sample_id: str, epoch: int
) -> dict[str, bool]:
    value = validate_profile(profile)
    require(value["family"] == "a01_flips_hv_r160", "Not a flips profile")
    rng = deterministic_rng(value, sample_id, epoch, "parameters")
    return {
        "horizontal": bool(rng.random() < value["horizontal_probability"]),
        "vertical": bool(rng.random() < value["vertical_probability"]),
    }


def safe_rotation_scale(angle_degrees: float) -> float:
    """Return the largest common scale that keeps a rotated square inside itself."""

    angle = math.radians(abs(float(angle_degrees)))
    return 1.0 / (abs(math.cos(angle)) + abs(math.sin(angle)))


def rotation_matrix(size: int, angle_degrees: float) -> tuple[np.ndarray, float]:
    require(size > 0, "Rotation canvas must be positive")
    scale = safe_rotation_scale(angle_degrees)
    matrix = cv2.getRotationMatrix2D(
        (float(size) / 2.0, float(size) / 2.0),
        float(angle_degrees),
        scale,
    ).astype(np.float64)
    return matrix, scale


def rotation_parameters(
    profile: Mapping[str, Any], sample_id: str, epoch: int, size: int = 160
) -> dict[str, Any]:
    value = validate_profile(profile)
    require(value["family"] == "a01_safe_small_rotation_r160", "Not a rotation profile")
    rng = deterministic_rng(value, sample_id, epoch, "parameters")
    applied = bool(rng.random() < value["application_probability"])
    angle = (
        float(rng.uniform(-value["maximum_absolute_degrees"], value["maximum_absolute_degrees"]))
        if applied
        else 0.0
    )
    matrix, scale = rotation_matrix(size, angle)
    require(
        scale + 1e-12 >= value["minimum_linear_scale_retention"],
        "Rotation violates the frozen linear-scale guard",
    )
    return {"applied": applied, "angle_degrees": angle, "scale": scale, "matrix": matrix}


def noise_parameters(
    profile: Mapping[str, Any], sample_id: str, epoch: int
) -> dict[str, Any]:
    value = validate_profile(profile)
    require(value["family"] == "a07_gaussian_noise_r160", "Not a noise profile")
    rng = deterministic_rng(value, sample_id, epoch, "parameters")
    return {
        "applied": bool(rng.random() < value["application_probability"]),
        "sigma_uint8": int(value["sigma_uint8"]),
    }


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    homogeneous = np.concatenate(
        [values, np.ones((*values.shape[:-1], 1), dtype=np.float64)], axis=-1
    )
    return homogeneous @ np.asarray(matrix, dtype=np.float64).T


def update_instances_from_segments(
    labels: dict[str, Any], segments: np.ndarray
) -> dict[str, Any]:
    instances = labels["instances"]
    bboxes = np.stack(
        (
            segments[..., 0].min(axis=1),
            segments[..., 1].min(axis=1),
            segments[..., 0].max(axis=1),
            segments[..., 1].max(axis=1),
        ),
        axis=1,
    ).astype(np.float32)
    instances.convert_bbox("xyxy")
    instances.update(bboxes=bboxes, segments=segments.astype(np.float32))
    labels["instances"] = instances
    return labels


def apply_gaussian_noise(
    image: np.ndarray,
    valid: np.ndarray,
    sigma_uint8: int,
    rng: np.random.Generator,
) -> np.ndarray:
    require(image.dtype == np.uint8 and image.ndim == 3, "Gaussian input must be uint8 RGB")
    require(valid.shape == image.shape[:2], "Gaussian validity shape changed")
    result = image.astype(np.float64)
    noise = rng.normal(0.0, float(sigma_uint8), size=image.shape)
    result[valid] += noise[valid]
    result = np.clip(np.rint(result), 0, 255).astype(np.uint8)
    result[~valid] = 0
    return result


class FrozenFlipHVTransform(BaseTransform):
    def __init__(self, profile: Mapping[str, Any]) -> None:
        self.profile = validate_profile(profile)

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        height, width = labels["img"].shape[:2]
        require(height == width == 160, "Flips require the frozen R160 canvas")
        return {
            **flip_parameters(
                self.profile,
                sample_id_from_labels(labels),
                int(labels.get("_phase11_epoch", 0)),
            ),
            "size": width,
        }

    def apply_image(self, labels: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        image = labels["img"]
        if params["horizontal"]:
            image = np.fliplr(image)
        if params["vertical"]:
            image = np.flipud(image)
        labels["img"] = np.ascontiguousarray(image)
        return labels

    def apply_instances(self, labels: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        instances = labels["instances"]
        segments = instances.segments.copy()
        limit = 1.0 if instances.normalized else float(params["size"])
        if params["horizontal"]:
            segments[..., 0] = limit - segments[..., 0]
        if params["vertical"]:
            segments[..., 1] = limit - segments[..., 1]
        return update_instances_from_segments(labels, segments)

    def apply_semantic(self, labels: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        mask = labels.get("semantic_mask")
        if mask is not None:
            if params["horizontal"]:
                mask = np.fliplr(mask)
            if params["vertical"]:
                mask = np.flipud(mask)
            labels["semantic_mask"] = np.ascontiguousarray(mask)
        return labels


class FrozenSafeSmallRotationTransform(BaseTransform):
    def __init__(self, profile: Mapping[str, Any]) -> None:
        self.profile = validate_profile(profile)

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        height, width = labels["img"].shape[:2]
        require(height == width == 160, "Rotation requires the frozen R160 canvas")
        return rotation_parameters(
            self.profile,
            sample_id_from_labels(labels),
            int(labels.get("_phase11_epoch", 0)),
            width,
        )

    def apply_image(self, labels: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        if not params["applied"]:
            return labels
        image = labels["img"]
        labels["img"] = cv2.warpAffine(
            image,
            params["matrix"],
            (image.shape[1], image.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        return labels

    def apply_instances(self, labels: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        if not params["applied"]:
            return labels
        instances = labels["instances"]
        segments = instances.segments.copy().astype(np.float64)
        normalized = bool(instances.normalized)
        if normalized:
            segments *= 160.0
        segments = transform_points(segments, params["matrix"])
        if normalized:
            segments /= 160.0
        return update_instances_from_segments(labels, segments)

    def apply_semantic(self, labels: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        if not params["applied"]:
            return labels
        mask = labels.get("semantic_mask")
        if mask is not None:
            labels["semantic_mask"] = cv2.warpAffine(
                mask,
                params["matrix"],
                (mask.shape[1], mask.shape[0]),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255,
            )
        return labels


class FrozenGaussianNoiseTransform(BaseTransform):
    def __init__(self, profile: Mapping[str, Any]) -> None:
        self.profile = validate_profile(profile)

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        return {
            **noise_parameters(
                self.profile,
                sample_id_from_labels(labels),
                int(labels.get("_phase11_epoch", 0)),
            ),
            "sample_id": sample_id_from_labels(labels),
            "epoch": int(labels.get("_phase11_epoch", 0)),
        }

    def apply_image(self, labels: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        if not params["applied"]:
            return labels
        mask = labels.get("semantic_mask")
        require(mask is not None, "Gaussian noise requires alpha validity")
        valid = np.asarray(mask) == 0
        rng = deterministic_rng(
            self.profile, params["sample_id"], params["epoch"], "pixels"
        )
        labels["img"] = apply_gaussian_noise(
            np.asarray(labels["img"], dtype=np.uint8),
            valid,
            params["sigma_uint8"],
            rng,
        )
        return labels


def transform_for_profile(profile: Mapping[str, Any]) -> BaseTransform:
    value = validate_profile(profile)
    family = value["family"]
    if family == "a01_flips_hv_r160":
        return FrozenFlipHVTransform(value)
    if family == "a01_safe_small_rotation_r160":
        return FrozenSafeSmallRotationTransform(value)
    if family == "a07_gaussian_noise_r160":
        return FrozenGaussianNoiseTransform(value)
    raise AdvisorAugmentationError(f"Unsupported advisor family: {family}")
