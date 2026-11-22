#!/usr/bin/env python3
"""Frozen phase-11 transforms approved for no-training implementation audit.

The module contains the exact UAV-P09, UAV-A03, and UAV-A05 definitions that
Miguel approved on 2026-08-11.  Random parameters are derived from the
registered variant, seed, epoch, and sample ID so results do not depend on
sample order.  No transform consults validation labels or the sealed final
event.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    from ultralytics.data.augment import BaseTransform
    from ultralytics.utils.ops import resample_segments
except ImportError:  # The raster-preparation environment intentionally has no Ultralytics.
    class BaseTransform:  # type: ignore[no-redef]
        """Small compatible fallback used only by the no-training source audit."""

        def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
            params = self.get_params(labels)
            labels = self.apply_image(labels, params)
            labels = self.apply_instances(labels, params)
            return self.apply_semantic(labels, params)

        def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
            return {}

        def apply_image(self, labels: dict[str, Any], params: Any = None) -> dict[str, Any]:
            return labels

        def apply_instances(self, labels: dict[str, Any], params: Any = None) -> dict[str, Any]:
            return labels

        def apply_semantic(self, labels: dict[str, Any], params: Any = None) -> dict[str, Any]:
            return labels

    def resample_segments(segments: list[np.ndarray], n: int = 1000) -> list[np.ndarray]:  # type: ignore[no-redef]
        raise FrozenTransformError("Instance resampling requires the registered YOLOv8 environment")


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_VERSION = "Y8-UAV-P11-FROZEN-TRANSFORMS-v2"
R160_PROTOCOL_VERSION = "Y8-UAV-P11-R160-AUGMENTATIONS-v1"
FINAL_EVENT = "Hurricane Laura"
APPROVED_VARIANTS = {
    "Y8-UAV-P09-BLUR",
    "Y8-UAV-P09-ATTENUATED",
    "Y8-UAV-A03-CROP90",
    "Y8-UAV-A03-CROP80",
    "Y8-UAV-A05-SHADOW10-25",
    "Y8-UAV-A05-SHADOW25-50",
}
R160_APPROVED_VARIANTS = {
    "Y8-UAV-A03-CROP90-R160",
    "Y8-UAV-A05-SHADOW10-25-R160",
}
ALL_APPROVED_VARIANTS = APPROVED_VARIANTS | R160_APPROVED_VARIANTS
DIRECTIONS = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)


class FrozenTransformError(RuntimeError):
    """Raised when a frozen phase-11 transform invariant changes."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise FrozenTransformError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sample_id_from_labels(labels: Mapping[str, Any]) -> str:
    sample_id = Path(str(labels["im_file"])).stem
    require(len(sample_id) == 64, f"Unexpected phase-11 sample ID: {sample_id}")
    try:
        int(sample_id, 16)
    except ValueError as error:
        raise FrozenTransformError(f"Non-hexadecimal phase-11 sample ID: {sample_id}") from error
    return sample_id


def deterministic_rng(
    variant_id: str, seed: int, epoch: int, sample_id: str
) -> np.random.Generator:
    """Return an order-independent RNG for one variant/epoch/sample cell."""

    require(variant_id in ALL_APPROVED_VARIANTS, f"Unapproved phase-11 variant: {variant_id}")
    require(seed >= 0, "The phase-11 seed must be nonnegative")
    require(epoch >= 0, "The phase-11 epoch must be nonnegative")
    protocol = protocol_for_variant(variant_id)
    payload = f"{protocol}|{variant_id}|{seed}|{epoch}|{sample_id}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "big"))


def protocol_for_variant(variant_id: str) -> str:
    """Return the immutable RNG/cache namespace for one approved variant."""

    require(variant_id in ALL_APPROVED_VARIANTS, f"Unapproved phase-11 variant: {variant_id}")
    return R160_PROTOCOL_VERSION if variant_id.endswith("-R160") else PROTOCOL_VERSION


def polygon_is_convex(points: Any) -> bool:
    """Return whether a validated simple source polygon is convex."""

    values = [tuple(float(value) for value in point) for point in points]
    if len(values) > 1 and values[0] == values[-1]:
        values.pop()
    if len(values) < 3:
        return False
    signs: set[int] = set()
    for index in range(len(values)):
        left = values[index - 1]
        middle = values[index]
        right = values[(index + 1) % len(values)]
        cross = (middle[0] - left[0]) * (right[1] - middle[1]) - (
            middle[1] - left[1]
        ) * (right[0] - middle[0])
        if abs(cross) > 1e-12:
            signs.add(1 if cross > 0 else -1)
            if len(signs) > 1:
                return False
    return bool(signs)


def blurred_exterior(
    image: np.ndarray, valid: np.ndarray, building: np.ndarray, radius: float
) -> np.ndarray:
    """Apply the proposal-audited Pillow Gaussian exterior treatment."""

    blurred = np.asarray(
        Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=radius)),
        dtype=np.uint8,
    )
    result = image.copy()
    result[valid & ~building] = blurred[valid & ~building]
    result[~valid] = 0
    require(
        np.array_equal(result[valid & building], image[valid & building]),
        "P09 blur changed building pixels",
    )
    return result


def attenuated_exterior(
    image: np.ndarray, valid: np.ndarray, building: np.ndarray, multiplier: float
) -> np.ndarray:
    """Apply the proposal-audited round-to-nearest exterior attenuation."""

    result = image.copy()
    exterior = valid & ~building
    result[exterior] = (
        np.rint(result[exterior].astype(np.float64) * multiplier)
        .clip(0, 255)
        .astype(np.uint8)
    )
    result[~valid] = 0
    require(
        np.array_equal(result[valid & building], image[valid & building]),
        "P09 attenuation changed building pixels",
    )
    return result


def shadow_field(
    building: np.ndarray,
    coverage: float,
    angle_degrees: float,
    radius: float,
) -> tuple[np.ndarray, float]:
    """Build the approved single soft-edged linear half-plane shadow field."""

    require(bool(building.any()), "Shadow building mask is empty")
    yy, xx = np.indices(building.shape, dtype=np.float64)
    angle = math.radians(angle_degrees)
    projection = math.cos(angle) * xx + math.sin(angle) * yy
    tie_break = (
        np.arange(building.size, dtype=np.float64).reshape(building.shape) * 1e-9
    )
    ordered_projection = projection + tie_break
    building_values = np.sort(ordered_projection[building])
    target_pixels = min(
        len(building_values) - 1,
        max(1, int(round(coverage * len(building_values)))),
    )
    threshold = float(
        (building_values[target_pixels - 1] + building_values[target_pixels]) / 2.0
    )
    hard = ordered_projection <= threshold
    soft = np.asarray(
        Image.fromarray(hard.astype(np.uint8) * 255, mode="L").filter(
            ImageFilter.GaussianBlur(radius=radius)
        ),
        dtype=np.float64,
    ) / 255.0
    return soft, float(np.mean(hard[building]))


def apply_shadow(
    image: np.ndarray,
    valid: np.ndarray,
    field: np.ndarray,
    transmission: float,
) -> np.ndarray:
    """Apply one coherent shadow field and restore alpha-invalid RGB to black."""

    multiplier = 1.0 - (1.0 - transmission) * field
    result = (
        np.rint(image.astype(np.float64) * multiplier[..., None])
        .clip(0, 255)
        .astype(np.uint8)
    )
    result[~valid] = 0
    return result


def polygon_mask_from_labels(labels: Mapping[str, Any]) -> np.ndarray:
    """Rasterize the current released-polygon instance on the current canvas."""

    image = np.asarray(labels["img"])
    height, width = image.shape[:2]
    instances = labels.get("instances")
    require(instances is not None, "Phase-11 transform requires segmentation instances")
    require(instances.segments is not None and len(instances.segments) == 1, "Expected exactly one building polygon")
    points = np.asarray(instances.segments[0], dtype=np.float64).copy()
    if instances.normalized:
        points[..., 0] *= width
        points[..., 1] *= height
    mask_image = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask_image).polygon([tuple(point) for point in points], fill=1)
    mask = np.asarray(mask_image, dtype=bool)
    require(bool(mask.any()), "Released building polygon rasterized to zero pixels")
    return mask


def valid_mask_from_labels(labels: Mapping[str, Any]) -> np.ndarray:
    semantic = labels.get("semantic_mask")
    require(semantic is not None, "Phase-11 transform requires alpha validity")
    semantic = np.asarray(semantic)
    require(semantic.ndim == 2, "Alpha-validity mask must be two-dimensional")
    require(set(int(value) for value in np.unique(semantic)) <= {0, 255}, "Alpha-validity mask is not binary")
    valid = semantic == 0
    require(bool(valid.any()), "Phase-11 sample has no alpha-valid pixels")
    return valid


class FrozenP09ExteriorTransform(BaseTransform):
    """Apply one approved deterministic exterior-context treatment."""

    def __init__(self, profile: Mapping[str, Any]) -> None:
        self.profile = validate_profile(profile)
        self.variant_id = str(self.profile["variant_id"])

    def apply_image(
        self, labels: dict[str, Any], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        image = np.asarray(labels["img"], dtype=np.uint8)
        valid = valid_mask_from_labels(labels)
        building = polygon_mask_from_labels(labels)
        if self.variant_id == "Y8-UAV-P09-BLUR":
            result = blurred_exterior(image, valid, building, radius=3.0)
        elif self.variant_id == "Y8-UAV-P09-ATTENUATED":
            result = attenuated_exterior(image, valid, building, multiplier=0.5)
        else:  # pragma: no cover - guarded by validate_profile.
            raise FrozenTransformError(f"Unsupported UAV-P09 variant: {self.variant_id}")
        require(np.array_equal(result[valid & building], image[valid & building]), "UAV-P09 changed building pixels")
        require(bool(np.all(result[~valid] == 0)), "UAV-P09 did not restore invalid RGB to black")
        labels["img"] = np.ascontiguousarray(result)
        return labels


class FrozenA05ShadowTransform(BaseTransform):
    """Apply one approved train-only coherent cast-shadow augmentation."""

    def __init__(self, profile: Mapping[str, Any]) -> None:
        self.profile = validate_profile(profile)
        self.variant_id = str(self.profile["variant_id"])
        self.seed = int(self.profile["seed"])

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        epoch = int(labels.get("_phase11_epoch", 0))
        sample_id = sample_id_from_labels(labels)
        return a05_parameters(self.profile, sample_id, epoch)

    def apply_image(self, labels: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        if not params["applied"]:
            labels["_phase11_parameters"] = params
            return labels
        image = np.asarray(labels["img"], dtype=np.uint8)
        valid = valid_mask_from_labels(labels)
        building = polygon_mask_from_labels(labels) & valid
        require(bool(building.any()), "UAV-A05 has no alpha-valid building pixels")
        field, achieved = shadow_field(
            building,
            params["building_coverage"],
            params["direction_degrees"],
            params["gaussian_radius_px"],
        )
        result = apply_shadow(image, valid, field, params["transmission"])
        require(bool(np.all(result[~valid] == 0)), "UAV-A05 did not restore invalid RGB to black")
        labels["img"] = np.ascontiguousarray(result)
        labels["_phase11_parameters"] = {
            **params,
            "achieved_hard_building_coverage": achieved,
        }
        return labels


def a05_parameters(
    profile: Mapping[str, Any], sample_id: str, epoch: int
) -> dict[str, Any]:
    """Draw the exact frozen A05 parameters without depending on sample order."""

    frozen = validate_profile(profile)
    require(frozen["family"] == "a05_cast_shadow", "A05 draw received another family")
    rng = deterministic_rng(
        str(frozen["variant_id"]), int(frozen["seed"]), epoch, sample_id
    )
    applied = bool(rng.random() < 0.5)
    if not applied:
        return {"applied": False, "sample_id": sample_id, "epoch": epoch}
    coverage_low, coverage_high = frozen["building_coverage_uniform"]
    transmission_low, transmission_high = frozen["transmission_uniform"]
    radius_low, radius_high = frozen["gaussian_radius_px_uniform"]
    return {
        "applied": True,
        "sample_id": sample_id,
        "epoch": epoch,
        "direction_degrees": float(rng.uniform(0.0, 180.0)),
        "building_coverage": float(rng.uniform(coverage_low, coverage_high)),
        "transmission": float(rng.uniform(transmission_low, transmission_high)),
        "gaussian_radius_px": float(rng.uniform(radius_low, radius_high)),
    }


def validate_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed unless a runtime profile exactly matches an approved variant."""

    result = dict(profile)
    variant_id = str(result.get("variant_id", ""))
    require(variant_id in ALL_APPROVED_VARIANTS, f"Unapproved phase-11 variant: {variant_id}")
    require(
        result.get("protocol_version") == protocol_for_variant(variant_id),
        "Frozen transform protocol changed",
    )
    require(int(result.get("seed", -1)) == 17, "Initial phase-11 implementation seed changed")

    if variant_id == "Y8-UAV-P09-BLUR":
        require(result.get("family") == "p09_exterior_blur", "UAV-P09 blur family changed")
        require(float(result.get("gaussian_radius_px", -1)) == 3.0, "UAV-P09 blur radius changed")
        require(result.get("application_scope") == "train_and_validation", "UAV-P09 scope changed")
    elif variant_id == "Y8-UAV-P09-ATTENUATED":
        require(result.get("family") == "p09_exterior_attenuation", "UAV-P09 attenuation family changed")
        require(float(result.get("exterior_multiplier", -1)) == 0.5, "UAV-P09 multiplier changed")
        require(result.get("application_scope") == "train_and_validation", "UAV-P09 scope changed")
    elif variant_id in {
        "Y8-UAV-A03-CROP90",
        "Y8-UAV-A03-CROP80",
        "Y8-UAV-A03-CROP90-R160",
    }:
        expected_target = 0.8 if variant_id == "Y8-UAV-A03-CROP80" else 0.9
        expected_render_size = 160 if variant_id.endswith("-R160") else 96
        require(result.get("family") == "a03_adaptive_source_crop", "UAV-A03 family changed")
        require(float(result.get("target_retention", -1)) == expected_target, "UAV-A03 retention changed")
        require(int(result.get("render_size", -1)) == expected_render_size, "UAV-A03 render size changed")
        require(result.get("application_scope") == "train_only", "UAV-A03 scope changed")
        require(float(result.get("application_probability", -1)) == 1.0, "UAV-A03 probability changed")
        require(result.get("directions") == [list(value) for value in DIRECTIONS], "UAV-A03 directions changed")
        require(
            result.get("geometry_safety")
            == "largest integer prefix from zero for which every selectable step produces one valid non-self-intersecting polygon",
            "UAV-A03 single-polygon safety rule changed",
        )
    elif variant_id in {
        "Y8-UAV-A05-SHADOW10-25",
        "Y8-UAV-A05-SHADOW25-50",
        "Y8-UAV-A05-SHADOW10-25-R160",
    }:
        if variant_id == "Y8-UAV-A05-SHADOW10-25-R160":
            expected = ([0.1, 0.25], [0.7, 0.85], [10.0 / 3.0, 20.0 / 3.0])
        elif variant_id == "Y8-UAV-A05-SHADOW10-25":
            expected = ([0.1, 0.25], [0.7, 0.85], [2.0, 4.0])
        else:
            expected = ([0.25, 0.5], [0.55, 0.75], [3.0, 6.0])
        require(result.get("family") == "a05_cast_shadow", "UAV-A05 family changed")
        require(result.get("application_scope") == "train_only", "UAV-A05 scope changed")
        require(float(result.get("application_probability", -1)) == 0.5, "UAV-A05 probability changed")
        require(result.get("building_coverage_uniform") == expected[0], "UAV-A05 coverage changed")
        require(result.get("transmission_uniform") == expected[1], "UAV-A05 transmission changed")
        require(result.get("gaussian_radius_px_uniform") == expected[2], "UAV-A05 edge radius changed")
    return result


def transform_for_profile(profile: Mapping[str, Any]) -> BaseTransform | None:
    """Build the post-geometric transform, or None for source-window A03."""

    frozen = validate_profile(profile)
    family = frozen["family"]
    if family in {"p09_exterior_blur", "p09_exterior_attenuation"}:
        return FrozenP09ExteriorTransform(frozen)
    if family == "a05_cast_shadow":
        return FrozenA05ShadowTransform(frozen)
    if family == "a03_adaptive_source_crop":
        return None
    raise FrozenTransformError(f"Unsupported frozen phase-11 family: {family}")


def a03_cache_path(
    cache_root: str | Path, variant_id: str, epoch: int, sample_id: str
) -> Path:
    require(
        variant_id
        in {"Y8-UAV-A03-CROP90", "Y8-UAV-A03-CROP80", "Y8-UAV-A03-CROP90-R160"},
        "Invalid A03 cache variant",
    )
    require(epoch >= 0, "A03 cache epoch must be nonnegative")
    require(len(sample_id) == 64, "A03 cache sample ID is malformed")
    return Path(cache_root) / variant_id / f"epoch_{epoch:03d}" / f"{sample_id}.npz"


def write_a03_cache_item(
    cache_root: str | Path,
    variant_id: str,
    rendered: Mapping[str, Any],
) -> Path:
    """Write one ignored, reproducible A03 item for the YOLO-only environment."""

    parameters = rendered["parameters"]
    path = a03_cache_path(
        cache_root,
        variant_id,
        int(parameters["epoch"]),
        str(parameters["sample_id"]),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as existing:
            require(
                str(existing["protocol_version"]) == protocol_for_variant(variant_id),
                "Existing A03 cache protocol changed",
            )
            require(str(existing["variant_id"]) == variant_id, "Existing A03 cache variant changed")
            require(np.array_equal(existing["image"], rendered["image"]), "Existing A03 cache RGB differs")
            require(
                np.array_equal(existing["valid"].astype(bool), rendered["valid"]),
                "Existing A03 cache validity differs",
            )
            require(
                np.allclose(existing["normalized_polygon"], rendered["normalized_polygon"], atol=0.0),
                "Existing A03 cache polygon differs",
            )
        return path
    np.savez_compressed(
        path,
        protocol_version=np.asarray(protocol_for_variant(variant_id)),
        variant_id=np.asarray(variant_id),
        image=np.asarray(rendered["image"], dtype=np.uint8),
        valid=np.asarray(rendered["valid"], dtype=np.uint8),
        normalized_polygon=np.asarray(rendered["normalized_polygon"], dtype=np.float32),
        direction=np.asarray(parameters["direction"], dtype=np.int8),
        step_source_px=np.asarray(parameters["step_source_px"], dtype=np.int64),
        maximum_step_source_px=np.asarray(
            parameters["maximum_step_source_px"], dtype=np.int64
        ),
        selected_retention=np.asarray(parameters["selected_retention"], dtype=np.float64),
        retention_at_direction_maximum=np.asarray(
            parameters["retention_at_direction_maximum"], dtype=np.float64
        ),
        target_retention=np.asarray(parameters["target_retention"], dtype=np.float64),
        retention_only_maximum_step_source_px=np.asarray(
            parameters["retention_only_maximum_step_source_px"], dtype=np.int64
        ),
        topology_reduction_source_px=np.asarray(
            parameters["topology_reduction_source_px"], dtype=np.int64
        ),
    )
    return path


class FrozenA03CachedRenderer:
    """Read source-window renders prepared locally without adding a dependency."""

    def __init__(self, profile: Mapping[str, Any]) -> None:
        self.profile = validate_profile(profile)
        require(self.profile["family"] == "a03_adaptive_source_crop", "A03 cache received another family")
        self.variant_id = str(self.profile["variant_id"])
        self.target = float(self.profile["target_retention"])
        self.render_size = int(self.profile.get("render_size", 96))
        self.cache_root = Path(str(self.profile.get("source_window_cache_root", ""))).resolve()
        require(self.cache_root.is_dir(), f"A03 source-window cache is missing: {self.cache_root}")

    def close(self) -> None:
        return None

    def render(self, sample_id: str, epoch: int) -> dict[str, Any]:
        path = a03_cache_path(self.cache_root, self.variant_id, epoch, sample_id)
        require(path.is_file(), f"Missing registered A03 cache item: {path}")
        with np.load(path, allow_pickle=False) as item:
            require(
                str(item["protocol_version"])
                == protocol_for_variant(self.variant_id),
                "A03 cache protocol changed",
            )
            require(str(item["variant_id"]) == self.variant_id, "A03 cache variant changed")
            image = np.asarray(item["image"], dtype=np.uint8)
            valid = np.asarray(item["valid"], dtype=np.uint8).astype(bool)
            points = np.asarray(item["normalized_polygon"], dtype=np.float32)
            parameters = {
                "sample_id": sample_id,
                "epoch": epoch,
                "direction": [int(value) for value in item["direction"]],
                "step_source_px": int(item["step_source_px"]),
                "maximum_step_source_px": int(item["maximum_step_source_px"]),
                "selected_retention": float(item["selected_retention"]),
                "retention_at_direction_maximum": float(
                    item["retention_at_direction_maximum"]
                ),
                "target_retention": float(item["target_retention"]),
                "retention_only_maximum_step_source_px": int(
                    item["retention_only_maximum_step_source_px"]
                ),
                "topology_reduction_source_px": int(
                    item["topology_reduction_source_px"]
                ),
            }
        require(
            image.shape == (self.render_size, self.render_size, 3),
            "Cached A03 RGB shape changed",
        )
        require(
            valid.shape == (self.render_size, self.render_size),
            "Cached A03 validity shape changed",
        )
        require(points.ndim == 2 and points.shape[1] == 2, "Cached A03 polygon changed")
        require(bool(np.all(image[~valid] == 0)), "Cached A03 invalid RGB is not black")
        require(
            parameters["selected_retention"] + 1e-12 >= self.target,
            "Cached A03 retention violates the frozen target",
        )
        return {
            "image": image,
            "valid": valid,
            "normalized_polygon": points,
            "parameters": parameters,
        }


class FrozenA03SourceRenderer:
    """Render an approved train-only shifted source window from local GeoTIFFs."""

    def __init__(self, profile: Mapping[str, Any]) -> None:
        try:
            import rasterio
            try:
                from scripts.build_yolov8_uav_dataset import normalized_polygon
                from scripts.build_yolov8_uav_master_manifest import render_crop
                from scripts.prepare_yolov8_uav_phase11_parameter_proposals import (
                    maximum_safe_step,
                    safe_polygon_containment,
                    shifted_bounds,
                )
                from scripts.prepare_yolov8_uav_phase11_registry import (
                    bounds_from_master,
                    points_from_master,
                    render_validity,
                )
            except ImportError:  # Support ``python scripts/...py``.
                from build_yolov8_uav_dataset import normalized_polygon
                from build_yolov8_uav_master_manifest import render_crop
                from prepare_yolov8_uav_phase11_parameter_proposals import (
                    maximum_safe_step,
                    safe_polygon_containment,
                    shifted_bounds,
                )
                from prepare_yolov8_uav_phase11_registry import (
                    bounds_from_master,
                    points_from_master,
                    render_validity,
                )
        except ImportError as error:
            raise FrozenTransformError(
                "UAV-A03 source rendering needs the project's existing raster-preparation "
                "environment; no dependency was installed automatically"
            ) from error

        self.profile = validate_profile(profile)
        require(self.profile["family"] == "a03_adaptive_source_crop", "A03 renderer received another family")
        self.variant_id = str(self.profile["variant_id"])
        self.seed = int(self.profile["seed"])
        self.target = float(self.profile["target_retention"])
        self.render_size = int(self.profile.get("render_size", 96))
        expected_render_size = 160 if self.variant_id.endswith("-R160") else 96
        require(
            self.render_size == expected_render_size,
            "UAV-A03 render size changed",
        )
        self.data_root = Path(str(self.profile.get("source_data_root", ""))).expanduser().resolve()
        require(self.data_root.is_dir(), f"UAV-A03 local source root is missing: {self.data_root}")
        master_path = project_path(str(self.profile.get("master_manifest", "")))
        materialized_path = project_path(
            str(self.profile.get("materialized_manifest", ""))
        )
        source_config_path = project_path(str(self.profile.get("master_manifest_config", "")))
        require(master_path.is_file(), f"UAV-A03 master manifest is missing: {master_path}")
        require(
            materialized_path.is_file(),
            f"UAV-A03 effective manifest is missing: {materialized_path}",
        )
        require(source_config_path.is_file(), f"UAV-A03 source registry is missing: {source_config_path}")
        self.master = {row["sample_id"]: row for row in read_csv(master_path)}
        self.effective_roles = {
            row["sample_id"]: row["future_split"] for row in read_csv(materialized_path)
        }
        source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
        self.source_relative_paths: dict[str, str] = {}
        for source in source_config["sources"]:
            require(source["event"] != FINAL_EVENT, "Sealed final event entered the A03 source registry")
            self.source_relative_paths[source["orthomosaic"]] = source["imagery_path"]
        require(len(self.source_relative_paths) == 5, "Unexpected A03 development source count")
        self._rasterio = rasterio
        self._normalized_polygon = normalized_polygon
        self._render_crop = render_crop
        self._maximum_safe_step = maximum_safe_step
        self._safe_polygon_containment = safe_polygon_containment
        self._shifted_bounds = shifted_bounds
        self._bounds_from_master = bounds_from_master
        self._points_from_master = points_from_master
        self._render_validity = render_validity
        self._sources: dict[str, Any] = {}
        self._limits: dict[tuple[str, tuple[int, int]], tuple[int, float]] = {}
        self._retention_only_limits: dict[
            tuple[str, tuple[int, int]], tuple[int, float]
        ] = {}

    def close(self) -> None:
        for source in self._sources.values():
            source.close()
        self._sources.clear()

    def __del__(self) -> None:  # pragma: no cover - interpreter shutdown is environment-specific.
        try:
            self.close()
        except Exception:
            pass

    def _source(self, source_file: str) -> Any:
        require(source_file in self.source_relative_paths, f"Unregistered A03 source: {source_file}")
        if source_file not in self._sources:
            path = (self.data_root / self.source_relative_paths[source_file]).resolve()
            require(path.is_relative_to(self.data_root), "A03 source escaped the approved local data root")
            require(path.is_file(), f"A03 source image is missing: {path}")
            self._sources[source_file] = self._rasterio.open(path)
        return self._sources[source_file]

    def _maximum_step(
        self, sample_id: str, row: Mapping[str, str], direction: tuple[int, int]
    ) -> tuple[int, float]:
        key = (sample_id, direction)
        if key not in self._limits:
            retention_maximum, retention_at_maximum = self._maximum_safe_step(
                self._points_from_master(row),
                self._bounds_from_master(row),
                direction,
                self.target,
                int(row["raster_width"]),
                int(row["raster_height"]),
            )
            self._retention_only_limits[key] = (
                retention_maximum,
                retention_at_maximum,
            )
            points = self._points_from_master(row)
            baseline_bounds = self._bounds_from_master(row)
            topology_maximum = retention_maximum
            # The intersection of two convex polygons is convex and connected,
            # so only concave released polygons need an integer-prefix scan.
            if not polygon_is_convex(points):
                for step in range(retention_maximum + 1):
                    bounds = self._shifted_bounds(baseline_bounds, direction, step)
                    try:
                        self._normalized_polygon(points, bounds, self.render_size)
                    except Exception:
                        topology_maximum = step - 1
                        break
            require(topology_maximum >= 0, "A03 baseline polygon failed topology safety")
            baseline_area = self._safe_polygon_containment(points, baseline_bounds)
            safe_bounds = self._shifted_bounds(
                baseline_bounds, direction, topology_maximum
            )
            safe_retention = min(
                1.0,
                self._safe_polygon_containment(points, safe_bounds) / baseline_area,
            )
            require(
                safe_retention + 1e-12 >= self.target,
                "A03 topology safety violated its retention target",
            )
            self._limits[key] = (topology_maximum, safe_retention)
        return self._limits[key]

    def render(self, sample_id: str, epoch: int) -> dict[str, Any]:
        require(sample_id in self.master, f"A03 sample is absent from the master manifest: {sample_id}")
        row = self.master[sample_id]
        require(row["event"] != FINAL_EVENT, "Sealed final event entered an A03 render")
        require(
            self.effective_roles.get(sample_id) == "TRAIN",
            "A03 may only render effective TRAIN samples",
        )
        rng = deterministic_rng(self.variant_id, self.seed, epoch, sample_id)
        direction = DIRECTIONS[int(rng.integers(0, len(DIRECTIONS)))]
        maximum, retention_at_maximum = self._maximum_step(sample_id, row, direction)
        retention_only_maximum = self._retention_only_limits[(sample_id, direction)][0]
        step = int(rng.integers(0, maximum + 1))
        baseline_bounds = self._bounds_from_master(row)
        points_in_source = self._points_from_master(row)
        bounds = self._shifted_bounds(baseline_bounds, direction, step)
        baseline_area = self._safe_polygon_containment(points_in_source, baseline_bounds)
        selected_retention = min(
            1.0,
            self._safe_polygon_containment(points_in_source, bounds) / baseline_area,
        )
        require(
            selected_retention + 1e-12 >= self.target,
            "A03 selected step violates its frozen retention target",
        )
        source = self._source(row["source_file"])
        require(source.width == int(row["raster_width"]), "A03 raster width changed")
        require(source.height == int(row["raster_height"]), "A03 raster height changed")
        image = self._render_crop(source, bounds, self.render_size)
        valid = self._render_validity(source, bounds, self.render_size)
        try:
            points = self._normalized_polygon(points_in_source, bounds, self.render_size)
        except Exception as error:
            raise FrozenTransformError(
                f"A03 could not construct a valid clipped polygon for {sample_id}; "
                f"direction={direction}, step={step}, target={self.target}"
            ) from error
        require(
            image.shape == (self.render_size, self.render_size, 3),
            "A03 rendered an unexpected RGB shape",
        )
        require(
            valid.shape == (self.render_size, self.render_size),
            "A03 rendered an unexpected validity shape",
        )
        require(bool(np.all(image[~valid] == 0)), "A03 invalid RGB is not black")
        return {
            "image": image,
            "valid": valid,
            "normalized_polygon": np.asarray(points, dtype=np.float32),
            "parameters": {
                "sample_id": sample_id,
                "epoch": epoch,
                "direction": list(direction),
                "step_source_px": step,
                "maximum_step_source_px": maximum,
                "selected_retention": selected_retention,
                "retention_at_direction_maximum": retention_at_maximum,
                "target_retention": self.target,
                "retention_only_maximum_step_source_px": retention_only_maximum,
                "topology_reduction_source_px": retention_only_maximum - maximum,
            },
        }


def replace_instances_with_polygon(labels: dict[str, Any], points: np.ndarray) -> None:
    """Replace the single normalized YOLO instance after an A03 source render."""

    instances = labels.get("instances")
    require(instances is not None and len(instances) == 1, "A03 expected exactly one instance")
    require(points.ndim == 2 and points.shape[0] >= 3 and points.shape[1] == 2, "A03 polygon is malformed")
    segment_count = int(instances.segments.shape[1])
    segments = np.stack(resample_segments([points.astype(np.float32)], n=segment_count), axis=0)
    bboxes = np.asarray(
        [[points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()]],
        dtype=np.float32,
    )
    instances.convert_bbox("xyxy")
    instances.update(bboxes=bboxes, segments=segments)
    instances.normalized = True
    labels["instances"] = instances
