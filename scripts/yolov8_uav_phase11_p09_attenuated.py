#!/usr/bin/env python3
"""Exact-label implementation of the frozen UAV-P09 exterior attenuation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

try:
    from scripts.yolov8_uav_phase11_frozen_transforms import (
        BaseTransform,
        attenuated_exterior,
    )
    from scripts.yolov8_uav_phase11_p04_mask import (
        building_mask_from_yolo_label,
        exact_label_path_from_image,
    )
except ImportError:  # Support ``python scripts/...py``.
    from yolov8_uav_phase11_frozen_transforms import (
        BaseTransform,
        attenuated_exterior,
    )
    from yolov8_uav_phase11_p04_mask import (
        building_mask_from_yolo_label,
        exact_label_path_from_image,
    )


VARIANT_ID = "Y8-UAV-P09-ATTENUATED"
PROTOCOL_VERSION = "Y8-UAV-P09-ATTENUATED-B00-96-v2"
FAMILY = "p09_exterior_attenuation_b00"
RENDER_SIZE = 96


class P09AttenuatedError(RuntimeError):
    """Raised when the candidate changes a frozen P09 invariant."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise P09AttenuatedError(message)


def validate_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed if the owner-approved P09 definition changes."""

    result = dict(profile)
    require(result.get("variant_id") == VARIANT_ID, "P09 candidate changed")
    require(
        result.get("protocol_version") == PROTOCOL_VERSION,
        "P09 transform protocol changed",
    )
    require(result.get("family") == FAMILY, "P09 transform family changed")
    require(
        float(result.get("exterior_multiplier", -1)) == 0.5,
        "P09 exterior multiplier changed",
    )
    require(
        result.get("application_scope") == "train_and_validation",
        "P09 application scope changed",
    )
    require(result.get("train_only") is False, "P09 became train-only")
    require(
        result.get("validation_preprocessing") == "same_deterministic_transform",
        "P09 validation preprocessing changed",
    )
    require(
        result.get("building_geometry_source") == "hash_frozen_yolo_label",
        "P09 building geometry source changed",
    )
    require(
        result.get("pixel_application_stage")
        == "frozen B00 96x96 uint8 image before RGB/255 normalization",
        "P09 pixel application stage changed",
    )
    require(
        result.get("alpha_invalid_restoration") == "black after attenuation",
        "P09 alpha restoration changed",
    )
    return result


class FrozenP09AttenuatedTransform(BaseTransform):
    """Attenuate only the exact-label exterior through the real YOLO loader."""

    def __init__(self, profile: Mapping[str, Any]) -> None:
        self.profile = validate_profile(profile)
        self._building_mask_cache: dict[str, np.ndarray] = {}

    def exact_building_mask(self, labels: Mapping[str, Any]) -> np.ndarray:
        image = np.asarray(labels["img"])
        height, width = image.shape[:2]
        require(
            height == width == RENDER_SIZE,
            "P09 exact-label mask requires the frozen 96x96 B00 canvas",
        )
        embedded = labels.get("_phase11_exact_yolo_label")
        if embedded is not None:
            require(isinstance(embedded, str), "P09 embedded label is not text")
            return building_mask_from_yolo_label(embedded, size=height)
        image_path = labels.get("im_file")
        require(image_path is not None, "P09 loader sample has no image path")
        label_path = exact_label_path_from_image(str(image_path))
        cache_key = str(label_path)
        if cache_key not in self._building_mask_cache:
            require(label_path.is_file(), "P09 exact frozen label is missing")
            self._building_mask_cache[cache_key] = building_mask_from_yolo_label(
                label_path.read_text(encoding="utf-8"), size=height
            )
        return self._building_mask_cache[cache_key]

    def apply_image(
        self, labels: dict[str, Any], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        semantic = labels.get("semantic_mask")
        require(semantic is not None, "P09 requires UAV-P01 alpha validity")
        semantic = np.asarray(semantic)
        require(
            semantic.ndim == 2
            and set(int(value) for value in np.unique(semantic)) <= {0, 255},
            "P09 semantic validity is not binary",
        )
        valid = semantic == 0
        building = self.exact_building_mask(labels)
        original = np.asarray(labels["img"], dtype=np.uint8)
        result = attenuated_exterior(original, valid, building, 0.5)
        require(
            np.array_equal(result[valid & building], original[valid & building]),
            "P09 changed exact-label building RGB",
        )
        require(bool(np.all(result[~valid] == 0)), "P09 invalid RGB is not black")
        labels["img"] = np.ascontiguousarray(result)
        labels["_phase11_parameters"] = {
            "variant_id": VARIANT_ID,
            "exterior_multiplier": 0.5,
            "building_geometry_source": "hash_frozen_yolo_label",
            "building_pixels": int(building.sum()),
        }
        return labels

