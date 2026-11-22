#!/usr/bin/env python3
"""Frozen UAV-P03 median 3x3 preprocessing for phase 11.

Miguel approved the B00-isolated YOLO adaptation: OpenCV medianBlur with a
3x3 kernel is applied directly to the frozen 96x96 B00 uint8 image. Alpha-
invalid pixels are restored to black after filtering. Geometry, labels,
validity, resampling, padding, and split assignments therefore stay fixed.
"""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

try:
    from ultralytics.data.augment import BaseTransform
except ImportError:  # Static tests do not require Ultralytics.
    class BaseTransform:  # type: ignore[no-redef]
        """Small compatible fallback for transform-only tests."""

        def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
            return self.apply_image(labels)

        def apply_image(
            self, labels: dict[str, Any], params: Any = None
        ) -> dict[str, Any]:
            return labels


PROTOCOL_VERSION = "Y8-UAV-P03-MEDIAN3-B00-96-v1"
VARIANT_ID = "Y8-UAV-P03-MEDIAN3"
FAMILY = "p03_median3_b00"
FINAL_EVENT = "Hurricane Laura"


class P03Median3Error(RuntimeError):
    """Raised when a frozen P03 invariant changes."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise P03Median3Error(message)


def validate_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed unless runtime settings match Miguel's approved definition."""

    result = dict(profile)
    require(result.get("variant_id") == VARIANT_ID, "Unexpected P03 variant")
    require(
        result.get("protocol_version") == PROTOCOL_VERSION,
        "P03 protocol version changed",
    )
    require(result.get("family") == FAMILY, "P03 transform family changed")
    require(
        result.get("application_scope") == "train_and_validation",
        "P03 must preprocess TRAIN and VALIDATION identically",
    )
    require(result.get("train_only") is False, "P03 was changed into augmentation")
    require(
        result.get("validation_preprocessing") == "same deterministic transform",
        "P03 validation preprocessing changed",
    )
    require(result.get("library") == "OpenCV", "P03 library changed")
    require(result.get("function") == "cv2.medianBlur", "P03 function changed")
    require(result.get("kernel_size") == 3, "P03 kernel size changed")
    require(
        result.get("pixel_application_stage")
        == "frozen B00 96x96 uint8 image before RGB/255 normalization",
        "P03 B00-isolation stage changed",
    )
    require(
        result.get("filter_support")
        == "all B00 pixels including alpha-invalid black fill",
        "P03 filter support changed",
    )
    require(
        result.get("alpha_invalid_restoration") == "black after median filtering",
        "P03 alpha restoration changed",
    )
    return result


def apply_median3(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Apply OpenCV median 3x3 and restore UAV-P01 invalid black."""

    value = np.asarray(image)
    validity = np.asarray(valid, dtype=bool)
    require(
        value.dtype == np.uint8 and value.ndim == 3 and value.shape[2] == 3,
        "P03 B00 input must be uint8 with three channels",
    )
    require(validity.shape == value.shape[:2], "P03 validity shape changed")
    require(bool(validity.any()), "P03 sample has no alpha-valid pixels")
    result = cv2.medianBlur(np.ascontiguousarray(value), 3)
    require(result.shape == value.shape and result.dtype == np.uint8, "P03 OpenCV output changed")
    result = np.ascontiguousarray(result)
    result[~validity] = 0
    require(bool(np.all(result[~validity] == 0)), "P03 did not restore invalid black")
    return result


class FrozenP03Median3Transform(BaseTransform):
    """Apply deterministic P03 preprocessing through the YOLO loader."""

    def __init__(self, profile: Mapping[str, Any]) -> None:
        self.profile = validate_profile(profile)

    def apply_image(
        self, labels: dict[str, Any], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        semantic = labels.get("semantic_mask")
        require(semantic is not None, "P03 requires UAV-P01 alpha validity")
        semantic = np.asarray(semantic)
        require(
            semantic.ndim == 2
            and set(int(item) for item in np.unique(semantic)) <= {0, 255},
            "P03 semantic validity is not binary",
        )
        labels["img"] = apply_median3(
            np.asarray(labels["img"], dtype=np.uint8),
            semantic == 0,
        )
        labels["_phase11_parameters"] = {
            "variant_id": VARIANT_ID,
            "kernel_size": 3,
            "application_stage": "B00_96",
        }
        return labels
