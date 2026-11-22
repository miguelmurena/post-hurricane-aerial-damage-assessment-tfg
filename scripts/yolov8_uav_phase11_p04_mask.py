#!/usr/bin/env python3
"""Frozen Y8-UAV-P04-MASK preprocessing for the phase-11 YOLO loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw

try:
    from ultralytics.data.augment import BaseTransform
except ImportError:  # Keep transform-only unit tests independent of Ultralytics.
    class BaseTransform:  # type: ignore[no-redef]
        """Minimal fallback used only by transform unit tests."""

        def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
            return self.apply_image(labels)

        def apply_image(
            self, labels: dict[str, Any], params: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            return labels


PROTOCOL_VERSION = "Y8-UAV-P04-MASK-B00-96-v2"
VARIANT_ID = "Y8-UAV-P04-MASK"
CANONICAL_ALIAS = "Y8-UAV-P09-BLACK"
FAMILY = "p04_masked_building_b00"
FINAL_EVENT = "Hurricane Laura"
RENDER_SIZE = 96


class P04MaskError(RuntimeError):
    """Raised when a frozen P04 masking invariant changes."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise P04MaskError(message)


def validate_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed unless the runtime profile matches the registered treatment."""

    result = dict(profile)
    require(result.get("variant_id") == VARIANT_ID, "Unexpected P04 candidate")
    require(
        result.get("canonical_alias") == CANONICAL_ALIAS,
        "P04/P09 canonical alias changed",
    )
    require(
        result.get("protocol_version") == PROTOCOL_VERSION,
        "P04 mask protocol changed",
    )
    require(result.get("family") == FAMILY, "P04 mask family changed")
    require(
        result.get("application_scope") == "train_and_validation",
        "P04 mask must preprocess TRAIN and VALIDATION identically",
    )
    require(result.get("train_only") is False, "P04 mask became augmentation")
    require(
        result.get("validation_preprocessing") == "same deterministic transform",
        "P04 validation preprocessing changed",
    )
    require(
        result.get("pixel_application_stage")
        == "frozen B00 96x96 uint8 image before RGB/255 normalization",
        "P04 B00-isolation stage changed",
    )
    require(
        result.get("building_support") == "released polygon rasterized on B00 canvas",
        "P04 building support changed",
    )
    require(
        result.get("exterior_treatment") == "set every pixel outside the polygon to black",
        "P04 exterior treatment changed",
    )
    require(
        result.get("alpha_invalid_restoration") == "black after masking",
        "P04 alpha restoration changed",
    )
    return result


def building_mask_from_yolo_label(
    label_text: str, size: int = RENDER_SIZE
) -> np.ndarray:
    """Rasterize the exact released-polygon label frozen with B00."""

    lines = [line.strip() for line in label_text.splitlines() if line.strip()]
    require(len(lines) == 1, "P04 expects exactly one frozen YOLO label")
    tokens = lines[0].split()
    require(
        len(tokens) >= 7 and len(tokens) % 2 == 1,
        "P04 frozen YOLO polygon is malformed",
    )
    try:
        int(tokens[0])
        values = [float(value) for value in tokens[1:]]
    except ValueError as exc:
        raise P04MaskError("P04 frozen YOLO polygon is non-numeric") from exc
    normalized = list(zip(values[0::2], values[1::2]))
    require(
        len(normalized) >= 3
        and all(0.0 <= value <= 1.0 for point in normalized for value in point),
        "P04 frozen YOLO polygon is outside the B00 canvas",
    )
    mask_image = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask_image).polygon(
        [(x * size, y * size) for x, y in normalized], fill=1
    )
    mask = np.asarray(mask_image, dtype=bool)
    require(bool(mask.any()), "P04 polygon rasterized to zero pixels")
    return mask


def exact_label_path_from_image(image_path: str | Path) -> Path:
    """Map a frozen B00 image path to its paired YOLO label path."""

    path = Path(image_path)
    parts = list(path.parts)
    indices = [index for index, value in enumerate(parts) if value == "images"]
    require(bool(indices), "P04 image path has no frozen images directory")
    parts[indices[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def apply_masked_building(
    image: np.ndarray, valid: np.ndarray, building: np.ndarray
) -> np.ndarray:
    """Keep building RGB and replace all exterior and alpha-invalid RGB with black."""

    value = np.asarray(image)
    validity = np.asarray(valid, dtype=bool)
    support = np.asarray(building, dtype=bool)
    require(
        value.dtype == np.uint8 and value.ndim == 3 and value.shape[2] == 3,
        "P04 B00 input must be uint8 RGB",
    )
    require(validity.shape == value.shape[:2], "P04 validity shape changed")
    require(support.shape == value.shape[:2], "P04 building-mask shape changed")
    require(bool(validity.any()), "P04 sample has no alpha-valid pixels")
    require(bool((validity & support).any()), "P04 building has no valid pixels")
    result = value.copy()
    result[~support] = 0
    result[~validity] = 0
    require(
        np.array_equal(result[validity & support], value[validity & support]),
        "P04 mask changed valid building RGB",
    )
    require(bool(np.all(result[~support] == 0)), "P04 exterior is not black")
    require(bool(np.all(result[~validity] == 0)), "P04 invalid RGB is not black")
    return np.ascontiguousarray(result)


class FrozenP04MaskTransform(BaseTransform):
    """Apply the deterministic masked-building treatment through the YOLO loader."""

    def __init__(self, profile: Mapping[str, Any]) -> None:
        self.profile = validate_profile(profile)
        self._building_mask_cache: dict[str, np.ndarray] = {}

    def exact_building_mask(self, labels: Mapping[str, Any]) -> np.ndarray:
        """Load the hash-frozen label instead of Ultralytics' float32 resampling."""

        image = np.asarray(labels["img"])
        height, width = image.shape[:2]
        require(
            height == width == RENDER_SIZE,
            "P04 exact-label mask requires the frozen 96x96 B00 canvas",
        )
        embedded = labels.get("_phase11_exact_yolo_label")
        if embedded is not None:
            require(isinstance(embedded, str), "P04 embedded label text is not text")
            return building_mask_from_yolo_label(embedded, size=height)
        image_path = labels.get("im_file")
        require(image_path is not None, "P04 loader sample has no image path")
        label_path = exact_label_path_from_image(str(image_path))
        cache_key = str(label_path)
        if cache_key not in self._building_mask_cache:
            require(label_path.is_file(), "P04 exact frozen label is missing")
            self._building_mask_cache[cache_key] = building_mask_from_yolo_label(
                label_path.read_text(encoding="utf-8"), size=height
            )
        return self._building_mask_cache[cache_key]

    def apply_image(
        self, labels: dict[str, Any], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        semantic = labels.get("semantic_mask")
        require(semantic is not None, "P04 mask requires UAV-P01 alpha validity")
        semantic = np.asarray(semantic)
        require(
            semantic.ndim == 2
            and set(int(item) for item in np.unique(semantic)) <= {0, 255},
            "P04 semantic validity is not binary",
        )
        building = self.exact_building_mask(labels)
        labels["img"] = apply_masked_building(
            np.asarray(labels["img"], dtype=np.uint8),
            semantic == 0,
            building,
        )
        labels["_phase11_parameters"] = {
            "variant_id": VARIANT_ID,
            "canonical_alias": CANONICAL_ALIAS,
            "building_pixels": int(building.sum()),
            "application_stage": "B00_96",
        }
        return labels
