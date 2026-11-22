#!/usr/bin/env python3
"""Frozen UAV-P02 global auto-contrast transform for phase 11.

The native, UAV-P01-filled source crop determines the exact Pillow RGB
auto-contrast lookup tables.  The tables are then applied to the already
frozen B00 pixels so auto-contrast is the only changed variable: geometry,
resampling, padding, alpha validity, labels, and split assignments remain B00.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np

try:
    from ultralytics.data.augment import BaseTransform
except ImportError:  # The source-data audit does not need Ultralytics.
    class BaseTransform:  # type: ignore[no-redef]
        """Small compatible fallback for source-only tests."""

        def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
            return self.apply_image(labels)

        def apply_image(
            self, labels: dict[str, Any], params: Any = None
        ) -> dict[str, Any]:
            return labels


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_VERSION = "Y8-UAV-P02-AUTOCONTRAST-v1"
VARIANT_ID = "Y8-UAV-P02-AUTOCONTRAST"
FAMILY = "p02_global_autocontrast"
FINAL_EVENT = "Hurricane Laura"


class P02AutocontrastError(RuntimeError):
    """Raised when a frozen P02 invariant changes."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise P02AutocontrastError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def validate_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed unless the runtime profile matches Miguel's decision."""

    result = dict(profile)
    require(result.get("variant_id") == VARIANT_ID, "Unexpected P02 variant")
    require(
        result.get("protocol_version") == PROTOCOL_VERSION,
        "P02 protocol version changed",
    )
    require(result.get("family") == FAMILY, "P02 transform family changed")
    require(
        result.get("application_scope") == "train_and_validation",
        "P02 must preprocess TRAIN and VALIDATION identically",
    )
    require(result.get("train_only") is False, "P02 was changed into augmentation")
    require(
        result.get("validation_preprocessing") == "same deterministic transform",
        "P02 validation preprocessing changed",
    )
    require(
        result.get("histogram_stage")
        == "native released-polygon crop after UAV-P01 alpha-invalid black fill",
        "P02 histogram stage changed",
    )
    require(
        result.get("pixel_application_stage")
        == "frozen B00 96x96 RGB before RGB/255 normalization",
        "P02 B00-isolation stage changed",
    )
    require(result.get("cutoff") == 0, "P02 Pillow cutoff changed")
    require(result.get("ignore") is None, "P02 Pillow ignore rule changed")
    require(result.get("preserve_tone") is False, "P02 tone rule changed")
    require(
        result.get("alpha_invalid_restoration") == "black after lookup-table application",
        "P02 alpha restoration changed",
    )
    require(
        result.get("loader_channel_order") == "BGR with RGB lookup tables reversed",
        "P02 YOLO loader channel order changed",
    )
    return result


def pillow_rgb_autocontrast_luts(image: np.ndarray) -> np.ndarray:
    """Return Pillow-9.0.1-compatible cutoff=0 RGB auto-contrast LUTs."""

    value = np.asarray(image)
    require(
        value.dtype == np.uint8 and value.ndim == 3 and value.shape[2] == 3,
        "P02 native crop must be uint8 RGB",
    )
    luts = np.empty((3, 256), dtype=np.uint8)
    levels = np.arange(256, dtype=np.float64)
    for channel in range(3):
        histogram = np.bincount(value[..., channel].reshape(-1), minlength=256)
        present = np.flatnonzero(histogram)
        require(present.size > 0, "P02 native channel histogram is empty")
        low = int(present[0])
        high = int(present[-1])
        if high <= low:
            luts[channel] = np.arange(256, dtype=np.uint8)
            continue
        scale = 255.0 / (high - low)
        mapped = np.trunc(levels * scale - low * scale)
        luts[channel] = np.clip(mapped, 0, 255).astype(np.uint8)
    return luts


def apply_autocontrast_luts(
    image: np.ndarray, valid: np.ndarray, luts: np.ndarray
) -> np.ndarray:
    """Apply frozen per-channel LUTs and restore UAV-P01 invalid black."""

    value = np.asarray(image)
    validity = np.asarray(valid, dtype=bool)
    table = np.asarray(luts)
    require(
        value.dtype == np.uint8 and value.ndim == 3 and value.shape[2] == 3,
        "P02 B00 input must be uint8 RGB",
    )
    require(validity.shape == value.shape[:2], "P02 validity shape changed")
    require(table.shape == (3, 256) and table.dtype == np.uint8, "P02 LUT shape changed")
    result = np.empty_like(value)
    for channel in range(3):
        result[..., channel] = table[channel][value[..., channel]]
    result[~validity] = 0
    require(bool(np.all(result[~validity] == 0)), "P02 did not restore invalid black")
    return np.ascontiguousarray(result)


def registry_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class P02LUTRegistry:
    """Read the local source-derived LUT registry without opening GeoTIFFs."""

    def __init__(self, profile: Mapping[str, Any]) -> None:
        self.profile = validate_profile(profile)
        self.path = project_path(str(self.profile.get("lut_registry", "")))
        require(self.path.is_file(), f"P02 LUT registry is missing: {self.path}")
        expected_sha256 = str(self.profile.get("lut_registry_sha256", ""))
        if expected_sha256:
            require(
                registry_sha256(self.path) == expected_sha256,
                "P02 LUT registry SHA-256 changed",
            )
        with np.load(self.path, allow_pickle=False) as registry:
            require(
                str(registry["protocol_version"]) == PROTOCOL_VERSION,
                "P02 LUT registry protocol changed",
            )
            require(str(registry["variant_id"]) == VARIANT_ID, "P02 LUT registry variant changed")
            sample_ids = [str(value) for value in registry["sample_ids"]]
            luts = np.asarray(registry["luts"], dtype=np.uint8)
            require(luts.shape == (len(sample_ids), 3, 256), "P02 LUT registry shape changed")
            require(len(sample_ids) == len(set(sample_ids)), "P02 LUT registry has duplicate samples")
            self.materialized_manifest_sha256 = str(
                registry["materialized_manifest_sha256"]
            )
        self._luts = {
            sample_id: np.ascontiguousarray(luts[index])
            for index, sample_id in enumerate(sample_ids)
        }

    def luts_for(self, sample_id: str) -> np.ndarray:
        require(sample_id in self._luts, f"P02 LUT is missing for sample {sample_id}")
        return self._luts[sample_id]

    def __len__(self) -> int:
        return len(self._luts)


class FrozenP02AutocontrastTransform(BaseTransform):
    """Apply the source-derived deterministic LUT through the YOLO loader."""

    def __init__(self, profile: Mapping[str, Any]) -> None:
        self.profile = validate_profile(profile)
        self.registry = P02LUTRegistry(self.profile)

    def apply_image(
        self, labels: dict[str, Any], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        sample_id = Path(str(labels.get("im_file", ""))).stem
        require(len(sample_id) == 64, f"Unexpected P02 sample ID: {sample_id}")
        semantic = labels.get("semantic_mask")
        require(semantic is not None, "P02 requires UAV-P01 alpha validity")
        semantic = np.asarray(semantic)
        require(
            semantic.ndim == 2
            and set(int(item) for item in np.unique(semantic)) <= {0, 255},
            "P02 semantic validity is not binary",
        )
        labels["img"] = apply_autocontrast_luts(
            np.asarray(labels["img"], dtype=np.uint8),
            semantic == 0,
            self.registry.luts_for(sample_id)[::-1],
        )
        labels["_phase11_parameters"] = {
            "variant_id": VARIANT_ID,
            "sample_id": sample_id,
            "lut_registry": str(self.registry.path),
        }
        return labels
