#!/usr/bin/env python3
"""Audit Y8-UAV-P02-AUTOCONTRAST without loading a model or running an epoch."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont, ImageOps

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.data.build_yolov8_uav_master_manifest import alpha_band_index
from uavdamage.experiments.yolo.phase11.prepare_yolov8_uav_phase11_registry import (
    baseline_building_mask,
    bounds_from_master,
)
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p02_autocontrast import (
    FINAL_EVENT,
    PROTOCOL_VERSION,
    VARIANT_ID,
    apply_autocontrast_luts,
    pillow_rgb_autocontrast_luts,
    registry_sha256,
    validate_profile,
)

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p02_autocontrast.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
PIL_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
CLASS_COLORS = {
    "no damage": (55, 126, 184),
    "minor damage": (230, 159, 0),
    "major damage": (213, 94, 0),
    "destroyed": (204, 18, 63),
}


class P02AuditError(RuntimeError):
    """Raised when a no-training P02 gate fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise P02AuditError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    require(bool(rows), f"Cannot write empty P02 audit CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    require(all(list(row) == fields for row in rows), "P02 audit CSV fields changed")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def numpy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def write_deterministic_registry(
    path: Path,
    sample_ids: Sequence[str],
    luts: np.ndarray,
    materialized_manifest_sha256: str,
) -> None:
    """Write a byte-stable NPZ so the ignored registry can be hash-pinned."""

    path.parent.mkdir(parents=True, exist_ok=True)
    entries = {
        "protocol_version.npy": numpy_bytes(np.asarray(PROTOCOL_VERSION)),
        "variant_id.npy": numpy_bytes(np.asarray(VARIANT_ID)),
        "materialized_manifest_sha256.npy": numpy_bytes(
            np.asarray(materialized_manifest_sha256)
        ),
        "sample_ids.npy": numpy_bytes(np.asarray(sample_ids, dtype="U64")),
        "luts.npy": numpy_bytes(np.asarray(luts, dtype=np.uint8)),
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, entries[name])


def quantiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    require(array.size > 0 and np.isfinite(array).all(), "Cannot summarize empty P02 values")
    return {
        "minimum": float(np.min(array)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "maximum": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def grouped_summary(records: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in sorted({str(record[field]) for record in records}):
        selected = [record for record in records if str(record[field]) == key]
        result[key] = {
            "samples": len(selected),
            "changed_samples": sum(bool(record["changed"]) for record in selected),
            "changed_valid_pixel_fraction": quantiles(
                [float(record["changed_valid_pixel_fraction"]) for record in selected]
            ),
            "changed_valid_building_pixel_fraction": quantiles(
                [
                    float(record["changed_valid_building_pixel_fraction"])
                    for record in selected
                ]
            ),
            "mean_absolute_rgb_difference": quantiles(
                [float(record["mean_absolute_rgb_difference"]) for record in selected]
            ),
            "luminance_std_delta": quantiles(
                [float(record["luminance_std_delta"]) for record in selected]
            ),
            "channel_extreme_fraction_delta": quantiles(
                [float(record["channel_extreme_fraction_delta"]) for record in selected]
            ),
        }
    return result


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["candidate_id"] == VARIANT_ID, "Wrong active P02 candidate")
    require(
        config["status"] == "NO_TRAINING_CANDIDATE_AUDIT_AUTHORIZED",
        "P02 audit scope changed",
    )
    require(config["historical_order_approved"] is True, "Historical P02 order is not approved")
    require(
        config["b00_isolation_adaptation_approved"] is True,
        "B00 isolation adaptation is not approved",
    )
    require(config["timing_epoch_authorized"] is False, "Timing epoch was authorized silently")
    require(
        config["scientific_training_authorized"] is False,
        "Scientific P02 training was authorized silently",
    )
    require(config["candidate_metrics_may_be_viewed"] is False, "Candidate metrics may be viewed")
    require(
        config["next_candidate_preparation_authorized"] is False,
        "Next-candidate preparation was authorized silently",
    )
    validate_profile(config["profile"])
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    require(
        state["current_candidate"]["logical_id"] == VARIANT_ID,
        "P02 is not the individual workflow's current candidate",
    )
    require(state["current_candidate"]["timing_epoch_authorized"] is False, "State authorizes timing")
    require(
        state["current_candidate"]["scientific_training_authorized"] is False,
        "State authorizes scientific training",
    )
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate is unlocked")
    return config


def load_inputs(
    config: Mapping[str, Any], data_root: Path
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]], Path, dict[str, Any]]:
    dataset = config["dataset"]
    manifest_path = project_path(dataset["materialized_manifest"])
    require(
        sha256_file(manifest_path) == dataset["expected_materialized_manifest_sha256"],
        "P02 materialized manifest changed",
    )
    rows = read_csv(manifest_path)
    counts = Counter(row["future_split"] for row in rows)
    require(counts == {"TRAIN": 2270, "VALIDATION": 972}, "P02 split counts changed")
    require(len(rows) == 3242, "P02 effective population changed")
    require(len({row["source_file"] for row in rows}) == 5, "P02 source count changed")
    require(
        len(
            {
                (row["source_file"], row["class_id"])
                for row in rows
                if row["future_split"] == "VALIDATION"
            }
        )
        == 20,
        "P02 validation source/class coverage changed",
    )
    require(all(row["event"] != FINAL_EVENT for row in rows), "Final event entered P02")
    require(all(row["augmentation_applied"] == "False" for row in rows), "P02 baseline contains augmentation")
    require(
        all(row["global_auto_contrast_applied"] == "False" for row in rows),
        "B00 materialization already contains auto-contrast",
    )
    require(all(row["median_3x3_applied"] == "False" for row in rows), "P03 entered P02")
    require(all(row["dark_rgb_validity_used"] == "False" for row in rows), "P00 entered P02")
    train = [row for row in rows if row["future_split"] == "TRAIN"]
    validation = [row for row in rows if row["future_split"] == "VALIDATION"]
    for field in ("sample_id", "building_id", "building_group_id", "split_group_id"):
        require(
            not {row[field] for row in train} & {row[field] for row in validation},
            f"P02 leakage in {field}",
        )
    master = {
        row["sample_id"]: row
        for row in read_csv(project_path(dataset["master_manifest"]))
    }
    require({row["sample_id"] for row in rows} <= master.keys(), "P02 sample missing from master")
    source_config = json.loads(
        project_path(dataset["master_manifest_config"]).read_text(encoding="utf-8")
    )
    require(len(source_config["sources"]) == 5, "P02 registered source count changed")
    for source in source_config["sources"]:
        require(source["event"] != FINAL_EVENT, "Final event entered P02 source registry")
        path = data_root / source["imagery_path"]
        require(path.is_file(), f"Missing local P02 source: {source['orthomosaic']}")
        require(
            path.stat().st_size == int(source["imagery_size_bytes"]),
            f"P02 source size changed: {source['orthomosaic']}",
        )
    summary = json.loads(project_path(dataset["dataset_summary"]).read_text(encoding="utf-8"))
    require(
        summary["core_dataset_fingerprint_sha256"]
        == dataset["expected_dataset_sha256"],
        "P02 dataset fingerprint changed",
    )
    require(
        summary["effective_assignment_fingerprint_sha256"]
        == dataset["expected_effective_assignment_sha256"],
        "P02 assignment fingerprint changed",
    )
    return rows, master, manifest_path.parent, source_config


def load_b00(
    row: Mapping[str, str], dataset_root: Path
) -> tuple[np.ndarray, np.ndarray]:
    image_path = dataset_root / row["image_path"]
    validity_path = dataset_root / row["validity_path"]
    label_path = dataset_root / row["label_path"]
    require(sha256_file(image_path) == row["image_file_sha256"], "B00 image file hash changed")
    require(sha256_file(validity_path) == row["validity_sha256"], "B00 validity hash changed")
    require(sha256_file(label_path) == row["label_sha256"], "B00 label hash changed")
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    valid = np.asarray(Image.open(validity_path).convert("L"), dtype=np.uint8) > 0
    require(image.shape == (96, 96, 3), "B00 RGB shape changed")
    require(valid.shape == (96, 96), "B00 validity shape changed")
    require(bool(np.all(image[~valid] == 0)), "B00 invalid RGB is not black")
    require(hashlib.sha256(image.tobytes()).hexdigest() == row["image_raw_sha256"], "B00 raw RGB hash changed")
    return image, valid


def native_crop(
    source: rasterio.io.DatasetReader, master: Mapping[str, str]
) -> tuple[np.ndarray, np.ndarray]:
    bounds = bounds_from_master(master)
    rgb = source.read([1, 2, 3], window=bounds.window()).transpose(1, 2, 0)
    alpha = source.read(alpha_band_index(source), window=bounds.window())
    rgb = np.asarray(rgb, dtype=np.uint8)
    valid = alpha > 0
    require(rgb.shape[:2] == valid.shape, "P02 native RGB/alpha shape changed")
    rgb[~valid] = 0
    return rgb, valid


def luminance(image: np.ndarray) -> np.ndarray:
    value = image.astype(np.float64)
    return 0.299 * value[..., 0] + 0.587 * value[..., 1] + 0.114 * value[..., 2]


def sample_record(
    row: Mapping[str, str],
    master: Mapping[str, str],
    b00: np.ndarray,
    valid: np.ndarray,
    candidate: np.ndarray,
    luts: np.ndarray,
) -> dict[str, Any]:
    changed = np.any(candidate != b00, axis=2) & valid
    building = baseline_building_mask(master).astype(bool) & valid
    require(bool(building.any()), "P02 building has no valid rendered pixels")
    valid_values_before = b00[valid]
    valid_values_after = candidate[valid]
    mean_abs = float(
        np.mean(np.abs(valid_values_after.astype(np.int16) - valid_values_before.astype(np.int16)))
    )
    before_luminance = luminance(b00)[valid]
    after_luminance = luminance(candidate)[valid]
    before_extremes = float(np.mean((valid_values_before == 0) | (valid_values_before == 255)))
    after_extremes = float(np.mean((valid_values_after == 0) | (valid_values_after == 255)))
    identity = np.arange(256, dtype=np.uint8)
    return {
        "sample_id": row["sample_id"],
        "source_file": row["source_file"],
        "event": row["event"],
        "label": row["label"],
        "future_split": row["future_split"],
        "valid_pixels": int(valid.sum()),
        "valid_building_pixels": int(building.sum()),
        "changed": bool(changed.any()),
        "changed_valid_pixels": int(changed.sum()),
        "changed_valid_pixel_fraction": float(changed.sum() / valid.sum()),
        "changed_valid_building_pixels": int(np.logical_and(changed, building).sum()),
        "changed_valid_building_pixel_fraction": float(
            np.logical_and(changed, building).sum() / building.sum()
        ),
        "mean_absolute_rgb_difference": mean_abs,
        "maximum_absolute_rgb_difference": int(
            np.max(
                np.abs(
                    valid_values_after.astype(np.int16)
                    - valid_values_before.astype(np.int16)
                )
            )
        ),
        "luminance_std_before": float(np.std(before_luminance)),
        "luminance_std_after": float(np.std(after_luminance)),
        "luminance_std_delta": float(np.std(after_luminance) - np.std(before_luminance)),
        "channel_extreme_fraction_before": before_extremes,
        "channel_extreme_fraction_after": after_extremes,
        "channel_extreme_fraction_delta": after_extremes - before_extremes,
        "identity_lut_channels": int(sum(np.array_equal(lut, identity) for lut in luts)),
        "invalid_rgb_nonblack_pixels": int(np.any(candidate[~valid] != 0, axis=1).sum()),
    }


def tile(image: np.ndarray, caption: str, color: tuple[int, int, int]) -> Image.Image:
    size = 128
    base = Image.fromarray(image, mode="RGB").resize((size, size), PIL_BILINEAR)
    canvas = Image.new("RGB", (size, size + 24), "white")
    canvas.paste(base, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, size - 1, size - 1), outline=color, width=2)
    draw.text((3, size + 4), caption[:24], fill="black", font=ImageFont.load_default())
    return canvas


def create_visual(
    path: Path,
    visual_rows: Sequence[Mapping[str, str]],
    images: Mapping[str, tuple[np.ndarray, np.ndarray]],
    effects: Mapping[str, Mapping[str, Any]],
) -> None:
    tile_width, tile_height = 128, 152
    label_width = 210
    header_height = 58
    columns = ("B00", "P02 auto-contrast", "absolute difference x4")
    canvas = Image.new(
        "RGB",
        (label_width + len(columns) * tile_width, header_height + len(visual_rows) * tile_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 8), "Y8-UAV-P02-AUTOCONTRAST - same 20 TRAIN buildings", fill="black", font=font)
    for index, column in enumerate(columns):
        draw.text((label_width + index * tile_width + 3, 36), column, fill="black", font=font)
    for row_index, row in enumerate(visual_rows):
        sample_id = row["sample_id"]
        b00, candidate = images[sample_id]
        effect = effects[sample_id]
        difference = np.clip(
            np.abs(candidate.astype(np.int16) - b00.astype(np.int16)) * 4,
            0,
            255,
        ).astype(np.uint8)
        color = CLASS_COLORS[row["label"]]
        row_tiles = (
            tile(b00, "B00", color),
            tile(candidate, f"changed={effect['changed_valid_pixel_fraction']:.1%}", color),
            tile(difference, f"mean abs={effect['mean_absolute_rgb_difference']:.1f}", color),
        )
        top = header_height + row_index * tile_height
        label = (
            f"{row['source_file'][:24]}\n{row['label']}\n{sample_id[:8]}"
        )
        draw.multiline_text((5, top + 38), label, fill="black", font=font, spacing=3)
        for column_index, value in enumerate(row_tiles):
            canvas.paste(value, (label_width + column_index * tile_width, top))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, required=True)
    return parser.parse_args()


def _write_audit_report(
    *,
    config, records, visual_rows, pillow_parity_failures, determinism_failures,
    registry_path, registry_hash, severe, elapsed, apply_seconds,
):
    """Save the transform audit, including repeatability checks and per-sample evidence."""
    report = {
        "audit_id": config["audit_id"],
        "candidate_id": VARIANT_ID,
        "control": config["control"],
        "audit_date": "2026-08-13",
        "status": "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        "definition": config["definition"],
        "scope": {
            "samples": len(records),
            "train": sum(record["future_split"] == "TRAIN" for record in records),
            "validation": sum(record["future_split"] == "VALIDATION" for record in records),
            "sources": len({record["source_file"] for record in records}),
            "classes": len({record["label"] for record in records}),
            "visual_train_samples": len(visual_rows),
        },
        "exactness": {
            "native_lut_pillow_parity_failures": pillow_parity_failures,
            "determinism_failures": determinism_failures,
            "b00_renderer_reused_bit_exact_before_lut": True,
            "b00_image_file_hashes_verified": len(records),
            "b00_validity_hashes_verified": len(records),
            "b00_label_hashes_verified": len(records),
            "lut_registry_samples": len(records),
            "lut_registry_size_bytes": registry_path.stat().st_size,
            "lut_registry_sha256": registry_hash,
        },
        "alpha_geometry_and_leakage": {
            "invalid_rgb_nonblack_pixels": 0,
            "validity_sidecars_changed": 0,
            "labels_changed": 0,
            "boxes_changed": 0,
            "masks_changed": 0,
            "building_exclusions": 0,
            "cross_role_sample_building_or_split_group_overlaps": 0,
            "augmentation_rows": 0,
            "final_event_references": 0,
            "final_event_source_reads": 0,
            "claim_boundary": "within-source development validation only",
        },
        "pixel_effect": {
            "changed_samples": sum(record["changed"] for record in records),
            "identity_samples": sum(not record["changed"] for record in records),
            "changed_valid_pixel_fraction": quantiles(
                [record["changed_valid_pixel_fraction"] for record in records]
            ),
            "changed_valid_building_pixel_fraction": quantiles(
                [record["changed_valid_building_pixel_fraction"] for record in records]
            ),
            "mean_absolute_rgb_difference": quantiles(
                [record["mean_absolute_rgb_difference"] for record in records]
            ),
            "luminance_std_delta": quantiles(
                [record["luminance_std_delta"] for record in records]
            ),
            "channel_extreme_fraction_delta": quantiles(
                [record["channel_extreme_fraction_delta"] for record in records]
            ),
            "severe_classes": {
                "samples": len(severe),
                "changed_valid_pixel_fraction": quantiles(
                    [record["changed_valid_pixel_fraction"] for record in severe]
                ),
                "changed_valid_building_pixel_fraction": quantiles(
                    [record["changed_valid_building_pixel_fraction"] for record in severe]
                ),
                "mean_absolute_rgb_difference": quantiles(
                    [record["mean_absolute_rgb_difference"] for record in severe]
                ),
                "luminance_std_delta": quantiles(
                    [record["luminance_std_delta"] for record in severe]
                ),
                "channel_extreme_fraction_delta": quantiles(
                    [record["channel_extreme_fraction_delta"] for record in severe]
                ),
            },
            "by_source": grouped_summary(records, "source_file"),
            "by_class": grouped_summary(records, "label"),
            "by_role": grouped_summary(records, "future_split"),
        },
        "cost": {
            "source_lut_and_full_static_audit_seconds": elapsed,
            "source_lut_and_full_static_audit_ms_per_sample": elapsed * 1000.0 / len(records),
            "lut_application_seconds_for_all_b00_samples": apply_seconds,
            "lut_application_microseconds_per_sample": apply_seconds * 1_000_000.0 / len(records),
            "shared_conservative_projection_minutes_30_epochs": config["cost"][
                "shared_conservative_projection_minutes_30_epochs"
            ],
            "candidate_timing_epoch_completed": False,
            "candidate_scientific_epoch_completed": False,
        },
        "evidence_reuse": {
            "shared_population_split_leakage_and_laura_gate": "REUSED_AFTER_FINGERPRINT_AND_CURRENT_STATE_VERIFICATION",
            "b00_seed_17_scientific_control": "REUSE_PLANNED_WITHOUT_RETRAINING_AFTER_TIMING_APPROVAL",
            "b00_variability_boundary": config["decision_gates"][
                "strong_improvement_equal_source_macro_f1_delta_strictly_greater_than"
            ],
            "historical_cnn_reject": "CONTEXT_ONLY_NOT_A_YOLO_RESULT",
            "old_combined_visual": "SUPERSEDED_FOR_P02_BY_APPROVED_NATIVE_HISTOGRAM_DEFINITION",
        },
        "artifacts": {
            "sanitized_report": config["audit"]["sanitized_report"],
            "local_lut_registry": config["audit"]["local_lut_registry"],
            "local_sample_audit": config["audit"]["local_sample_audit"],
            "local_visual": config["audit"]["local_visual"],
        },
        "prohibited_actions_confirmed": {
            "model_loaded": False,
            "epoch_started": False,
            "candidate_metrics_computed": False,
            "next_candidate_prepared": False,
            "download_or_install": False,
            "external_service_access": False,
        },
        "next_gate": "REQUEST_SEPARATE_AUTHORIZATION_FOR_EXACTLY_ONE_TIMING_EPOCH",
    }
    report_path = project_path(config["audit"]["sanitized_report"])
    write_json(report_path, report)
    logger.info(f"PASS: {report_path}")
    logger.info(f"P02 LUT registry SHA-256: {registry_hash}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_root = args.data_root.expanduser().resolve()
    require(data_root.is_dir(), f"P02 data root is missing: {data_root}")
    rows, master, dataset_root, source_config = load_inputs(config, data_root)
    shared = json.loads(
        project_path(config["shared_evidence"]["registry_preparation_report"]).read_text(
            encoding="utf-8"
        )
    )
    require(shared["status"] == "INDIVIDUAL_CANDIDATE_WORKFLOW_READY", "Shared phase-11 evidence is stale")
    require(shared["population"]["total"] == 3242, "Shared population changed")
    require(shared["leakage_and_final_event"]["cross_role_group_overlap"] == 0, "Shared leakage gate failed")
    require(shared["leakage_and_final_event"]["sealed_references"] == 0, "Shared Laura reference gate failed")
    require(shared["leakage_and_final_event"]["final_event_source_reads"] == 0, "Shared Laura read gate failed")

    visual_rows = read_csv(project_path(config["audit"]["visual_manifest"]))
    require(len(visual_rows) == 20, "P02 visual sample count changed")
    require(all(row["future_split"] == "TRAIN" for row in visual_rows), "P02 visual uses non-TRAIN data")
    visual_ids = {row["sample_id"] for row in visual_rows}
    require(visual_ids <= {row["sample_id"] for row in rows}, "P02 visual sample left the population")

    specs = {source["orthomosaic"]: source for source in source_config["sources"]}
    sources: dict[str, rasterio.io.DatasetReader] = {}
    records: list[dict[str, Any]] = []
    luts: list[np.ndarray] = []
    visual_images: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pillow_parity_failures = 0
    determinism_failures = 0
    start = time.perf_counter()
    apply_seconds = 0.0
    try:
        for index, row in enumerate(rows, start=1):
            source_file = row["source_file"]
            if source_file not in sources:
                sources[source_file] = rasterio.open(data_root / specs[source_file]["imagery_path"])
            source = sources[source_file]
            master_row = master[row["sample_id"]]
            require(master_row["event"] != FINAL_EVENT, "Laura entered a P02 source crop")
            raw, raw_valid = native_crop(source, master_row)
            tables = pillow_rgb_autocontrast_luts(raw)
            reference = np.asarray(
                ImageOps.autocontrast(
                    Image.fromarray(raw, mode="RGB"),
                    cutoff=0,
                    ignore=None,
                    preserve_tone=False,
                ),
                dtype=np.uint8,
            )
            raw_transformed = apply_autocontrast_luts(raw, raw_valid, tables)
            if not np.array_equal(raw_transformed, reference):
                pillow_parity_failures += 1
            b00, valid = load_b00(row, dataset_root)
            apply_start = time.perf_counter()
            candidate = apply_autocontrast_luts(b00, valid, tables)
            apply_seconds += time.perf_counter() - apply_start
            if not np.array_equal(candidate, apply_autocontrast_luts(b00, valid, tables)):
                determinism_failures += 1
            record = sample_record(row, master_row, b00, valid, candidate, tables)
            records.append(record)
            luts.append(tables)
            if row["sample_id"] in visual_ids:
                visual_images[row["sample_id"]] = (b00, candidate)
            if index % 250 == 0 or index == len(rows):
                logger.info(f"P02 no-training audit: {index}/{len(rows)}", extra={"flush": True})
    finally:
        for source in sources.values():
            source.close()
    elapsed = time.perf_counter() - start

    require(pillow_parity_failures == 0, "P02 LUTs do not match Pillow ImageOps.autocontrast")
    require(determinism_failures == 0, "P02 transform is not deterministic")
    require(all(record["invalid_rgb_nonblack_pixels"] == 0 for record in records), "P02 changed invalid black")
    require(len(records) == 3242 and len(luts) == 3242, "P02 did not audit every building")
    require(len(visual_images) == 20, "P02 did not render all visual samples")

    # Validate the configured root before writing the registry.
    project_path(config["audit"]["local_output_root"])
    registry_path = project_path(config["audit"]["local_lut_registry"])
    write_deterministic_registry(
        registry_path,
        [row["sample_id"] for row in rows],
        np.stack(luts, axis=0),
        config["dataset"]["expected_materialized_manifest_sha256"],
    )
    registry_hash = registry_sha256(registry_path)
    with np.load(registry_path, allow_pickle=False) as registry:
        require(str(registry["protocol_version"]) == PROTOCOL_VERSION, "Written P02 protocol changed")
        require(str(registry["variant_id"]) == VARIANT_ID, "Written P02 variant changed")
        require(registry["luts"].shape == (3242, 3, 256), "Written P02 LUT shape changed")
    write_csv(project_path(config["audit"]["local_sample_audit"]), records)
    effects = {record["sample_id"]: record for record in records}
    create_visual(
        project_path(config["audit"]["local_visual"]),
        visual_rows,
        visual_images,
        effects,
    )

    severe = [record for record in records if record["label"] in {"major damage", "destroyed"}]
    _write_audit_report(
        config=config,
        records=records,
        visual_rows=visual_rows,
        pillow_parity_failures=pillow_parity_failures,
        determinism_failures=determinism_failures,
        registry_path=registry_path,
        registry_hash=registry_hash,
        severe=severe,
        elapsed=elapsed,
        apply_seconds=apply_seconds,
    )


if __name__ == "__main__":
    main()
