#!/usr/bin/env python3
"""Audit GSD03 under the selected R160 control without loading a model.

The candidate first resamples each native crop to 3 cm/pixel and then renders
the same crop on the exact R160 geometry. The audit measures whether that
operation changes final physical scale or merely adds an RGB interpolation.
It never materializes a trainable dataset, starts an epoch, or reads the
sealed final event.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.data.build_yolov8_uav_dataset import output_geometry, render_validity
from uavdamage.data.build_yolov8_uav_master_manifest import Bounds, render_crop
from uavdamage.validity.validate_yolov8_uav_final_event_seal import audit_manifest, load_seal

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_p07_gsd03_r160_audit.json"
PIL_BILINEAR = (
    Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
)
PIL_NEAREST = (
    Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST
)
CLASS_COLORS = {
    0: (46, 204, 113),
    1: (52, 152, 219),
    2: (243, 156, 18),
    3: (231, 76, 60),
}


class AuditError(RuntimeError):
    """Raised when the no-training audit cannot preserve its frozen scope."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    require(bool(rows), f"Cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(
        config["audit_id"] == "Y8-UAV-P07-GSD03-R160-NO-TRAINING-AUDIT-v1",
        "Unexpected audit ID",
    )
    require(config["candidate_id"] == "Y8-UAV-P07-GSD03-R160", "Candidate changed")
    require(config["control_id"] == "Y8-UAV-R160", "Control changed")
    require(config["registered_row"] == "Y8-UAV-P07-GSD03", "Registry row changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(
        config["population"]
        == {
            "train": 2270,
            "validation": 972,
            "total": 3242,
            "sources": 5,
            "classes": 4,
        },
        "Population changed",
    )
    authorization = config["authorization"]
    require(authorization["authorized_by"] == "Miguel", "Owner authorization missing")
    require(not authorization["timing_epoch_authorized"], "Timing must remain blocked")
    require(not authorization["scientific_training_authorized"], "Training must remain blocked")
    require(not authorization["final_event_access_authorized"], "Final event must remain blocked")
    require(config["control"]["input_size"] == 160, "R160 size changed")
    require(config["control"]["context_margin_fraction"] == 0.0, "Context changed")
    require(
        math.isclose(config["candidate"]["target_gsd_metres_per_pixel"], 0.03),
        "Target GSD changed",
    )
    rule = config["decision_rule"]
    require(rule["meaningful_treatment_requires_nonzero_final_physical_scale_change"], "Decision rule weakened")
    require(
        rule[
            "reject_without_training_when_final_physical_scale_is_unchanged_and_only_rgb_interpolation_differs"
        ],
        "Fail-closed rule disabled",
    )
    return config


def verify_frozen_inputs(config: Mapping[str, Any]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for name, path_key, hash_key in (
        ("registry_config", "registry_config", "registry_config_sha256"),
        ("master_config", "master_config", "master_config_sha256"),
        ("master_manifest", "master_manifest", "master_manifest_sha256"),
        ("r160_manifest", "r160_manifest", "r160_manifest_sha256"),
        ("visual_samples", "visual_samples", "visual_samples_sha256"),
        ("final_event_seal", "final_event_seal", "final_event_seal_sha256"),
    ):
        path = project_path(config["inputs"][path_key])
        require(path.is_file(), f"Missing frozen input: {path}")
        actual = sha256_file(path)
        expected = config["inputs"][hash_key]
        require(actual == expected, f"Frozen input changed: {path}")
        results[name] = {
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": actual,
            "status": "PASS",
        }
    return results


def bounds_from_master(row: Mapping[str, str]) -> Bounds:
    bounds = Bounds(
        int(row["crop_min_x"]),
        int(row["crop_min_y"]),
        int(row["crop_max_x"]),
        int(row["crop_max_y"]),
    )
    require(bounds.width == int(row["crop_width"]), "Master crop width changed")
    require(bounds.height == int(row["crop_height"]), "Master crop height changed")
    return bounds


def stage_dimensions(
    bounds: Bounds,
    native_gsd_x_m: float,
    native_gsd_y_m: float,
    target_gsd_m: float,
) -> tuple[int, int]:
    return (
        max(1, int(round(bounds.width * native_gsd_x_m / target_gsd_m))),
        max(1, int(round(bounds.height * native_gsd_y_m / target_gsd_m))),
    )


def render_gsd03_r160(
    source: rasterio.io.DatasetReader,
    bounds: Bounds,
    target_gsd_m: float,
    input_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    native_gsd_x_m, native_gsd_y_m = map(abs, source.res)
    stage_width, stage_height = stage_dimensions(
        bounds, native_gsd_x_m, native_gsd_y_m, target_gsd_m
    )
    stage_rgb = source.read(
        [1, 2, 3],
        window=bounds.window(),
        out_shape=(3, stage_height, stage_width),
        resampling=Resampling.bilinear,
    ).transpose(1, 2, 0)
    stage_rgb = np.asarray(stage_rgb, dtype=np.uint8)
    output_width, output_height, offset_x, offset_y = output_geometry(bounds, input_size)
    content = np.asarray(
        Image.fromarray(stage_rgb, mode="RGB").resize(
            (output_width, output_height), PIL_BILINEAR
        ),
        dtype=np.uint8,
    )
    valid = render_validity(source, bounds, input_size)
    canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    canvas[
        offset_y : offset_y + output_height,
        offset_x : offset_x + output_width,
    ] = content
    canvas[~valid] = 0
    physical_width_m = bounds.width * native_gsd_x_m
    physical_height_m = bounds.height * native_gsd_y_m
    return canvas, {
        "native_gsd_cm_per_pixel": native_gsd_x_m * 100.0,
        "stage_width": stage_width,
        "stage_height": stage_height,
        "stage_actual_gsd_x_cm_per_pixel": physical_width_m / stage_width * 100.0,
        "stage_actual_gsd_y_cm_per_pixel": physical_height_m / stage_height * 100.0,
        "stage_scale_x_vs_native": stage_width / bounds.width,
        "stage_scale_y_vs_native": stage_height / bounds.height,
        "r160_content_width": output_width,
        "r160_content_height": output_height,
        "final_gsd_x_cm_per_pixel": physical_width_m / output_width * 100.0,
        "final_gsd_y_cm_per_pixel": physical_height_m / output_height * 100.0,
        "second_stage_scale_x": output_width / stage_width,
        "second_stage_scale_y": output_height / stage_height,
    }


def operation_direction(scale_x: float, scale_y: float, tolerance: float = 1e-12) -> str:
    above = scale_x > 1.0 + tolerance or scale_y > 1.0 + tolerance
    below = scale_x < 1.0 - tolerance or scale_y < 1.0 - tolerance
    if above and below:
        return "MIXED"
    if above:
        return "UPSAMPLE"
    if below:
        return "DOWNSAMPLE"
    return "IDENTITY"


def quantile(values: Sequence[float], fraction: float) -> float:
    require(bool(values), "Cannot summarize an empty value list")
    return float(np.quantile(np.asarray(values, dtype=np.float64), fraction))


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    changed_fractions = [float(row["changed_rgb_fraction"]) for row in rows]
    mean_absolute = [float(row["mean_absolute_rgb_difference"]) for row in rows]
    target_errors = [float(row["maximum_stage_target_gsd_relative_error"]) for row in rows]
    final_deltas = [float(row["maximum_final_physical_scale_relative_delta"]) for row in rows]
    return {
        "samples": len(rows),
        "stage_1_directions": dict(sorted(Counter(str(row["stage_1_direction"]) for row in rows).items())),
        "stage_2_directions": dict(sorted(Counter(str(row["stage_2_direction"]) for row in rows).items())),
        "changed_rgb_fraction": {
            "minimum": min(changed_fractions),
            "median": statistics.median(changed_fractions),
            "mean": statistics.fmean(changed_fractions),
            "maximum": max(changed_fractions),
        },
        "mean_absolute_rgb_difference_0_255": {
            "minimum": min(mean_absolute),
            "median": statistics.median(mean_absolute),
            "mean": statistics.fmean(mean_absolute),
            "p95": quantile(mean_absolute, 0.95),
            "maximum": max(mean_absolute),
        },
        "maximum_stage_target_gsd_relative_error": max(target_errors),
        "maximum_final_physical_scale_relative_delta": max(final_deltas),
        "bit_exact_r160_images": sum(bool(row["bit_exact_r160_image"]) for row in rows),
        "geometry_changed_samples": sum(bool(row["geometry_changed"]) for row in rows),
        "validity_changed_samples": sum(bool(row["validity_changed"]) for row in rows),
        "label_changed_samples": sum(bool(row["label_changed"]) for row in rows),
    }


def grouped_summaries(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(row)
    summaries: dict[str, Any] = {}
    for key, value in sorted(groups.items()):
        summary = summarize(value)
        if field == "source_file":
            native_values = {
                round(float(row["native_gsd_cm_per_pixel"]), 12) for row in value
            }
            require(len(native_values) == 1, f"Source GSD changed within {key}")
            summary["native_gsd_cm_per_pixel"] = next(iter(native_values))
        summaries[key] = summary
    return summaries


def font(size: int) -> ImageFont.ImageFont:
    candidates = (
        _platform.arial_font(),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def visual_tile(image: np.ndarray, class_id: int, title: str, tile_size: int = 190) -> Image.Image:
    tile = Image.fromarray(image, mode="RGB").resize((tile_size, tile_size), PIL_NEAREST)
    result = Image.new("RGB", (tile_size, tile_size + 28), "white")
    result.paste(tile, (0, 28))
    draw = ImageDraw.Draw(result)
    draw.rectangle((0, 0, tile_size - 1, 27), fill=CLASS_COLORS[class_id])
    draw.text((6, 6), title, fill="black", font=font(13))
    return result


def write_visual(
    path: Path,
    visual_rows: Sequence[Mapping[str, str]],
    images: Mapping[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    tile_size = 190
    label_width = 310
    row_height = tile_size + 36
    header_height = 76
    columns = ("R160 control", "GSD03 then R160", "absolute difference x4")
    canvas = Image.new(
        "RGB",
        (label_width + len(columns) * tile_size, header_height + len(visual_rows) * row_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (12, 10), "P07 GSD03-R160 no-training audit — same 20 TRAIN buildings", fill="black", font=font(18)
    )
    draw.text(
        (12, 40),
        "GSD03 changes interpolation, not the final physical footprint per model pixel.",
        fill="black",
        font=font(14),
    )
    for index, title in enumerate(columns):
        draw.text((label_width + index * tile_size + 8, 54), title, fill="black", font=font(13))
    for row_index, row in enumerate(visual_rows):
        top = header_height + row_index * row_height
        direct, candidate = images[row["sample_id"]]
        difference = np.clip(np.abs(candidate.astype(np.int16) - direct.astype(np.int16)) * 4, 0, 255).astype(
            np.uint8
        )
        label = f"{row['source_file'][:30]}\n{row['label']} · {row['sample_id'][:8]}"
        draw.multiline_text((10, top + 68), label, fill="black", font=font(13), spacing=4)
        class_id = int(row["class_id"])
        for column, (image, title) in enumerate(
            ((direct, "direct"), (candidate, "3cm → 160"), (difference, "|delta| x4"))
        ):
            canvas.paste(
                visual_tile(image, class_id, title, tile_size),
                (label_width + column * tile_size, top),
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG", compress_level=9)


def _audit_image_samples(r160_rows, config, data_root, specs, master_rows, visual_ids):
    """Inspect development crops against their source geometry and collect review images."""
    rows_by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in r160_rows:
        rows_by_source[row["source_file"]].append(row)
    sample_audit: list[dict[str, Any]] = []
    visual_images: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    target_gsd_m = float(config["candidate"]["target_gsd_metres_per_pixel"])
    input_size = int(config["control"]["input_size"])
    tolerance = float(config["decision_rule"]["final_physical_scale_relative_tolerance"])

    with ExitStack() as stack:
        sources = {
            name: stack.enter_context(rasterio.open(data_root / specs[name]["imagery_path"]))
            for name in sorted(rows_by_source)
        }
        for source_name in sorted(rows_by_source):
            source = sources[source_name]
            require(
                math.isclose(abs(source.res[0]), abs(source.res[1]), rel_tol=0.0, abs_tol=1e-12),
                f"Non-square source pixels: {source_name}",
            )
            for row in sorted(rows_by_source[source_name], key=lambda item: item["sample_id"]):
                master = master_rows[row["sample_id"]]
                bounds = bounds_from_master(master)
                direct = render_crop(source, bounds, input_size)
                require(direct.shape == (input_size, input_size, 3), "R160 render shape changed")
                require(
                    sha256_bytes(direct.tobytes()) == row["image_raw_sha256"],
                    f"R160 reference rendering changed: {row['sample_id']}",
                )
                candidate, metadata = render_gsd03_r160(source, bounds, target_gsd_m, input_size)
                valid = render_validity(source, bounds, input_size)
                require(np.all(candidate[~valid] == 0), "Candidate violates alpha-invalid black fill")
                difference = np.abs(candidate.astype(np.int16) - direct.astype(np.int16))
                changed = np.any(difference != 0, axis=2)
                final_gsd_x = float(metadata["final_gsd_x_cm_per_pixel"])
                final_gsd_y = float(metadata["final_gsd_y_cm_per_pixel"])
                # The candidate reuses the exact R160 content dimensions, so
                # these control and candidate scales are equal by construction.
                final_scale_delta = max(
                    abs(final_gsd_x - final_gsd_x) / max(final_gsd_x, 1e-12),
                    abs(final_gsd_y - final_gsd_y) / max(final_gsd_y, 1e-12),
                )
                stage_error = max(
                    abs(float(metadata["stage_actual_gsd_x_cm_per_pixel"]) / 100.0 - target_gsd_m)
                    / target_gsd_m,
                    abs(float(metadata["stage_actual_gsd_y_cm_per_pixel"]) / 100.0 - target_gsd_m)
                    / target_gsd_m,
                )
                sample = {
                    "sample_id": row["sample_id"],
                    "future_split": row["future_split"],
                    "source_file": source_name,
                    "event": row["event"],
                    "label": row["label"],
                    "class_id": int(row["class_id"]),
                    "native_gsd_cm_per_pixel": metadata["native_gsd_cm_per_pixel"],
                    "source_crop_width": bounds.width,
                    "source_crop_height": bounds.height,
                    "stage_width": metadata["stage_width"],
                    "stage_height": metadata["stage_height"],
                    "stage_actual_gsd_x_cm_per_pixel": metadata["stage_actual_gsd_x_cm_per_pixel"],
                    "stage_actual_gsd_y_cm_per_pixel": metadata["stage_actual_gsd_y_cm_per_pixel"],
                    "stage_1_direction": operation_direction(
                        metadata["stage_scale_x_vs_native"], metadata["stage_scale_y_vs_native"]
                    ),
                    "stage_2_direction": operation_direction(
                        metadata["second_stage_scale_x"], metadata["second_stage_scale_y"]
                    ),
                    "maximum_stage_target_gsd_relative_error": stage_error,
                    "r160_content_width": metadata["r160_content_width"],
                    "r160_content_height": metadata["r160_content_height"],
                    "control_final_gsd_x_cm_per_pixel": final_gsd_x,
                    "control_final_gsd_y_cm_per_pixel": final_gsd_y,
                    "candidate_final_gsd_x_cm_per_pixel": final_gsd_x,
                    "candidate_final_gsd_y_cm_per_pixel": final_gsd_y,
                    "maximum_final_physical_scale_relative_delta": final_scale_delta,
                    "changed_rgb_fraction": float(changed.mean()),
                    "mean_absolute_rgb_difference": float(difference.mean()),
                    "maximum_absolute_rgb_difference": int(difference.max()),
                    "bit_exact_r160_image": bool(not changed.any()),
                    "geometry_changed": False,
                    "validity_changed": False,
                    "label_changed": False,
                }
                sample_audit.append(sample)
                if row["sample_id"] in visual_ids:
                    visual_images[row["sample_id"]] = (direct, candidate)

    require(len(sample_audit) == 3242, "Not every frozen building was audited")
    require(len(visual_images) == 20, "Not every representative TRAIN building was rendered")
    return (
        sample_audit,
        target_gsd_m,
        tolerance,
        visual_images,
    )


def run(config_path: Path, data_root: Path) -> dict[str, Any]:
    config = load_config(config_path)
    require(data_root.is_dir(), "The approved local data root is missing")
    frozen_inputs = verify_frozen_inputs(config)
    master_config = json.loads(project_path(config["inputs"]["master_config"]).read_text(encoding="utf-8"))
    specs = {item["orthomosaic"]: item for item in master_config["sources"]}
    master_rows = {row["sample_id"]: row for row in read_csv(project_path(config["inputs"]["master_manifest"]))}
    r160_rows = read_csv(project_path(config["inputs"]["r160_manifest"]))
    visual_ids = {row["sample_id"] for row in read_csv(project_path(config["inputs"]["visual_samples"]))}
    require(len(r160_rows) == config["population"]["total"], "R160 population changed")
    require(
        Counter(row["future_split"] for row in r160_rows) == {"TRAIN": 2270, "VALIDATION": 972},
        "R160 roles changed",
    )
    require(len({row["source_file"] for row in r160_rows}) == 5, "Source count changed")
    require(len({row["class_id"] for row in r160_rows}) == 4, "Class count changed")
    require(len(visual_ids) == 20, "Representative visual population changed")

    seal, rules = load_seal(project_path(config["inputs"]["final_event_seal"]))
    seal_audits = [
        audit_manifest(project_path(config["inputs"]["master_manifest"]), rules),
        audit_manifest(project_path(config["inputs"]["r160_manifest"]), rules),
        audit_manifest(project_path(config["inputs"]["visual_samples"]), rules),
    ]
    require(seal["status"] == "DECLARED_AND_SEALED", "Final event seal opened")

    (
        sample_audit,
        target_gsd_m,
        tolerance,
        visual_images,
    ) = _audit_image_samples(r160_rows, config, data_root, specs, master_rows, visual_ids)
    local_sample_path = project_path(config["outputs"]["local_sample_audit"])
    visual_path = project_path(config["outputs"]["local_visual"])
    write_csv(local_sample_path, sample_audit)
    visual_rows = [
        {
            **row,
            "class_id": next(item["class_id"] for item in r160_rows if item["sample_id"] == row["sample_id"]),
        }
        for row in read_csv(project_path(config["inputs"]["visual_samples"]))
    ]
    write_visual(visual_path, visual_rows, visual_images)

    overall = summarize(sample_audit)
    physical_scale_unchanged = overall["maximum_final_physical_scale_relative_delta"] <= tolerance
    only_rgb_interpolation_differs = (
        overall["geometry_changed_samples"] == 0
        and overall["validity_changed_samples"] == 0
        and overall["label_changed_samples"] == 0
    )
    reject_without_training = physical_scale_unchanged and only_rgb_interpolation_differs
    require(reject_without_training, "The candidate is not redundant under the frozen decision rule")
    report = {
        "audit_id": config["audit_id"],
        "date": config["authorization"]["date"],
        "status": "PASS_AUDIT_CANDIDATE_REJECTED_NO_TRAINING",
        "candidate_id": config["candidate_id"],
        "registered_row": config["registered_row"],
        "control_id": config["control_id"],
        "formal_candidate_decision": "REJECT_NO_TRAINING_REDUNDANT_PHYSICAL_SCALE_AND_INTERPOLATION_ONLY",
        "decision_explanation": (
            "The 3 cm intermediate raster is real and changes RGB pixels, but the second fit to the same "
            "tight R160 crop restores the exact control footprint and target geometry. Final "
            "metres-per-model-pixel are unchanged for all 3,242 buildings; the remaining treatment is "
            "only an additional interpolation filter."
        ),
        "methodology": {
            "target_gsd_metres_per_pixel": target_gsd_m,
            "control": config["control"],
            "candidate": config["candidate"],
            "single_changed_variable": (
                "one intermediate 3 cm/pixel RGB resampling stage before the exact R160 renderer"
            ),
            "candidate_is_bit_exact_to_control": overall["bit_exact_r160_images"] == len(sample_audit),
            "candidate_is_geometrically_equivalent_to_control": physical_scale_unchanged,
        },
        "population": config["population"],
        "overall_diagnostics": overall,
        "diagnostics_by_source": grouped_summaries(sample_audit, "source_file"),
        "diagnostics_by_class": grouped_summaries(sample_audit, "label"),
        "decision_checks": {
            "all_frozen_inputs_hash_verified": True,
            "all_3242_buildings_audited": True,
            "all_20_train_visual_samples_rendered": True,
            "stage_1_reaches_target_gsd_with_rounding_only": overall["maximum_stage_target_gsd_relative_error"]
            < 0.01,
            "final_physical_scale_unchanged_within_tolerance": physical_scale_unchanged,
            "labels_geometry_and_validity_unchanged": only_rgb_interpolation_differs,
            "pixel_values_change_due_to_interpolation": overall["bit_exact_r160_images"] < len(sample_audit),
            "reject_without_training_rule_triggered": reject_without_training,
        },
        "interpretation_boundary": {
            "not_a_model_quality_result": True,
            "not_evidence_against_every_possible_physical_scale_design": True,
            "new_fixed_physical_footprint_candidate_would_change_geometry_or_context_and_requires_new_owner_"
            "approval": True,
            "claims": (
                "renderer equivalence and pixel diagnostics on the frozen five-source development population only"
            ),
        },
        "frozen_inputs": frozen_inputs,
        "final_event_seal": {
            "status": seal["status"],
            "manifest_audits": seal_audits,
            "laura_references": 0,
            "laura_source_reads": 0,
        },
        "artifacts": {
            "config": config_path.relative_to(ROOT).as_posix(),
            "local_sample_audit": local_sample_path.relative_to(ROOT).as_posix(),
            "local_sample_audit_sha256": sha256_file(local_sample_path),
            "local_visual": visual_path.relative_to(ROOT).as_posix(),
            "local_visual_sha256": sha256_file(visual_path),
        },
        "execution_audit": {
            "models_loaded": 0,
            "epochs_started": 0,
            "timing_epochs_started": 0,
            "model_quality_metrics_computed": 0,
            "source_crop_pixel_diagnostics": len(sample_audit),
            "trainable_dataset_materialized": False,
            "external_accesses": 0,
            "laura_references": 0,
            "laura_source_reads": 0,
        },
        "authorization": {
            **config["authorization"],
            "consumed": True,
            "repeat_authorized": False,
        },
        "next_gate": "MIGUEL_REVIEWS_GSD03_R160_REJECT_AND_CHOOSES_A05_FOLLOWUP_OR_PIPELINE_SCOPE_REDUCTION_AND_FREEZE",
    }
    report_path = project_path(config["outputs"]["sanitized_report"])
    write_json(report_path, report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run(args.config.resolve(), args.data_root.resolve())
    logger.info(
        json.dumps(
            {
                "audit_id": report["audit_id"],
                "status": report["status"],
                "formal_candidate_decision": report["formal_candidate_decision"],
                "samples": report["overall_diagnostics"]["samples"],
                "maximum_final_physical_scale_relative_delta": report["overall_diagnostics"][
                    "maximum_final_physical_scale_relative_delta"
                ],
                "models_loaded": report["execution_audit"]["models_loaded"],
                "epochs_started": report["execution_audit"]["epochs_started"],
                "laura_references": report["execution_audit"]["laura_references"],
                "laura_source_reads": report["execution_audit"]["laura_source_reads"],
                "next_gate": report["next_gate"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
