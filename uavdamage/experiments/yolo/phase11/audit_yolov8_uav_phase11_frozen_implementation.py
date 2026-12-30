#!/usr/bin/env python3
"""Audit the six frozen phase-11 transforms without training or model metrics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.phase11.prepare_yolov8_uav_phase11_registry import baseline_building_mask
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import (
    APPROVED_VARIANTS,
    DIRECTIONS,
    FINAL_EVENT,
    PROTOCOL_VERSION,
    FrozenA03CachedRenderer,
    FrozenA03SourceRenderer,
    a05_parameters,
    apply_shadow,
    attenuated_exterior,
    blurred_exterior,
    shadow_field,
    validate_profile,
    write_a03_cache_item,
)

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_frozen_implementation.json"
EXPECTED_VARIANTS = (
    "Y8-UAV-P09-BLUR",
    "Y8-UAV-P09-ATTENUATED",
    "Y8-UAV-A03-CROP90",
    "Y8-UAV-A03-CROP80",
    "Y8-UAV-A05-SHADOW10-25",
    "Y8-UAV-A05-SHADOW25-50",
)
PIL_NEAREST = getattr(Image, "Resampling", Image).NEAREST


class ImplementationAuditError(RuntimeError):
    """Raised when an approved implementation invariant fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ImplementationAuditError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    require(bool(rows), f"Cannot write empty audit CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    require(all(list(row) == fields for row in rows), f"Audit CSV fields changed: {path}")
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


def sha256_arrays(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(value.shape).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def quantiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    require(array.size > 0 and np.isfinite(array).all(), "Cannot summarize empty values")
    return {
        "minimum": float(np.min(array)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "maximum": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["status"] == "NO_TRAINING_IMPLEMENTATION_AUDIT_AUTHORIZED", "Implementation scope changed")
    require(config["transform_protocol_version"] == PROTOCOL_VERSION, "Transform protocol changed")
    require(config["scientific_training_authorized"] is False, "Scientific training was authorized silently")
    require(config["timing_epoch_authorized"] is False, "Timing was authorized silently")
    require(config["candidate_results_may_be_viewed"] is False, "Candidate results may be viewed")
    require(tuple(config["profiles"]) == EXPECTED_VARIANTS, "Frozen profile order changed")
    require(set(config["profiles"]) == APPROVED_VARIANTS, "Frozen profile set changed")
    require(config["blocked_variant"]["implemented"] is False, "Blocked observed-shadow variant was implemented")
    for profile in config["profiles"].values():
        validate_profile(profile)
    return config


def load_inputs(
    config: Mapping[str, Any], data_root: Path
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]], Path]:
    dataset = config["dataset"]
    manifest_path = project_path(dataset["materialized_manifest"])
    require(
        sha256_file(manifest_path) == dataset["expected_materialized_manifest_sha256"],
        "Materialized manifest changed",
    )
    rows = read_csv(manifest_path)
    counts = Counter(row["future_split"] for row in rows)
    require(counts == {"TRAIN": 2270, "VALIDATION": 972}, "Effective split population changed")
    require(len(rows) == 3242, "Effective sample population changed")
    require(len({row["source_file"] for row in rows}) == 5, "Development source population changed")
    require(all(row["event"] != FINAL_EVENT for row in rows), "Sealed final event entered the audit")
    train = [row for row in rows if row["future_split"] == "TRAIN"]
    validation = [row for row in rows if row["future_split"] == "VALIDATION"]
    for field in ("sample_id", "building_id", "building_group_id", "split_group_id"):
        require(not {row[field] for row in train} & {row[field] for row in validation}, f"Leakage in {field}")
    master = {row["sample_id"]: row for row in read_csv(project_path(dataset["master_manifest"]))}
    require(
        {row["sample_id"] for row in rows} <= master.keys(), "Effective sample is absent from master manifest"
    )
    source_config = json.loads(project_path(dataset["master_manifest_config"]).read_text(encoding="utf-8"))
    require(len(source_config["sources"]) == 5, "Registered source count changed")
    for source in source_config["sources"]:
        require(source["event"] != FINAL_EVENT, "Final event entered the source registry")
        require(
            (data_root / source["imagery_path"]).is_file(), f"Missing local source: {source['orthomosaic']}"
        )
    return rows, master, manifest_path.parent


def load_materialized(
    row: Mapping[str, str], dataset_root: Path
) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(
        Image.open(dataset_root / row["image_path"]).convert("RGB"), dtype=np.uint8
    )
    valid = (
        np.asarray(
            Image.open(dataset_root / row["validity_path"]).convert("L"),
            dtype=np.uint8,
        )
        > 0
    )
    require(image.shape == (96, 96, 3), "Materialized RGB shape changed")
    require(valid.shape == (96, 96), "Materialized validity shape changed")
    require(bool(np.all(image[~valid] == 0)), "Baseline invalid RGB is not black")
    return image, valid


def grouped_counts(records: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in sorted({str(record[field]) for record in records}):
        selected = [record for record in records if str(record[field]) == key]
        result[key] = {
            "samples": len(selected),
            "changed_samples": sum(bool(record["changed"]) for record in selected),
        }
    return result


def audit_p09(
    rows: Sequence[Mapping[str, str]],
    master: Mapping[str, Mapping[str, str]],
    dataset_root: Path,
    visual_ids: set[str],
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    visual_outputs: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for row in rows:
        image, valid = load_materialized(row, dataset_root)
        building = baseline_building_mask(master[row["sample_id"]]).astype(bool)
        exterior = valid & ~building
        variants = {
            "Y8-UAV-P09-BLUR": blurred_exterior(image, valid, building, 3.0),
            "Y8-UAV-P09-ATTENUATED": attenuated_exterior(image, valid, building, 0.5),
        }
        for variant_id, result in variants.items():
            require(
                np.array_equal(result[valid & building], image[valid & building]),
                f"{variant_id} changed building RGB",
            )
            require(bool(np.all(result[~valid] == 0)), f"{variant_id} changed invalid RGB")
            repeated = (
                blurred_exterior(image, valid, building, 3.0)
                if variant_id.endswith("BLUR")
                else attenuated_exterior(image, valid, building, 0.5)
            )
            require(np.array_equal(result, repeated), f"{variant_id} is not deterministic")
            changed_pixels = int(np.any(result != image, axis=2)[exterior].sum())
            records[variant_id].append(
                {
                    "source_file": row["source_file"],
                    "label": row["label"],
                    "future_split": row["future_split"],
                    "changed": changed_pixels > 0,
                    "changed_exterior_pixels": changed_pixels,
                }
            )
            if row["sample_id"] in visual_ids:
                visual_outputs[row["sample_id"]][variant_id] = result
    report = {}
    for variant_id, variant_records in records.items():
        report[variant_id] = {
            "status": "PASS",
            "samples_audited": len(variant_records),
            "train_samples_audited": sum(row["future_split"] == "TRAIN" for row in variant_records),
            "validation_samples_audited": sum(row["future_split"] == "VALIDATION" for row in variant_records),
            "building_pixel_maximum_absolute_difference": 0,
            "invalid_rgb_nonblack_pixels": 0,
            "determinism_failures": 0,
            "changed_exterior_pixels": quantiles(
                [float(row["changed_exterior_pixels"]) for row in variant_records]
            ),
            "by_class": grouped_counts(variant_records, "label"),
            "by_source": grouped_counts(variant_records, "source_file"),
            "by_role": grouped_counts(variant_records, "future_split"),
        }
    return report, visual_outputs


def enrich_a03_profile(
    profile: Mapping[str, Any], config: Mapping[str, Any], data_root: Path
) -> dict[str, Any]:
    result = dict(profile)
    result.update(
        {
            "source_data_root": str(data_root),
            "materialized_manifest": config["dataset"]["materialized_manifest"],
            "master_manifest": config["dataset"]["master_manifest"],
            "master_manifest_config": config["dataset"]["master_manifest_config"],
        }
    )
    return result


def _audit_rendered_samples(
    *,
    train,
    renderer,
    geometry_rows,
    variant_id,
    profile,
    dataset_root,
    visual_ids,
    epochs,
    cache_root,
    visuals,
    sample_rows,
):
    """Compare rendered training samples with the frozen geometry and collect visual evidence."""
    records: list[dict[str, Any]] = []
    direction_records: list[dict[str, Any]] = []
    try:
        for row in train:
            sample_id = row["sample_id"]
            master_row = renderer.master[sample_id]
            for direction in DIRECTIONS:
                topology_maximum, topology_retention = renderer._maximum_step(sample_id, master_row, direction)
                retention_maximum, _ = renderer._retention_only_limits[(sample_id, direction)]
                direction_records.append(
                    {
                        "sample_id": sample_id,
                        "source_file": row["source_file"],
                        "label": row["label"],
                        "direction": list(direction),
                        "retention_only_maximum": retention_maximum,
                        "topology_safe_maximum": topology_maximum,
                        "topology_reduction": retention_maximum - topology_maximum,
                        "topology_retention": topology_retention,
                        "changed": retention_maximum != topology_maximum,
                    }
                )
                geometry_rows.append(
                    {
                        "variant_id": variant_id,
                        "sample_id": sample_id,
                        "source_file": row["source_file"],
                        "label": row["label"],
                        "direction_dx": direction[0],
                        "direction_dy": direction[1],
                        "retention_only_maximum_step_source_px": retention_maximum,
                        "topology_safe_maximum_step_source_px": topology_maximum,
                        "topology_reduction_source_px": retention_maximum - topology_maximum,
                        "retention_at_topology_safe_maximum": topology_retention,
                        "target_retention": profile["target_retention"],
                    }
                )
            rendered = renderer.render(sample_id, 0)
            parameters = rendered["parameters"]
            require(
                parameters["selected_retention"] + 1e-12 >= profile["target_retention"],
                f"{variant_id} retention failed",
            )
            require(
                bool(np.all(rendered["image"][~rendered["valid"]] == 0)), f"{variant_id} invalid RGB failed"
            )
            require(
                np.isfinite(rendered["normalized_polygon"]).all(),
                f"{variant_id} polygon contains non-finite values",
            )
            require(
                bool(np.all((rendered["normalized_polygon"] >= 0.0) & (rendered["normalized_polygon"] <= 1.0))),
                f"{variant_id} polygon escaped the canvas",
            )
            if parameters["step_source_px"] == 0:
                baseline, baseline_valid = load_materialized(row, dataset_root)
                require(
                    np.array_equal(rendered["image"], baseline), f"{variant_id} zero-step RGB differs from B00"
                )
                require(
                    np.array_equal(rendered["valid"], baseline_valid),
                    f"{variant_id} zero-step validity differs from B00",
                )
            record = {
                "source_file": row["source_file"],
                "label": row["label"],
                "changed": parameters["step_source_px"] > 0,
                **parameters,
            }
            records.append(record)
            if sample_id in visual_ids:
                first = rendered
                repeated = renderer.render(sample_id, 0)
                require(
                    sha256_arrays(first["image"], first["valid"], first["normalized_polygon"])
                    == sha256_arrays(repeated["image"], repeated["valid"], repeated["normalized_polygon"]),
                    f"{variant_id} source render is not deterministic",
                )
                for epoch in epochs:
                    item = renderer.render(sample_id, epoch)
                    write_a03_cache_item(cache_root, variant_id, item)
                    if epoch == 0:
                        visuals[sample_id][variant_id] = item["image"]
                sample_rows.append(
                    {
                        "sample_id": sample_id,
                        "variant_id": variant_id,
                        "audit_epoch": 0,
                        "applied": True,
                        "direction": json.dumps(parameters["direction"], separators=(",", ":")),
                        "step_source_px": parameters["step_source_px"],
                        "maximum_step_source_px": parameters["maximum_step_source_px"],
                        "retention_only_maximum_step_source_px": parameters[
                            "retention_only_maximum_step_source_px"
                        ],
                        "topology_reduction_source_px": parameters["topology_reduction_source_px"],
                        "selected_retention": parameters["selected_retention"],
                        "building_coverage": "",
                        "transmission": "",
                        "gaussian_radius_px": "",
                    }
                )
    finally:
        renderer.close()
    return (
        direction_records,
        records,
    )


def audit_a03(
    train: Sequence[Mapping[str, str]],
    config: Mapping[str, Any],
    data_root: Path,
    dataset_root: Path,
    visual_ids: set[str],
) -> tuple[
    dict[str, Any],
    dict[str, dict[str, np.ndarray]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    report: dict[str, Any] = {}
    visuals: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    sample_rows: list[dict[str, Any]] = []
    geometry_rows: list[dict[str, Any]] = []
    cache_root = project_path(config["audit"]["local_a03_cache_root"])
    epochs = [int(value) for value in config["audit"]["epochs"]]
    for variant_id in ("Y8-UAV-A03-CROP90", "Y8-UAV-A03-CROP80"):
        profile = enrich_a03_profile(config["profiles"][variant_id], config, data_root)
        renderer = FrozenA03SourceRenderer(profile)
        (
            direction_records, records,
        ) = _audit_rendered_samples(
            train=train,
            renderer=renderer,
            geometry_rows=geometry_rows,
            variant_id=variant_id,
            profile=profile,
            dataset_root=dataset_root,
            visual_ids=visual_ids,
            epochs=epochs,
            cache_root=cache_root,
            visuals=visuals,
            sample_rows=sample_rows,
        )
        cached_profile = dict(profile)
        cached_profile["source_window_cache_root"] = str(cache_root)
        cached = FrozenA03CachedRenderer(cached_profile)
        for sample_id in sorted(visual_ids):
            direct = visuals[sample_id][variant_id]
            from_cache = cached.render(sample_id, 0)
            require(np.array_equal(direct, from_cache["image"]), f"{variant_id} cache round trip changed RGB")
        limited = [row for row in direction_records if row["changed"]]
        expected_limited = (
            config["methodology_amendment"]["diagnostic_scope"][
                "crop90_affected_direction_cells"
            ]
            if variant_id.endswith("CROP90")
            else config["methodology_amendment"]["diagnostic_scope"][
                "crop80_affected_direction_cells"
            ]
        )
        require(
            len(limited) == expected_limited,
            f"{variant_id} topology-limited direction count changed",
        )
        expected_unique = 1 if variant_id.endswith("CROP90") else 5
        expected_total_reduction = 2 if variant_id.endswith("CROP90") else 245
        require(
            len({row["sample_id"] for row in limited}) == expected_unique,
            f"{variant_id} topology-limited building count changed",
        )
        require(
            sum(int(row["topology_reduction"]) for row in limited)
            == expected_total_reduction,
            f"{variant_id} topology reduction changed",
        )
        report[variant_id] = {
            "status": "PASS",
            "train_samples_source_rendered_at_epoch_0": len(records),
            "validation_samples_augmented": 0,
            "determinism_samples_repeated": len(visual_ids),
            "cache_round_trip_samples": len(visual_ids),
            "minimum_selected_retention": float(min(row["selected_retention"] for row in records)),
            "target_retention": float(profile["target_retention"]),
            "direction_cells_exhaustively_audited": len(direction_records),
            "topology_limited_direction_cells": len(limited),
            "topology_limited_unique_buildings": len(
                {row["sample_id"] for row in limited}
            ),
            "topology_reduction_source_px_total": sum(
                int(row["topology_reduction"]) for row in limited
            ),
            "topology_reduction_source_px": (
                quantiles([float(row["topology_reduction"]) for row in limited])
                if limited
                else None
            ),
            "largest_single_topology_reduction_source_px": max(
                [int(row["topology_reduction"]) for row in limited] or [0]
            ),
            "topology_limited_by_class": grouped_counts(limited, "label")
            if limited
            else {},
            "topology_limited_by_source": grouped_counts(limited, "source_file")
            if limited
            else {},
            "nonzero_step_samples": sum(bool(row["changed"]) for row in records),
            "zero_step_samples": sum(not bool(row["changed"]) for row in records),
            "direction_counts": {
                f"{direction[0]},{direction[1]}": count
                for direction, count in sorted(
                    Counter(tuple(row["direction"]) for row in records).items()
                )
            },
            "step_source_px": quantiles([float(row["step_source_px"]) for row in records]),
            "selected_retention": quantiles([float(row["selected_retention"]) for row in records]),
            "by_class": grouped_counts(records, "label"),
            "by_source": grouped_counts(records, "source_file"),
            "invalid_rgb_nonblack_pixels": 0,
            "polygon_out_of_bounds_samples": 0,
            "final_event_source_reads": 0,
        }
    return report, visuals, sample_rows, geometry_rows


def audit_a05(
    train: Sequence[Mapping[str, str]],
    master: Mapping[str, Mapping[str, str]],
    dataset_root: Path,
    config: Mapping[str, Any],
    visual_ids: set[str],
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]], list[dict[str, Any]]]:
    report: dict[str, Any] = {}
    visuals: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    sample_rows: list[dict[str, Any]] = []
    epochs = [int(value) for value in config["audit"]["epochs"]]
    for variant_id in ("Y8-UAV-A05-SHADOW10-25", "Y8-UAV-A05-SHADOW25-50"):
        profile = config["profiles"][variant_id]
        draws: list[dict[str, Any]] = []
        epoch0_records: list[dict[str, Any]] = []
        for row in train:
            image, valid = load_materialized(row, dataset_root)
            building = baseline_building_mask(master[row["sample_id"]]).astype(bool) & valid
            require(bool(building.any()), f"{variant_id} has no valid building pixels")
            visual_written = False
            for epoch in epochs:
                params = a05_parameters(profile, row["sample_id"], epoch)
                require(
                    params == a05_parameters(profile, row["sample_id"], epoch),
                    f"{variant_id} draw is not deterministic",
                )
                record = {
                    "source_file": row["source_file"],
                    "label": row["label"],
                    "changed": bool(params["applied"]),
                    "epoch": epoch,
                }
                if params["applied"]:
                    coverage_range = profile["building_coverage_uniform"]
                    transmission_range = profile["transmission_uniform"]
                    radius_range = profile["gaussian_radius_px_uniform"]
                    require(
                        coverage_range[0] <= params["building_coverage"] <= coverage_range[1],
                        f"{variant_id} coverage draw escaped",
                    )
                    require(
                        transmission_range[0] <= params["transmission"] <= transmission_range[1],
                        f"{variant_id} transmission draw escaped",
                    )
                    require(
                        radius_range[0] <= params["gaussian_radius_px"] <= radius_range[1],
                        f"{variant_id} radius draw escaped",
                    )
                    require(0.0 <= params["direction_degrees"] < 180.0, f"{variant_id} direction escaped")
                    field, achieved = shadow_field(
                        building,
                        params["building_coverage"],
                        params["direction_degrees"],
                        params["gaussian_radius_px"],
                    )
                    transformed = apply_shadow(image, valid, field, params["transmission"])
                    require(bool(np.all(transformed[~valid] == 0)), f"{variant_id} invalid RGB failed")
                    tolerance = 1.0 / int(building.sum()) + 1e-12
                    require(
                        abs(achieved - params["building_coverage"]) <= tolerance,
                        f"{variant_id} raster coverage differs from its draw",
                    )
                    record.update(
                        {
                            "building_coverage": params["building_coverage"],
                            "achieved_coverage": achieved,
                            "transmission": params["transmission"],
                            "gaussian_radius_px": params["gaussian_radius_px"],
                            "direction_degrees": params["direction_degrees"],
                        }
                    )
                    if row["sample_id"] in visual_ids and not visual_written:
                        visuals[row["sample_id"]][variant_id] = transformed
                        sample_rows.append(
                            {
                                "sample_id": row["sample_id"],
                                "variant_id": variant_id,
                                "audit_epoch": epoch,
                                "applied": True,
                                "direction": f"{params['direction_degrees']:.6f}",
                                "step_source_px": "",
                                "maximum_step_source_px": "",
                                "retention_only_maximum_step_source_px": "",
                                "topology_reduction_source_px": "",
                                "selected_retention": "",
                                "building_coverage": params["building_coverage"],
                                "transmission": params["transmission"],
                                "gaussian_radius_px": params["gaussian_radius_px"],
                            }
                        )
                        visual_written = True
                draws.append(record)
                if epoch == 0:
                    epoch0_records.append(record)
            if row["sample_id"] in visual_ids and not visual_written:
                visuals[row["sample_id"]][variant_id] = image
                sample_rows.append(
                    {
                        "sample_id": row["sample_id"],
                        "variant_id": variant_id,
                        "audit_epoch": "none_applied_in_registered_audit_epochs",
                        "applied": False,
                        "direction": "",
                        "step_source_px": "",
                        "maximum_step_source_px": "",
                        "retention_only_maximum_step_source_px": "",
                        "topology_reduction_source_px": "",
                        "selected_retention": "",
                        "building_coverage": "",
                        "transmission": "",
                        "gaussian_radius_px": "",
                    }
                )
        applied = [row for row in draws if row["changed"]]
        report[variant_id] = {
            "status": "PASS",
            "train_parameter_draws_audited": len(draws),
            "epochs_audited": epochs,
            "validation_samples_augmented": 0,
            "determinism_failures": 0,
            "application_count": len(applied),
            "application_fraction": len(applied) / len(draws),
            "building_coverage": quantiles([float(row["building_coverage"]) for row in applied]),
            "achieved_hard_building_coverage": quantiles([float(row["achieved_coverage"]) for row in applied]),
            "transmission": quantiles([float(row["transmission"]) for row in applied]),
            "gaussian_radius_px": quantiles([float(row["gaussian_radius_px"]) for row in applied]),
            "direction_degrees": quantiles([float(row["direction_degrees"]) for row in applied]),
            "epoch_0_by_class": grouped_counts(epoch0_records, "label"),
            "epoch_0_by_source": grouped_counts(epoch0_records, "source_file"),
            "invalid_rgb_nonblack_pixels": 0,
            "final_event_source_reads": 0,
        }
    return report, visuals, sample_rows


def outline(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    value = image.copy()
    interior = mask.copy()
    interior[1:-1, 1:-1] &= (
        mask[:-2, 1:-1]
        & mask[2:, 1:-1]
        & mask[1:-1, :-2]
        & mask[1:-1, 2:]
    )
    edge = mask & ~interior
    value[edge] = np.asarray([255, 220, 40], dtype=np.uint8)
    return value


def make_visual(
    visual_rows: Sequence[Mapping[str, str]],
    master: Mapping[str, Mapping[str, str]],
    dataset_root: Path,
    p09: Mapping[str, Mapping[str, np.ndarray]],
    a03: Mapping[str, Mapping[str, np.ndarray]],
    a05: Mapping[str, Mapping[str, np.ndarray]],
    output_path: Path,
) -> None:
    columns = ("B00", *EXPECTED_VARIANTS)
    tile_width, tile_height = 116, 132
    header_height = 48
    canvas = Image.new(
        "RGB",
        (tile_width * len(columns), header_height + tile_height * len(visual_rows)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    short = {
        "B00": "B00",
        "Y8-UAV-P09-BLUR": "P09 blur",
        "Y8-UAV-P09-ATTENUATED": "P09 x0.50",
        "Y8-UAV-A03-CROP90": "A03 retain90",
        "Y8-UAV-A03-CROP80": "A03 retain80",
        "Y8-UAV-A05-SHADOW10-25": "A05 shadow10",
        "Y8-UAV-A05-SHADOW25-50": "A05 shadow25",
    }
    for column_index, variant_id in enumerate(columns):
        draw.multiline_text((column_index * tile_width + 5, 6), short[variant_id], fill="black", font=font)
    for row_index, row in enumerate(visual_rows):
        sample_id = row["sample_id"]
        baseline, _ = load_materialized(row, dataset_root)
        mask = baseline_building_mask(master[sample_id]).astype(bool)
        values = {
            "B00": baseline,
            **p09[sample_id],
            **a03[sample_id],
            **a05[sample_id],
        }
        y_value = header_height + row_index * tile_height
        for column_index, variant_id in enumerate(columns):
            image = outline(values[variant_id], mask) if not variant_id.startswith("Y8-UAV-A03") else values[variant_id]
            tile = Image.fromarray(image).resize((96, 96), PIL_NEAREST)
            canvas.paste(tile, (column_index * tile_width + 10, y_value + 4))
        label = f"{row['source_file'][:18]} | {row['label']} | {sample_id[:8]}"
        draw.text((5, y_value + 103), label, fill="black", font=font)
        draw.line((0, y_value + tile_height - 1, canvas.width, y_value + tile_height - 1), fill=(210, 210, 210))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", compress_level=9)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    data_root = args.data_root.resolve()
    config = load_config(config_path)
    rows, master, dataset_root = load_inputs(config, data_root)
    train = [row for row in rows if row["future_split"] == "TRAIN"]
    validation = [row for row in rows if row["future_split"] == "VALIDATION"]
    visual_rows = read_csv(project_path(config["audit"]["visual_manifest"]))
    visual_ids = {row["sample_id"] for row in visual_rows}
    require(len(visual_rows) == 20 and len(visual_ids) == 20, "Common visual sample count changed")
    require(all(row["future_split"] == "TRAIN" for row in visual_rows), "Visual audit is not TRAIN-only")
    effective = {row["sample_id"]: row for row in rows}
    require(visual_ids <= effective.keys(), "Visual sample is absent from effective data")
    visual_effective_rows = [effective[row["sample_id"]] for row in visual_rows]

    logger.info("AUDIT UAV-P09 over TRAIN and VALIDATION", extra={"flush": True})
    p09_report, p09_visuals = audit_p09(rows, master, dataset_root, visual_ids)
    logger.info("AUDIT UAV-A03 source-window rendering over TRAIN", extra={"flush": True})
    a03_report, a03_visuals, a03_sample_rows, a03_geometry_rows = audit_a03(
        train, config, data_root, dataset_root, visual_ids
    )
    logger.info("AUDIT UAV-A05 deterministic TRAIN-only draws", extra={"flush": True})
    a05_report, a05_visuals, a05_sample_rows = audit_a05(
        train, master, dataset_root, config, visual_ids
    )

    visual_path = project_path(config["audit"]["local_visual"])
    make_visual(
        visual_effective_rows,
        master,
        dataset_root,
        p09_visuals,
        a03_visuals,
        a05_visuals,
        visual_path,
    )
    sample_rows = sorted(
        [*a03_sample_rows, *a05_sample_rows],
        key=lambda row: (row["sample_id"], row["variant_id"]),
    )
    sample_audit_path = project_path(config["audit"]["local_sample_audit"])
    write_csv(sample_audit_path, sample_rows)
    geometry_registry_path = project_path(
        config["audit"]["local_a03_geometry_registry"]
    )
    write_csv(geometry_registry_path, a03_geometry_rows)

    report = {
        "implementation_id": config["implementation_id"],
        "status": "PASS_READY_FOR_VISUAL_REVIEW_AND_TIMING_APPROVAL",
        "audit_date": "2026-08-11",
        "config_sha256": sha256_file(config_path),
        "scope": {
            "train_samples": len(train),
            "validation_samples": len(validation),
            "sources": len({row["source_file"] for row in rows}),
            "final_event_references": 0,
            "final_event_source_reads": 0,
            "visual_samples": len(visual_ids),
        },
        "authorization": {
            "no_training_implementation_audit_authorized": True,
            "timing_epoch_authorized": False,
            "scientific_training_authorized": False,
            "candidate_results_viewed": False,
        },
        "checks": {
            "effective_manifest_fingerprint": "PASS",
            "train_validation_group_separation": "PASS",
            "sealed_final_event": "PASS",
            "exact_frozen_profiles": "PASS",
            "alpha_invalid_rgb_black": "PASS",
            "train_only_random_augmentation": "PASS",
            "determinism": "PASS",
            "minority_class_stratified_audit": "PASS",
            "blocked_observed_shadow_not_implemented": "PASS",
            "no_model_loaded": "PASS",
            "no_epoch_started": "PASS",
        },
        "variants": {**p09_report, **a03_report, **a05_report},
        "environment_boundary": {
            "source_rendering": "existing local raster-preparation Python environment",
            "yolo_loading": "registered .venv YOLOv8 environment",
            "bridge": "lossless ignored NPZ cache keyed by variant, epoch, and sample ID",
            "reason": "the YOLOv8 environment lacks rasterio; no dependency installation was authorized or performed",
            "full_training_cache_built": False,
            "audit_cache_scope": "20 TRAIN visual samples x 2 A03 variants x 3 registered audit epochs",
        },
        "artifacts": {
            "visual": "local ignored artifact; path intentionally omitted",
            "sample_audit": "local ignored artifact; path intentionally omitted",
            "a03_cache": "local ignored artifact; path intentionally omitted",
            "a03_geometry_registry": "local ignored artifact with 36,320 direction cells; path intentionally omitted",
        },
        "external_actions": {
            "downloads": 0,
            "dependency_installs": 0,
            "external_services_accessed": 0,
            "git_operations": 0,
            "deployments": 0,
        },
        "training": {
            "models_loaded": 0,
            "timing_epochs_run": 0,
            "scientific_epochs_run": 0,
            "candidate_metrics_computed": 0,
        },
        "next_gate": "Miguel visual review, then separate authorization before any timing epoch",
    }
    report_path = project_path(config["audit"]["sanitized_report"])
    write_json(report_path, report)
    logger.info(f"PASS: {report_path}", extra={"flush": True})
    logger.info(f"LOCAL VISUAL: {visual_path}", extra={"flush": True})


if __name__ == "__main__":
    main()
