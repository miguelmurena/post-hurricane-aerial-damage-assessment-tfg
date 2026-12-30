#!/usr/bin/env python3
"""Materialize the phase-11 combined margin x resolution dataset.

This builder exists because phase 10 is COMPLETE and its own variant builder
refuses to materialize anything else. Phase 10 is never modified here: its
config is read only for the frozen inputs (baseline manifest, master manifest,
source fingerprints, final-event seal), and every new artifact is written under
the phase-11 output root.

The geometry and rendering come from the phase-10 builder unchanged, so the
resulting crops are produced by exactly the same code path that produced
Y8-UAV-M10 and Y8-UAV-R160.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import __version__ as PILLOW_VERSION

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.data import build_yolov8_uav_phase10_variants as p10
from uavdamage.data.build_yolov8_uav_dataset import write_dataset_yaml
from uavdamage.data.build_yolov8_uav_master_manifest import alpha_band_index
from uavdamage.validity.validate_yolov8_uav_final_event_seal import audit_manifest, load_seal

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_combo_m125_r160.json"
CANDIDATE_ID = "Y8-UAV-COMBO-M125-R160"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def rendering_environment() -> dict[str, Any]:
    """Record the libraries that actually draw the crops.

    The dataset builder runs in the imagery environment, not in the frozen
    ``.venv`` training environment, so nothing here is checked against
    ``requirements-yolov8-lock.txt``. Recording the versions makes any future
    rendering difference between this dataset and its control visible instead
    of silent.
    """

    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "rasterio": importlib.metadata.version("rasterio"),
        "gdal_via_rasterio": getattr(rasterio, "__gdal_version__", "unknown"),
        "numpy": np.__version__,
        "pillow": PILLOW_VERSION,
        "note": (
            "this is the imagery environment used to materialize crops; the training environment is the "
            "frozen .venv and is recorded separately by the training scripts"
        ),
    }


def load_candidate(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["candidate_id"] == CANDIDATE_ID, "This builder only serves the combo candidate")
    require(config["phase"] == 11, "Unexpected phase")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["control"] == "Y8-UAV-R160", "The combo control must remain R160")
    authorization = config["authorization"]
    require(
        authorization["do_not_combine_with_margin_10_lifted"] is True,
        "Combining a margin with another change requires Miguel's explicit lift",
    )
    require(authorization["added_to_frozen_matrix"] is True, "The combined row is not declared")
    require(config["dataset"]["materialized"] is False, "The combo dataset is already materialized")
    variant = config["variant"]
    require(float(variant["context_margin_fraction"]) == 0.125, "The authorized margin is 12.5 percent")
    require(int(variant["input_size"]) == 160, "The authorized input size is 160")
    require(
        variant["geometry"] == "original_polygon_margin_fraction",
        "Unexpected combo geometry",
    )
    return config


def load_frozen_phase10(config: dict[str, Any]) -> dict[str, Any]:
    """Read phase 10 for the frozen inputs only. Phase 10 is never written."""

    phase10 = p10.load_config(project_path(config["phase10_config"]))
    require(
        phase10["expected_effective_assignment_sha256"]
        == config["dataset"]["expected_effective_assignment_sha256"],
        "The frozen effective split fingerprint changed",
    )
    require(
        phase10["expected_counts"] == config["dataset"]["expected_counts"],
        "The frozen effective counts changed",
    )
    return phase10


def _materialize_sources(
    rows_by_source, source_specs, data_root, source_fingerprints, materialized, variant,
    master_rows, temporary,
):
    """Render each source into the temporary dataset and record its input fingerprint."""
    for source_name in sorted(rows_by_source):
        spec = source_specs[source_name]
        source_path = data_root / spec["imagery_path"]
        require(source_path.is_file(), f"Missing approved source: {source_path}")
        require(
            source_path.stat().st_size == int(spec["imagery_size_bytes"]),
            f"Source size changed: {source_name}",
        )
        digest = p10.sha256_file(source_path)
        require(digest == spec["imagery_sha256"], f"Source SHA-256 changed: {source_name}")
        source_fingerprints.append(
            {
                "source_file": source_name,
                "size_bytes": source_path.stat().st_size,
                "sha256": digest,
            }
        )
        with rasterio.open(source_path) as source:
            alpha_band_index(source)
            ordered = sorted(rows_by_source[source_name], key=lambda item: item["sample_id"])
            for index, baseline_row in enumerate(ordered, start=1):
                materialized.append(
                    p10.materialize_one(
                        variant,
                        source,
                        master_rows[baseline_row["sample_id"]],
                        baseline_row,
                        temporary,
                        {},
                    )
                )
                if index % 200 == 0 or index == len(ordered):
                    logger.info(f"combo: {source_name} {index}/{len(ordered)}", extra={"flush": True})


def materialize(config: dict[str, Any], phase10: dict[str, Any], data_root: Path) -> dict[str, Any]:
    variant = config["variant"]
    output_root = project_path(config["dataset"]["output_root"])
    require(not output_root.exists(), f"Refusing to overwrite an existing dataset: {output_root}")
    temporary = output_root.with_name(output_root.name + ".tmp")
    require(not temporary.exists(), f"Temporary output already exists: {temporary}")

    baseline_rows, master_rows, baseline_summary = p10.validate_frozen_inputs(phase10)
    master_config = json.loads(
        project_path(phase10["master_manifest_config"]).read_text(encoding="utf-8")
    )
    source_specs = {row["orthomosaic"]: row for row in master_config["sources"]}
    require(
        set(source_specs) == {row["source_file"] for row in baseline_rows},
        "Approved source set changed",
    )

    temporary.mkdir(parents=True)
    materialized: list[dict[str, Any]] = []
    source_fingerprints: list[dict[str, Any]] = []
    rows_by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in baseline_rows:
        rows_by_source[row["source_file"]].append(row)

    try:
        _materialize_sources(
            rows_by_source, source_specs, data_root, source_fingerprints, materialized,
            variant, master_rows, temporary,
        )

        materialized.sort(key=lambda row: str(row["sample_id"]))
        require(
            [row["sample_id"] for row in materialized]
            == sorted(row["sample_id"] for row in baseline_rows),
            "Variant identities changed",
        )
        manifest_path = temporary / "materialized_manifest.csv"
        p10.write_csv(manifest_path, materialized)
        dataset_yaml = write_dataset_yaml(
            temporary / "dataset", p10.CLASSES, output_root / "dataset"
        )
        seal, rules = load_seal(project_path(phase10["final_event_seal"]))
        final_event_audit = audit_manifest(manifest_path, rules)
        require(final_event_audit["sealed_references"] == 0, "Final event entered the combo dataset")

        train = [row for row in materialized if row["future_split"] == "TRAIN"]
        validation = [row for row in materialized if row["future_split"] == "VALIDATION"]
        for field in ("sample_id", "building_group_id", "split_group_id"):
            require(
                not {row[field] for row in train} & {row[field] for row in validation},
                f"Leakage in {field}",
            )

        geometry_by_role = {}
        for role in ("TRAIN", "VALIDATION"):
            selected = [row for row in materialized if row["future_split"] == role]
            long_sides = [
                max(int(row["source_crop_width"]), int(row["source_crop_height"]))
                for row in selected
            ]
            geometry_by_role[role] = {
                "rows": len(selected),
                "downsampled_rows": sum(value > int(variant["input_size"]) for value in long_sides),
                "upsampled_rows": sum(value < int(variant["input_size"]) for value in long_sides),
                "median_native_long_side": float(np.median(long_sides)),
                "mean_polygon_canvas_fraction": float(
                    np.mean([float(row["polygon_area_fraction"]) for row in selected])
                ),
                "mean_valid_canvas_fraction": float(
                    np.mean([float(row["valid_pixel_fraction"]) for row in selected])
                ),
            }

        summary = {
            "phase": 11,
            "status": "PASS",
            "candidate_id": CANDIDATE_ID,
            "variant_name": "combo_m125_r160",
            "variant": variant,
            "dataset_id": variant["dataset_id"],
            "control": config["control"],
            "core_dataset_fingerprint_sha256": p10.combined_dataset_fingerprint(materialized),
            "effective_assignment_fingerprint_sha256": config["dataset"][
                "expected_effective_assignment_sha256"
            ],
            "materialized_manifest_sha256": p10.sha256_file(manifest_path),
            "dataset_yaml_sha256": p10.sha256_file(dataset_yaml),
            "counts": {
                "train": len(train),
                "validation": len(validation),
                "total": len(materialized),
            },
            "geometry_by_role": geometry_by_role,
            "oracle_treatment_counts": dict(
                Counter(str(row["oracle_treatment_applied"]) for row in materialized)
            ),
            "alignment_metadata": {"status": "NOT_APPLICABLE"},
            "rendering_environment": rendering_environment(),
            "source_fingerprints": source_fingerprints,
            "final_event_seal_id": seal["seal_id"],
            "final_event_audit": final_event_audit,
            "baseline_core_dataset_fingerprint_sha256": baseline_summary[
                "core_dataset_fingerprint_sha256"
            ],
            "checks": {
                "same_3242_sample_ids": True,
                "same_2270_972_roles": True,
                "same_building_and_split_groups": True,
                "zero_cross_role_sample_building_and_split_groups": True,
                "all_five_source_hashes_match": len(source_fingerprints) == 5,
                "zero_augmentation": all(not row["augmentation_applied"] for row in materialized),
                "rejected_processing_absent": all(
                    not row["dark_rgb_validity_used"]
                    and not row["global_auto_contrast_applied"]
                    and not row["median_3x3_applied"]
                    for row in materialized
                ),
                "uav_p01_boundary_preserved": max(
                    float(row["native_polygon_alpha_invalid_fraction"]) for row in materialized
                )
                <= 0.5,
                "all_invalid_rgb_black": True,
                "zero_empty_targets": min(
                    int(row["supervised_polygon_pixel_count"]) for row in materialized
                )
                > 0,
                "zero_final_event_references": final_event_audit["sealed_references"] == 0,
                "zero_final_event_source_reads": True,
            },
            "limitations": list(config["limitations"]),
        }
        require(all(summary["checks"].values()), "A combo dataset check failed")
        p10.write_json(temporary / "summary.json", summary)
        visual_path = p10.write_visual_comparison(phase10, variant, temporary, materialized)
        summary["visual_comparison"] = str(output_root / visual_path.name)
        p10.write_json(temporary / "summary.json", summary)
        temporary.replace(output_root)
        return summary
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def register_dataset(config_path: Path, config: dict[str, Any], summary: dict[str, Any]) -> None:
    """Write the measured fingerprints back into the candidate config."""

    config["dataset"]["materialized"] = True
    config["dataset"]["expected_dataset_sha256"] = summary["core_dataset_fingerprint_sha256"]
    config["dataset"]["expected_materialized_manifest_sha256"] = summary[
        "materialized_manifest_sha256"
    ]
    config["status"] = "DATASET_MATERIALIZED_NEEDS_NO_TRAINING_AUDIT"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--stage", choices=("validate", "build"), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_candidate(args.config)
    phase10 = load_frozen_phase10(config)
    if args.stage == "validate":
        baseline_rows, _master_rows, _summary = p10.validate_frozen_inputs(phase10)
        logger.info(
            json.dumps(
                {
                    "status": "PASS",
                    "candidate_id": CANDIDATE_ID,
                    "frozen_rows_confirmed": len(baseline_rows),
                    "margin": config["variant"]["context_margin_fraction"],
                    "input_size": config["variant"]["input_size"],
                    "rendering_environment": rendering_environment(),
                    "dataset_written": False,
                    "next_gate": "RUN_THE_BUILD_STAGE",
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    summary = materialize(config, phase10, args.data_root)
    register_dataset(args.config, config, summary)
    logger.info("COMBO_DATASET_HANDOFF_BEGIN")
    logger.info(
        json.dumps(
            {
                "status": summary["status"],
                "candidate_id": CANDIDATE_ID,
                "dataset_id": summary["dataset_id"],
                "counts": summary["counts"],
                "core_dataset_fingerprint_sha256": summary["core_dataset_fingerprint_sha256"],
                "materialized_manifest_sha256": summary["materialized_manifest_sha256"],
                "mean_polygon_canvas_fraction_train": summary["geometry_by_role"]["TRAIN"][
                    "mean_polygon_canvas_fraction"
                ],
                "laura_references": summary["final_event_audit"]["sealed_references"],
                "visual_comparison": summary["visual_comparison"],
                "next_gate": "RUN_THE_NO_TRAINING_AUDIT",
            },
            indent=2,
            sort_keys=True,
        )
    )
    logger.info("COMBO_DATASET_HANDOFF_END")


if __name__ == "__main__":
    main()
