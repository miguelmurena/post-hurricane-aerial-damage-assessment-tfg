#!/usr/bin/env python3
"""Exercise frozen P04 masking through the real YOLO loader without a model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import ultralytics
import yaml
from PIL import __version__ as PILLOW_VERSION
from ultralytics.cfg import get_cfg

try:
    from scripts.yolov8_uav_phase11_p04_mask import (
        CANONICAL_ALIAS,
        VARIANT_ID,
        apply_masked_building,
        building_mask_from_yolo_label,
        validate_profile,
    )
    from scripts.yolov8_uav_validity import ValidityYOLODataset
except ImportError:  # Support ``python scripts/...py``.
    from yolov8_uav_phase11_p04_mask import (
        CANONICAL_ALIAS,
        VARIANT_ID,
        apply_masked_building,
        building_mask_from_yolo_label,
        validate_profile,
    )
    from yolov8_uav_validity import ValidityYOLODataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p04_mask.json"
STATE_PATH = (
    ROOT
    / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
)
AUGMENTATION_KEYS = (
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "degrees",
    "translate",
    "scale",
    "shear",
    "perspective",
    "flipud",
    "fliplr",
    "bgr",
    "mosaic",
    "mixup",
    "cutmix",
    "copy_paste",
    "erasing",
    "multi_scale",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_kwargs(config: Mapping[str, Any]) -> tuple[dict[str, Any], Path, Path]:
    dataset_yaml = project_path(config["dataset"]["dataset_yaml"])
    data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    data["nc"] = len(data["names"])
    data["channels"] = 3
    hyp = get_cfg()
    for key in AUGMENTATION_KEYS:
        setattr(hyp, key, 0.0)
    kwargs = {
        "imgsz": 96,
        "batch_size": 1,
        "hyp": hyp,
        "rect": False,
        "cache": None,
        "single_cls": False,
        "stride": 32,
        "pad": 0.0,
        "task": "segment",
        "classes": None,
        "data": data,
        "fraction": 1.0,
    }
    root = dataset_yaml.parent
    return kwargs, root / data["train"], root / data["val"]


def selected_ids(config: Mapping[str, Any]) -> dict[str, list[str]]:
    rows = read_csv(project_path(config["dataset"]["materialized_manifest"]))
    train_visual = read_csv(project_path(config["audit"]["visual_manifest"]))
    require(len(train_visual) == 20, "P04 loader TRAIN visual population changed")
    validation_groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        if row["future_split"] != "VALIDATION":
            continue
        validation_groups.setdefault((row["source_file"], row["class_id"]), []).append(row)
    require(len(validation_groups) == 20, "P04 loader validation cells changed")
    validation = [
        sorted(validation_groups[key], key=lambda row: row["sample_id"])[0]["sample_id"]
        for key in sorted(validation_groups)
    ]
    return {
        "TRAIN": [row["sample_id"] for row in train_visual],
        "VALIDATION": validation,
    }


def tensor_rgb(sample: Mapping[str, Any]) -> np.ndarray:
    image = sample["img"]
    require(tuple(image.shape) == (3, 96, 96), "P04 loader image shape changed")
    require(image.dtype == torch.uint8, "P04 loader image dtype changed")
    return image.permute(1, 2, 0).cpu().numpy()


def audit_role(
    role: str,
    path: Path,
    sample_ids: list[str],
    profile: Mapping[str, Any],
    kwargs: Mapping[str, Any],
    building_masks: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    augment = role == "TRAIN"
    baseline = ValidityYOLODataset(
        img_path=str(path),
        augment=augment,
        prefix=f"p04-mask-{role.lower()}-b00: ",
        phase11_profile=None,
        **kwargs,
    )
    candidate = ValidityYOLODataset(
        img_path=str(path),
        augment=augment,
        prefix=f"p04-mask-{role.lower()}-candidate: ",
        phase11_profile=dict(profile),
        **kwargs,
    )
    baseline_indices = {
        Path(value).stem: index for index, value in enumerate(baseline.im_files)
    }
    candidate_indices = {
        Path(value).stem: index for index, value in enumerate(candidate.im_files)
    }
    require(set(sample_ids) <= baseline_indices.keys(), f"P04 {role} baseline samples missing")
    require(set(sample_ids) <= candidate_indices.keys(), f"P04 {role} candidate samples missing")
    changed = 0
    for sample_id in sample_ids:
        control = baseline[baseline_indices[sample_id]]
        treatment = candidate[candidate_indices[sample_id]]
        for key in ("validity_masks", "bboxes", "masks", "cls", "batch_idx"):
            require(torch.equal(control[key], treatment[key]), f"P04 changed {role} {key}")
        valid = control["validity_masks"].cpu().numpy() > 0
        control_rgb = tensor_rgb(control)
        treatment_rgb = tensor_rgb(treatment)
        building = building_masks[sample_id]
        expected = apply_masked_building(control_rgb, valid, building)
        require(np.array_equal(treatment_rgb, expected), f"P04 loader RGB mismatch in {role}")
        require(bool(np.all(treatment_rgb[~building] == 0)), f"P04 loader exterior is not black in {role}")
        require(bool(np.all(treatment_rgb[~valid] == 0)), f"P04 loader invalid RGB changed in {role}")
        require(
            np.array_equal(treatment_rgb[valid & building], control_rgb[valid & building]),
            f"P04 loader changed building RGB in {role}",
        )
        changed += int(not np.array_equal(treatment_rgb, control_rgb))
    return {
        "status": "PASS",
        "samples": len(sample_ids),
        "changed_samples": changed,
        "targets_bit_exact_to_b00": True,
        "candidate_rgb_bit_exact_to_direct_mask": True,
        "building_rgb_maximum_absolute_difference": 0,
        "exterior_nonblack_pixels_after": 0,
        "invalid_rgb_nonblack_pixels": 0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    require(config["candidate_id"] == VARIANT_ID, "P04 loader received another candidate")
    require(config["canonical_alias"] == CANONICAL_ALIAS, "P04 alias changed")
    require(
        config["status"] == "NO_TRAINING_CANDIDATE_AUDIT_AUTHORIZED",
        "P04 loader scope changed",
    )
    require(config["definition_approved"] is True, "P04 definition is not approved")
    require(config["timing_epoch_authorized"] is False, "P04 loader silently authorized timing")
    require(
        config["scientific_training_authorized"] is False,
        "P04 loader silently authorized scientific training",
    )
    require(config["candidate_metrics_may_be_viewed"] is False, "P04 model metrics may be viewed")
    require(
        config["next_candidate_preparation_authorized"] is False,
        "P04 loader silently authorized a later candidate",
    )
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    require(state["current_candidate"]["logical_id"] == VARIANT_ID, "P04 mask is not current")
    require(state["current_candidate"]["definition_approved"] is True, "P04 mask is not approved")
    require(
        ultralytics.__version__ == config["environment"]["required_ultralytics_version"],
        "Ultralytics version changed",
    )
    require(
        PILLOW_VERSION == config["environment"]["required_pillow_version"],
        "P04 Pillow rasterizer version changed",
    )
    manifest_path = project_path(config["dataset"]["materialized_manifest"])
    require(
        sha256_file(manifest_path) == config["dataset"]["expected_materialized_manifest_sha256"],
        "P04 loader manifest changed",
    )
    static_report_path = project_path(config["audit"]["sanitized_report"])
    require(static_report_path.is_file(), "Run the P04 static audit before the loader audit")
    static_report = json.loads(static_report_path.read_text(encoding="utf-8"))
    require(
        static_report["status"]
        == "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        "P04 static audit did not pass",
    )
    require(static_report["candidate_id"] == VARIANT_ID, "P04 static audit candidate changed")
    require(
        static_report.get("transform_protocol_version")
        == config["transform_protocol_version"],
        "Rerun the P04 v2 static audit before the loader audit",
    )
    profile = validate_profile(config["profile"])
    kwargs, train_path, validation_path = dataset_kwargs(config)
    ids = selected_ids(config)
    selected = set(ids["TRAIN"]) | set(ids["VALIDATION"])
    dataset_root = manifest_path.parent
    manifest_rows = {
        row["sample_id"]: row for row in read_csv(manifest_path)
    }
    building_masks = {
        sample_id: building_mask_from_yolo_label(
            (dataset_root / manifest_rows[sample_id]["label_path"]).read_text(
                encoding="utf-8"
            )
        )
        for sample_id in selected
    }
    roles = {
        "TRAIN": audit_role(
            "TRAIN", train_path, ids["TRAIN"], profile, kwargs, building_masks
        ),
        "VALIDATION": audit_role(
            "VALIDATION",
            validation_path,
            ids["VALIDATION"],
            profile,
            kwargs,
            building_masks,
        ),
    }
    report = {
        "audit_id": config["audit_id"],
        "candidate_id": VARIANT_ID,
        "canonical_alias": CANONICAL_ALIAS,
        "transform_protocol_version": config["transform_protocol_version"],
        "audit_date": "2026-08-14",
        "status": "PASS",
        "environment": {
            "ultralytics": ultralytics.__version__,
            "pillow": PILLOW_VERSION,
        },
        "static_audit_sha256": sha256_file(static_report_path),
        "roles": roles,
        "checks": {
            "real_yolo_loader_used": True,
            "train_and_validation_preprocessed": True,
            "candidate_rgb_matches_direct_mask": True,
            "targets_bit_exact_to_b00": True,
            "building_rgb_bit_exact_to_b00": True,
            "exterior_black": True,
            "alpha_invalid_rgb_black": True,
            "model_loaded": False,
            "epoch_started": False,
            "candidate_metrics_computed": False,
            "later_candidate_prepared": False,
            "final_event_references": 0,
            "final_event_source_reads": 0,
        },
        "scientific_decision": "PENDING",
        "next_gate": "REQUEST_SEPARATE_AUTHORIZATION_FOR_EXACTLY_ONE_TIMING_EPOCH",
    }
    output = project_path(config["audit"]["sanitized_loader_report"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    handoff = {
        "status": report["status"],
        "candidate_id": VARIANT_ID,
        "canonical_alias": CANONICAL_ALIAS,
        "transform_protocol_version": report["transform_protocol_version"],
        "train_samples": roles["TRAIN"]["samples"],
        "validation_samples": roles["VALIDATION"]["samples"],
        "train_changed_samples": roles["TRAIN"]["changed_samples"],
        "validation_changed_samples": roles["VALIDATION"]["changed_samples"],
        "targets_bit_exact_to_b00": True,
        "building_rgb_maximum_absolute_difference": 0,
        "exterior_nonblack_pixels_after": 0,
        "invalid_rgb_nonblack_pixels": 0,
        "pillow_version": PILLOW_VERSION,
        "model_loaded": False,
        "epoch_started": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "static_report_sha256": report["static_audit_sha256"],
        "report": str(output.relative_to(ROOT)),
        "report_sha256": sha256_file(output),
        "next_gate": report["next_gate"],
    }
    print(f"PASS: {output}")
    print("P04_MASK_LOADER_HANDOFF_BEGIN")
    print(json.dumps(handoff, indent=2, sort_keys=True))
    print("P04_MASK_LOADER_HANDOFF_END")


if __name__ == "__main__":
    main()
