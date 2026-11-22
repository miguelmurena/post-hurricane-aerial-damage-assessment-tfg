#!/usr/bin/env python3
"""Exercise frozen P02 through the real YOLO loader without loading a model."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import yaml
from PIL import Image
from ultralytics.cfg import get_cfg

try:
    from scripts.yolov8_uav_phase11_p02_autocontrast import (
        P02LUTRegistry,
        VARIANT_ID,
        apply_autocontrast_luts,
        validate_profile,
    )
    from scripts.yolov8_uav_validity import ValidityYOLODataset
except ImportError:  # Support ``python scripts/...py``.
    from yolov8_uav_phase11_p02_autocontrast import (
        P02LUTRegistry,
        VARIANT_ID,
        apply_autocontrast_luts,
        validate_profile,
    )
    from yolov8_uav_validity import ValidityYOLODataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p02_autocontrast.json"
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
    require(len(train_visual) == 20, "P02 loader TRAIN visual population changed")
    validation_groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        if row["future_split"] != "VALIDATION":
            continue
        validation_groups.setdefault((row["source_file"], row["class_id"]), []).append(row)
    require(len(validation_groups) == 20, "P02 loader validation cells changed")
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
    require(tuple(image.shape) == (3, 96, 96), "P02 loader image shape changed")
    require(image.dtype == torch.uint8, "P02 loader image dtype changed")
    return image.permute(1, 2, 0).cpu().numpy()


def audit_role(
    role: str,
    path: Path,
    sample_ids: list[str],
    profile: Mapping[str, Any],
    registry: P02LUTRegistry,
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    augment = role == "TRAIN"
    baseline = ValidityYOLODataset(
        img_path=str(path),
        augment=augment,
        prefix=f"p02-{role.lower()}-b00: ",
        phase11_profile=None,
        **kwargs,
    )
    candidate = ValidityYOLODataset(
        img_path=str(path),
        augment=augment,
        prefix=f"p02-{role.lower()}-candidate: ",
        phase11_profile=dict(profile),
        **kwargs,
    )
    baseline_indices = {Path(value).stem: index for index, value in enumerate(baseline.im_files)}
    candidate_indices = {Path(value).stem: index for index, value in enumerate(candidate.im_files)}
    require(set(sample_ids) <= baseline_indices.keys(), f"P02 {role} baseline samples missing")
    require(set(sample_ids) <= candidate_indices.keys(), f"P02 {role} candidate samples missing")
    changed = 0
    for sample_id in sample_ids:
        control = baseline[baseline_indices[sample_id]]
        treatment = candidate[candidate_indices[sample_id]]
        for key in ("validity_masks", "bboxes", "masks", "cls", "batch_idx"):
            require(torch.equal(control[key], treatment[key]), f"P02 changed {role} {key}")
        valid = control["validity_masks"].cpu().numpy() > 0
        control_rgb = tensor_rgb(control)
        treatment_rgb = tensor_rgb(treatment)
        expected = apply_autocontrast_luts(
            control_rgb,
            valid,
            registry.luts_for(sample_id),
        )
        require(np.array_equal(treatment_rgb, expected), f"P02 loader RGB mismatch in {role}")
        require(bool(np.all(treatment_rgb[~valid] == 0)), f"P02 loader changed invalid {role} RGB")
        changed += int(not np.array_equal(treatment_rgb, control_rgb))
    return {
        "status": "PASS",
        "samples": len(sample_ids),
        "changed_samples": changed,
        "targets_bit_exact_to_b00": True,
        "candidate_rgb_bit_exact_to_source_derived_lut": True,
        "invalid_rgb_nonblack_pixels": 0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    require(config["candidate_id"] == VARIANT_ID, "P02 loader received another candidate")
    require(config["timing_epoch_authorized"] is False, "P02 loader silently authorized timing")
    require(
        config["scientific_training_authorized"] is False,
        "P02 loader silently authorized scientific training",
    )
    require(config["candidate_metrics_may_be_viewed"] is False, "P02 candidate metrics may be viewed")
    require(
        config["next_candidate_preparation_authorized"] is False,
        "P02 loader silently authorized the next candidate",
    )
    profile = validate_profile(config["profile"])
    registry = P02LUTRegistry(profile)
    require(len(registry) == 3242, "P02 loader LUT population changed")
    require(
        registry.materialized_manifest_sha256
        == config["dataset"]["expected_materialized_manifest_sha256"],
        "P02 loader registry points to another manifest",
    )
    kwargs, train_path, validation_path = dataset_kwargs(config)
    ids = selected_ids(config)
    roles = {
        "TRAIN": audit_role("TRAIN", train_path, ids["TRAIN"], profile, registry, kwargs),
        "VALIDATION": audit_role(
            "VALIDATION",
            validation_path,
            ids["VALIDATION"],
            profile,
            registry,
            kwargs,
        ),
    }
    report = {
        "audit_id": config["audit_id"],
        "candidate_id": VARIANT_ID,
        "audit_date": "2026-08-13",
        "status": "PASS",
        "roles": roles,
        "checks": {
            "real_yolo_loader_used": True,
            "rgb_channel_order_verified": True,
            "train_and_validation_preprocessed": True,
            "targets_bit_exact_to_b00": True,
            "alpha_invalid_rgb_black": True,
            "model_loaded": False,
            "epoch_started": False,
            "candidate_metrics_computed": False,
            "next_candidate_prepared": False,
        },
        "next_gate": "REQUEST_SEPARATE_AUTHORIZATION_FOR_EXACTLY_ONE_TIMING_EPOCH",
    }
    output = project_path(config["audit"]["sanitized_loader_report"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"PASS: {output}")


if __name__ == "__main__":
    main()
