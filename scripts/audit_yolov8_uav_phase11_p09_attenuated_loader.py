#!/usr/bin/env python3
"""Exercise exact-label P09 attenuation through the real YOLO loader."""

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
    from scripts.yolov8_uav_phase11_frozen_transforms import attenuated_exterior
    from scripts.yolov8_uav_phase11_p04_mask import (
        building_mask_from_yolo_label,
        exact_label_path_from_image,
    )
    from scripts.yolov8_uav_phase11_p09_attenuated import VARIANT_ID, validate_profile
    from scripts.yolov8_uav_validity import ValidityYOLODataset
except ImportError:  # Support ``python scripts/...py``.
    from yolov8_uav_phase11_frozen_transforms import attenuated_exterior
    from yolov8_uav_phase11_p04_mask import (
        building_mask_from_yolo_label,
        exact_label_path_from_image,
    )
    from yolov8_uav_phase11_p09_attenuated import VARIANT_ID, validate_profile
    from yolov8_uav_validity import ValidityYOLODataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p09_attenuated.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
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
    visual = read_csv(project_path(config["shared_evidence"]["visual_manifest"]))
    require(len(visual) == 20, "P09 loader TRAIN visual population changed")
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        if row["future_split"] == "VALIDATION":
            groups.setdefault((row["source_file"], row["class_id"]), []).append(row)
    require(len(groups) == 20, "P09 loader validation cells changed")
    return {
        "TRAIN": [row["sample_id"] for row in visual],
        "VALIDATION": [
            sorted(groups[key], key=lambda row: row["sample_id"])[0]["sample_id"]
            for key in sorted(groups)
        ],
    }


def tensor_rgb(sample: Mapping[str, Any]) -> np.ndarray:
    image = sample["img"]
    require(tuple(image.shape) == (3, 96, 96), "P09 loader image shape changed")
    require(image.dtype == torch.uint8, "P09 loader image dtype changed")
    return image.permute(1, 2, 0).cpu().numpy()


def audit_role(
    role: str,
    path: Path,
    sample_ids: list[str],
    profile: Mapping[str, Any],
    legacy_profile: Mapping[str, Any],
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    augment = role == "TRAIN"
    baseline = ValidityYOLODataset(
        img_path=str(path),
        augment=augment,
        prefix=f"p09-{role.lower()}-b00: ",
        phase11_profile=None,
        **kwargs,
    )
    candidate = ValidityYOLODataset(
        img_path=str(path),
        augment=augment,
        prefix=f"p09-{role.lower()}-candidate: ",
        phase11_profile=dict(profile),
        **kwargs,
    )
    legacy = ValidityYOLODataset(
        img_path=str(path),
        augment=augment,
        prefix=f"p09-{role.lower()}-legacy-diagnostic: ",
        phase11_profile=dict(legacy_profile),
        **kwargs,
    )
    indices = {
        "baseline": {Path(value).stem: index for index, value in enumerate(baseline.im_files)},
        "candidate": {Path(value).stem: index for index, value in enumerate(candidate.im_files)},
        "legacy": {Path(value).stem: index for index, value in enumerate(legacy.im_files)},
    }
    require(all(set(sample_ids) <= values.keys() for values in indices.values()), f"P09 {role} samples missing")
    changed = 0
    legacy_mismatch_samples = 0
    legacy_mismatch_pixels = 0
    for sample_id in sample_ids:
        control = baseline[indices["baseline"][sample_id]]
        treatment = candidate[indices["candidate"][sample_id]]
        old = legacy[indices["legacy"][sample_id]]
        for key in ("validity_masks", "bboxes", "masks", "cls", "batch_idx"):
            require(torch.equal(control[key], treatment[key]), f"P09 changed {role} {key}")
            require(torch.equal(control[key], old[key]), f"Legacy P09 changed {role} {key}")
        control_rgb = tensor_rgb(control)
        treatment_rgb = tensor_rgb(treatment)
        old_rgb = tensor_rgb(old)
        valid = control["validity_masks"].cpu().numpy() > 0
        label_path = exact_label_path_from_image(baseline.im_files[indices["baseline"][sample_id]])
        building = building_mask_from_yolo_label(label_path.read_text(encoding="utf-8"), size=96)
        expected = attenuated_exterior(control_rgb, valid, building, 0.5)
        require(np.array_equal(treatment_rgb, expected), f"P09 exact-label loader mismatch in {role}")
        require(
            np.array_equal(treatment_rgb[valid & building], control_rgb[valid & building]),
            f"P09 loader changed building RGB in {role}",
        )
        require(bool(np.all(treatment_rgb[~valid] == 0)), f"P09 invalid RGB changed in {role}")
        changed += int(not np.array_equal(treatment_rgb, control_rgb))
        legacy_diff = np.any(old_rgb != expected, axis=2)
        legacy_mismatch_samples += int(legacy_diff.any())
        legacy_mismatch_pixels += int(legacy_diff.sum())
    return {
        "status": "PASS",
        "samples": len(sample_ids),
        "changed_samples": changed,
        "targets_bit_exact_to_b00": True,
        "candidate_rgb_bit_exact_to_direct_exact_label_transform": True,
        "building_rgb_maximum_absolute_difference": 0,
        "invalid_rgb_nonblack_pixels": 0,
        "legacy_float32_resampled_geometry_mismatch_samples": legacy_mismatch_samples,
        "legacy_float32_resampled_geometry_mismatch_pixels": legacy_mismatch_pixels,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    require(config["candidate_id"] == VARIANT_ID, "P09 loader received another candidate")
    require(config["status"] == "NO_TRAINING_CANDIDATE_AUDIT_AUTHORIZED", "P09 loader scope changed")
    require(config["timing_epoch_authorized"] is False, "P09 loader silently authorized timing")
    require(config["scientific_training_authorized"] is False, "P09 loader silently authorized training")
    require(config["candidate_metrics_may_be_viewed"] is False, "P09 model metrics may be viewed")
    require(config["next_candidate_preparation_authorized"] is False, "Later candidate is authorized")
    validate_profile(config["profile"])
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    require(state["current_candidate"]["logical_id"] == VARIANT_ID, "P09 is not current")
    require(ultralytics.__version__ == config["environment"]["required_ultralytics_version"], "Ultralytics version changed")
    require(PILLOW_VERSION == config["environment"]["required_pillow_version"], "Pillow version changed")
    manifest_path = project_path(config["dataset"]["materialized_manifest"])
    require(sha256_file(manifest_path) == config["dataset"]["expected_materialized_manifest_sha256"], "P09 loader manifest changed")
    static_path = project_path(config["audit"]["sanitized_report"])
    require(static_path.is_file(), "Run the P09 static audit first")
    static = json.loads(static_path.read_text(encoding="utf-8"))
    require(static["candidate_id"] == VARIANT_ID, "P09 static candidate changed")
    require(static["status"] == "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION", "P09 static gate failed")
    require(static["transform_protocol_version"] == config["transform_protocol_version"], "P09 static protocol changed")
    legacy_config = json.loads(project_path(config["shared_evidence"]["legacy_frozen_config"]).read_text(encoding="utf-8"))
    legacy_profile = legacy_config["profiles"][VARIANT_ID]
    kwargs, train_path, validation_path = dataset_kwargs(config)
    ids = selected_ids(config)
    results = {
        "TRAIN": audit_role("TRAIN", train_path, ids["TRAIN"], config["profile"], legacy_profile, kwargs),
        "VALIDATION": audit_role("VALIDATION", validation_path, ids["VALIDATION"], config["profile"], legacy_profile, kwargs),
    }
    expected_legacy = config["legacy_loader_boundary_diagnostic"]
    require(results["TRAIN"]["legacy_float32_resampled_geometry_mismatch_samples"] == expected_legacy["train_mismatch_samples"], "Legacy TRAIN mismatch count changed")
    require(results["TRAIN"]["legacy_float32_resampled_geometry_mismatch_pixels"] == expected_legacy["train_mismatch_pixels_total"], "Legacy TRAIN mismatch pixels changed")
    require(results["VALIDATION"]["legacy_float32_resampled_geometry_mismatch_samples"] == expected_legacy["validation_mismatch_samples"], "Legacy VALIDATION mismatch count changed")
    require(results["VALIDATION"]["legacy_float32_resampled_geometry_mismatch_pixels"] == expected_legacy["validation_mismatch_pixels_total"], "Legacy VALIDATION mismatch pixels changed")
    report = {
        "audit_id": config["audit_id"],
        "candidate_id": VARIANT_ID,
        "status": "PASS",
        "audit_date": "2026-08-17",
        "transform_protocol_version": config["transform_protocol_version"],
        "static_report_sha256": sha256_file(static_path),
        "roles": results,
        "checks": {
            "candidate_profile_exact": "PASS",
            "static_audit_passed": "PASS",
            "real_loader_train_and_validation": "PASS",
            "exact_frozen_label_geometry": "PASS",
            "targets_bit_exact_to_b00": "PASS",
            "building_rgb_bit_exact": "PASS",
            "alpha_invalid_rgb_black": "PASS",
            "legacy_boundary_issue_reproduced_and_removed": "PASS",
            "no_model_loaded": "PASS",
            "no_epoch_started": "PASS",
            "candidate_metrics_computed": 0,
            "laura_references": 0,
            "laura_source_reads": 0,
            "parallel_m10_r160_job_touched": False,
        },
        "execution": {
            "models_loaded": 0,
            "epochs_run": 0,
            "datasets_rebuilt": 0,
            "downloads": 0,
            "external_services": 0,
        },
        "next_gate": "REQUEST_SEPARATE_AUTHORIZATION_FOR_ONE_P09_ATTENUATED_TIMING_EPOCH",
    }
    output = project_path(config["audit"]["sanitized_loader_report"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"PASS: {output}")


if __name__ == "__main__":
    main()

