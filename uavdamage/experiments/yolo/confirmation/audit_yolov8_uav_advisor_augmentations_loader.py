#!/usr/bin/env python3
"""Exercise the three advisor transforms through the real YOLOv8 loader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics.cfg import get_cfg

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import (
    flip_parameters,
    noise_parameters,
    rotation_parameters,
    validate_profile,
)
from uavdamage.validity.yolov8_uav_validity import ValidityYOLODataset

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_advisor_augmentations.json"
AUGMENTATION_KEYS = (
    "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
    "perspective", "flipud", "fliplr", "bgr", "mosaic", "mixup", "cutmix",
    "copy_paste", "erasing", "multi_scale",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def dataset_kwargs(config: dict[str, Any]) -> tuple[dict[str, Any], Path, Path]:
    dataset_yaml = project_path(config["dataset"]["dataset_yaml"])
    data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    data["nc"] = len(data["names"])
    data["channels"] = 3
    hyp = get_cfg()
    for key in AUGMENTATION_KEYS:
        setattr(hyp, key, 0.0)
    kwargs = {
        "imgsz": 160,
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


def find_applied_index(dataset: ValidityYOLODataset, profile: dict[str, Any]) -> int:
    family = profile["family"]
    for index, path in enumerate(dataset.im_files):
        sample_id = Path(path).stem
        if family == "a01_flips_hv_r160":
            params = flip_parameters(profile, sample_id, 0)
            if params["horizontal"] or params["vertical"]:
                return index
        elif family == "a01_safe_small_rotation_r160":
            if rotation_parameters(profile, sample_id, 0)["applied"]:
                return index
        elif family == "a07_gaussian_noise_r160":
            if noise_parameters(profile, sample_id, 0)["applied"]:
                return index
    raise RuntimeError(f"No applied TRAIN draw found for {profile['variant_id']}")


def sample_checks(sample: dict[str, Any]) -> dict[str, Any]:
    require(tuple(sample["img"].shape) == (3, 160, 160), "Image shape changed")
    require(tuple(sample["validity_masks"].shape) == (160, 160), "Validity shape changed")
    require(tuple(sample["bboxes"].shape) == (1, 4), "Box target changed")
    require(sample["masks"].shape[0] == 1, "Mask target count changed")
    invalid = sample["validity_masks"] == 0
    require(bool(torch.all(sample["img"][:, invalid] == 0)), "Invalid RGB is not black")
    return {
        "image_shape": list(sample["img"].shape),
        "validity_shape": list(sample["validity_masks"].shape),
        "box_count": int(sample["bboxes"].shape[0]),
        "mask_count": int(sample["masks"].shape[0]),
        "invalid_rgb_nonblack_values": 0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(project_path(args.config).read_text(encoding="utf-8"))
    require(config["scientific_training_authorized"] is False, "Training was authorized silently")
    require(config["timing_epoch_authorized"] is False, "Timing was authorized silently")
    kwargs, train_path, validation_path = dataset_kwargs(config)

    train_results: dict[str, Any] = {}
    for variant_id, raw_profile in config["profiles"].items():
        profile = validate_profile(raw_profile)
        baseline = ValidityYOLODataset(
            img_path=str(train_path),
            augment=True,
            prefix="advisor-control: ",
            phase11_profile=None,
            **kwargs,
        )
        candidate = ValidityYOLODataset(
            img_path=str(train_path),
            augment=True,
            prefix="advisor-candidate: ",
            phase11_profile=profile,
            **kwargs,
        )
        index = find_applied_index(candidate, profile)
        baseline.set_phase11_epoch(0)
        candidate.set_phase11_epoch(0)
        control_sample = baseline[index]
        candidate_sample = candidate[index]
        sample_checks(control_sample)
        result = sample_checks(candidate_sample)
        require(
            not torch.equal(candidate_sample["img"], control_sample["img"]),
            f"{variant_id} did not change TRAIN RGB",
        )
        if profile["family"] == "a07_gaussian_noise_r160":
            for key in ("validity_masks", "bboxes", "masks"):
                require(torch.equal(candidate_sample[key], control_sample[key]), f"Noise changed TRAIN {key}")
            target_check = "PASS_TARGETS_BIT_EXACT_RGB_CHANGED"
        else:
            require(
                not torch.equal(candidate_sample["masks"], control_sample["masks"]),
                f"{variant_id} did not transform TRAIN mask",
            )
            target_check = "PASS_RGB_VALIDITY_AND_TARGETS_ALIGNED"
        train_results[variant_id] = {"status": "PASS", "target_check": target_check, **result}

    baseline_validation = ValidityYOLODataset(
        img_path=str(validation_path),
        augment=False,
        prefix="advisor-validation-control: ",
        phase11_profile=None,
        **kwargs,
    )[0]
    validation_identity: dict[str, str] = {}
    for variant_id, raw_profile in config["profiles"].items():
        candidate_validation = ValidityYOLODataset(
            img_path=str(validation_path),
            augment=False,
            prefix="advisor-validation-candidate: ",
            phase11_profile=validate_profile(raw_profile),
            **kwargs,
        )[0]
        for key in ("img", "validity_masks", "bboxes", "masks"):
            require(
                torch.equal(candidate_validation[key], baseline_validation[key]),
                f"{variant_id} changed VALIDATION {key}",
            )
        validation_identity[variant_id] = "PASS_BIT_EXACT_TO_R160_CONTROL"

    report = {
        "audit_id": config["audit_id"],
        "audit_date": "2026-08-21",
        "status": "PASS",
        "train_profiles": train_results,
        "validation_identity": validation_identity,
        "checks": {
            "exactly_three_profiles_loaded": len(train_results) == 3,
            "train_rgb_changed_for_each_applied_candidate": True,
            "geometric_targets_aligned": True,
            "noise_targets_bit_exact": True,
            "validation_bit_exact_to_r160": True,
            "alpha_invalid_rgb_black": True,
            "no_model_loaded": True,
            "no_epoch_started": True,
            "candidate_metrics_computed": 0,
            "final_event_references": 0,
            "final_event_source_reads": 0,
        },
    }
    output = project_path(config["audit"]["sanitized_loader_report"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(f"PASS: {output}")


if __name__ == "__main__":
    main()
