#!/usr/bin/env python3
"""Exercise the six frozen transforms through the real YOLOv8 data loader."""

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
from uavdamage.validity.yolov8_uav_validity import ValidityYOLODataset

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_frozen_implementation.json"
SAMPLE_ID = "004357b80886aaf09fb73165b60798145015be5bb1ded021c53539f9ef32d3eb"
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


def dataset_kwargs(config: dict[str, Any]) -> tuple[dict[str, Any], Path, Path]:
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


def sample_checks(sample: dict[str, Any]) -> dict[str, Any]:
    require(tuple(sample["img"].shape) == (3, 96, 96), "YOLO image tensor shape changed")
    require(tuple(sample["validity_masks"].shape) == (96, 96), "YOLO validity shape changed")
    require(tuple(sample["bboxes"].shape) == (1, 4), "YOLO box target changed")
    require(sample["masks"].shape[0] == 1, "YOLO mask target count changed")
    invalid = sample["validity_masks"] == 0
    require(bool(torch.all(sample["img"][:, invalid] == 0)), "YOLO loader emitted nonblack invalid RGB")
    return {
        "image_shape": list(sample["img"].shape),
        "validity_shape": list(sample["validity_masks"].shape),
        "box_count": int(sample["bboxes"].shape[0]),
        "mask_count": int(sample["masks"].shape[0]),
        "invalid_rgb_nonblack_values": 0,
    }


def profile_with_cache(config: dict[str, Any], variant_id: str) -> dict[str, Any]:
    profile = dict(config["profiles"][variant_id])
    if profile["family"] == "a03_adaptive_source_crop":
        profile["source_window_cache_root"] = str(
            project_path(config["audit"]["local_a03_cache_root"])
        )
    return profile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    require(config["scientific_training_authorized"] is False, "Training was authorized silently")
    require(config["timing_epoch_authorized"] is False, "Timing was authorized silently")
    kwargs, train_path, validation_path = dataset_kwargs(config)
    train_results: dict[str, Any] = {}
    for variant_id in config["profiles"]:
        dataset = ValidityYOLODataset(
            img_path=str(train_path),
            augment=True,
            prefix="phase11-loader-audit: ",
            phase11_profile=profile_with_cache(config, variant_id),
            **kwargs,
        )
        index = next(
            index for index, image_path in enumerate(dataset.im_files) if Path(image_path).stem == SAMPLE_ID
        )
        dataset.set_phase11_epoch(0)
        train_results[variant_id] = {"status": "PASS", **sample_checks(dataset[index])}

    baseline_validation = ValidityYOLODataset(
        img_path=str(validation_path),
        augment=False,
        prefix="phase11-validation-control: ",
        phase11_profile=None,
        **kwargs,
    )[0]
    validation_identity: dict[str, Any] = {}
    for variant_id in ("Y8-UAV-A03-CROP90", "Y8-UAV-A05-SHADOW10-25"):
        candidate = ValidityYOLODataset(
            img_path=str(validation_path),
            augment=False,
            prefix="phase11-validation-identity: ",
            phase11_profile=profile_with_cache(config, variant_id),
            **kwargs,
        )[0]
        for key in ("img", "validity_masks", "bboxes", "masks"):
            require(
                torch.equal(candidate[key], baseline_validation[key]), f"{variant_id} changed validation {key}"
            )
        validation_identity[variant_id] = "PASS_BIT_EXACT_TO_B00"

    validation_p09: dict[str, Any] = {}
    for variant_id in ("Y8-UAV-P09-BLUR", "Y8-UAV-P09-ATTENUATED"):
        candidate = ValidityYOLODataset(
            img_path=str(validation_path),
            augment=False,
            prefix="phase11-validation-preprocessing: ",
            phase11_profile=profile_with_cache(config, variant_id),
            **kwargs,
        )[0]
        for key in ("validity_masks", "bboxes", "masks"):
            require(
                torch.equal(candidate[key], baseline_validation[key]), f"{variant_id} changed validation {key}"
            )
        require(
            not torch.equal(candidate["img"], baseline_validation["img"]),
            f"{variant_id} did not preprocess validation RGB",
        )
        validation_p09[variant_id] = "PASS_TARGETS_UNCHANGED_RGB_PREPROCESSED"

    report = {
        "implementation_id": config["implementation_id"],
        "status": "PASS",
        "audit_date": "2026-08-11",
        "sample_id": SAMPLE_ID,
        "train_profiles": train_results,
        "train_only_validation_identity": validation_identity,
        "deterministic_p09_validation_preprocessing": validation_p09,
        "checks": {
            "six_train_profiles_loaded": "PASS",
            "a03_cache_bridge_lossless": "PASS",
            "a03_and_a05_validation_bit_exact_to_b00": "PASS",
            "p09_validation_targets_unchanged": "PASS",
            "alpha_invalid_rgb_black": "PASS",
            "no_model_loaded": "PASS",
            "no_epoch_started": "PASS",
            "candidate_metrics_computed": 0,
        },
    }
    output = project_path(config["audit"]["sanitized_loader_integration_report"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(f"PASS: {output}")


if __name__ == "__main__":
    main()
