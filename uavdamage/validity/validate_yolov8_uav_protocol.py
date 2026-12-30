#!/usr/bin/env python3
"""Validate the frozen phase-1 YOLOv8 UAV protocol without external packages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger

logger = get_logger(__name__)


REQUIRED_CLASS_NAMES = [
    "no damage",
    "minor damage",
    "major damage",
    "destroyed",
]

ZERO_AUGMENTATION_ARGUMENTS = {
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
}

REQUIRED_LOCAL_ONLY_ARTIFACTS = {
    "datasets",
    "images",
    "validity_sidecars",
    "predictions",
    "weights",
    "checkpoints",
    "raw_training_logs",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_protocol(protocol: dict[str, Any]) -> None:
    """Raise ValueError when a phase-1 invariant is missing or contradictory."""

    _require(protocol["status"] == "PHASE_1_COMPLETE", "Unexpected protocol status")
    _require(protocol["model"]["architecture"] == "YOLOv8n-seg", "Wrong model")
    _require(protocol["model"]["task"] == "instance_segmentation", "Wrong task")
    _require(protocol["model"]["ultralytics_version"] == "8.4.104", "Wrong Ultralytics version")
    _require(protocol["model"]["torch_version"] == "2.13.0", "Wrong PyTorch version")
    _require(
        protocol["model"]["initial_weights_sha256"]
        == "a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c",
        "Wrong initial-weight fingerprint",
    )

    classes = protocol["classes"]
    _require([item["id"] for item in classes] == [0, 1, 2, 3], "Class IDs must be 0..3")
    _require(
        [item["name"] for item in classes] == REQUIRED_CLASS_NAMES,
        "Unexpected damage-class order",
    )
    _require(
        set(protocol["excluded_labels"]) == {"un-classified", "obscured"},
        "Unexpected excluded labels",
    )

    split = protocol["development_split"]
    _require(split["train_fraction"] == 0.7, "Training fraction must be 0.70")
    _require(split["validation_fraction"] == 0.3, "Validation fraction must be 0.30")
    _require(split["split_each_source_independently"], "Sources must be split separately")
    _require(split["augmentation_after_split_train_only"], "Augmentation must be train-only")
    _require(
        "building_id" in split["groups_that_must_not_cross_roles"],
        "Building identity must not cross roles",
    )

    training = protocol["training"]
    _require(training["epochs"] == 30, "The fixed budget is 30 epochs")
    _require(training["device"] == "cpu", "The approved phase-9 backend must remain CPU")
    _require(training["amp"] is False, "CPU automatic mixed precision must remain disabled")
    _require(
        training["backend_approved_by_miguel"] == "2026-08-10",
        "CPU backend approval is missing",
    )
    _require(training["early_stopping"] is False, "Early stopping must be disabled")
    _require(training["save_every_epoch"] is True, "Every epoch must be selectable")
    _require(training["screen_seeds"] == [17, 29, 43], "Unexpected screen seeds")
    _require(
        training["confirmation_seeds"] == [17, 29, 43, 59, 71],
        "Unexpected confirmation seeds",
    )

    augmentation = protocol["baseline_augmentation"]["ultralytics_arguments"]
    _require(
        ZERO_AUGMENTATION_ARGUMENTS <= augmentation.keys(),
        "Baseline augmentation controls are incomplete",
    )
    for name in ZERO_AUGMENTATION_ARGUMENTS:
        _require(augmentation[name] == 0.0, f"Baseline augmentation {name} is not zero")
    _require(augmentation["crop_fraction"] == 1.0, "Baseline crop must be identity")
    _require(augmentation["multi_scale"] is False, "Baseline multi-scale must be off")

    alpha = protocol["alpha_validity"]
    _require(alpha["valid_pixel_rule"] == "alpha > 0", "Wrong alpha-valid rule")
    _require(alpha["invalid_rgb_fill"] == [0, 0, 0], "Invalid RGB must be black")
    _require(alpha["dark_rgb_is_validity_signal"] is False, "Dark RGB heuristic reintroduced")
    _require(
        alpha["building_polygon_invalid_fraction_operator"] == ">",
        "The rejection comparison must be strict",
    )
    _require(
        alpha["building_polygon_invalid_fraction_threshold"] == 0.5,
        "Wrong alpha-invalid rejection threshold",
    )
    _require(
        alpha["mask_loss_policy"] == "zero weight wherever alpha <= 0",
        "YOLO mask loss does not preserve IGNORE=255 semantics",
    )

    final_event = protocol["final_event"]
    _require(
        final_event["status"] == "DECLARED_AND_SEALED_PHASE_3",
        "Final event must be declared and sealed",
    )
    _require(
        final_event["canonical_name"] == "Hurricane Laura",
        "Unexpected final event",
    )
    _require(final_event["project_role"] == "final_test_only", "Wrong final-event role")
    _require(final_event["sealed_until_phase"] == 13, "Wrong final-event seal phase")
    _require(
        final_event["seal_config"] == "configs/yolov8_uav_final_event_seal.json",
        "Wrong final-event seal configuration",
    )
    _require(final_event["permitted_uses_before_freeze"] == [], "Final event is not sealed")
    for forbidden in ("checkpoint_selection", "threshold_selection", "early_stopping"):
        _require(forbidden in final_event["prohibited_uses"], f"Missing final-event ban: {forbidden}")

    selection = protocol["checkpoint_selection"]
    _require(selection["data_boundary"] == "development validation only", "Wrong selection boundary")
    _require(selection["ultralytics_best_pt_is_authoritative"] is False, "Default best.pt cannot select the model")

    artifacts = protocol["artifacts"]
    _require(
        REQUIRED_LOCAL_ONLY_ARTIFACTS <= set(artifacts["local_only"]),
        "Heavy or private run artifacts are not fully local-only",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/yolov8_uav_protocol.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.protocol.open("r", encoding="utf-8") as handle:
        protocol = json.load(handle)
    validate_protocol(protocol)
    logger.info(f"PASS: {args.protocol}")


if __name__ == "__main__":
    main()
