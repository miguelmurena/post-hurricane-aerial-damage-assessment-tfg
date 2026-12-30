"""Exact historical H/V transforms with the original ordinary TRAIN loader.

The index-only replay reconstructs the pinned native loader, not a new sampler.
It observes the actual sample order and optimizer budget during training.
"""
from __future__ import annotations

from pathlib import Path

import torch

from uavdamage.experiments.yolo.orthomosaic import orthomosaic_trainer
from uavdamage.experiments.yolo.orthomosaic.orthomosaic_trainer import (
    IdentityDataset as IdentityDataset,
    ordinary_schedule as ordinary_schedule,
)
from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import validate_profile
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import require


def trainer_class(profile, reference_arguments):
    profile = validate_profile(profile)
    require(profile["family"] == "a01_flips_hv_r160" and profile["seed"] == 17, "Only seed17 H/V flips")
    return orthomosaic_trainer.trainer_class(
        profile, reference_arguments, "flips_trace", "Flip epoch callback is missing",
    )


def check_batch(profile, loader, original, candidate, same):
    from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import flip_parameters

    changed = 0
    for i, name in enumerate(original["im_file"]):
        params = flip_parameters(profile, Path(name).stem, 0)
        dims = ([-1] if params["horizontal"] else []) + ([-2] if params["vertical"] else [])
        for key in ("img", "validity_masks"):
            expected = original[key][i].flip(dims) if dims else original[key][i]
            require(torch.equal(expected, candidate[key][i]), f"Exact flip/aligned alpha differs: {key}")
        changed += bool(dims)
    return changed, {"train_first_batch_exact_flip_and_alpha": True}


def loader_audit(config, fold, reference):
    return orthomosaic_trainer.loader_audit(config, fold, reference, trainer_class, check_batch)
