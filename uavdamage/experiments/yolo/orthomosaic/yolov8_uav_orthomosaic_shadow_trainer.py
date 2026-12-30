"""Frozen soft-shadow transform with the original ordinary TRAIN loader.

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
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import validate_profile
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import require


def trainer_class(profile, reference_arguments):
    profile = validate_profile(profile)
    require(profile["variant_id"] == "Y8-UAV-A05-SHADOW10-25-R160"
            and profile["family"] == "a05_cast_shadow" and profile["seed"] == 17, "Only seed17 soft shadows")
    require(profile["validation_augmentation"] == "none" and profile["train_only"] is True,
            "Shadow augmentation must remain TRAIN-only")
    return orthomosaic_trainer.trainer_class(
        profile, reference_arguments, "shadow_trace", "Shadow epoch callback is missing",
    )


def check_batch(profile, loader, original, candidate, same):
    from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import (
        a05_parameters,
        FrozenA05ShadowTransform,
    )

    changed = 0
    transforms = loader.dataset.transforms.transforms
    shadows = [t for t in transforms if isinstance(t, FrozenA05ShadowTransform)]
    require(len(shadows) == 1 and shadows[0].profile == profile, "Wrong TRAIN shadow transform")
    same(
        {k: v for k, v in original.items() if k != "img"},
        {k: v for k, v in candidate.items() if k != "img"},
        "TRAIN targets and validity",
    )
    for i, name in enumerate(original["im_file"]):
        params = a05_parameters(profile, Path(name).stem, 0)
        before, after = original["img"][i], candidate["img"][i]
        require(bool(torch.all(after <= before)), "Shadow brightened pixels")
        require(bool(torch.all(after[:, candidate["validity_masks"][i] == 0] == 0)), "Invalid RGB is not black")
        if not params["applied"]:
            require(torch.equal(before, after), "Non-applied shadow changed RGB")
        else:
            require(not torch.equal(before, after), "Applied shadow has no effect")
            changed += 1
    return changed, {
        "train_targets_and_validity_bit_exact": True,
        "frozen_shadow_in_real_train_loader": True,
        "train_first_batch_changed_images": changed,
    }


def loader_audit(config, fold, reference):
    return orthomosaic_trainer.loader_audit(config, fold, reference, trainer_class, check_batch)
