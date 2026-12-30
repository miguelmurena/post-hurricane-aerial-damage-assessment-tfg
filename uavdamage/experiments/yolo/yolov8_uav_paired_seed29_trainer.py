"""Paired seed-29 control and flip trainers with both sample streams traced."""
from uavdamage.experiments.yolo.orthomosaic import orthomosaic_trainer
from uavdamage.experiments.yolo.orthomosaic.orthomosaic_trainer import (
    IdentityDataset as IdentityDataset,
    ordinary_schedule as ordinary_schedule,
)
from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_trainer import check_batch
from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import validate_profile
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import require


def trainer_class(profile, reference_arguments):
    profile = validate_profile(profile) if profile is not None else None
    require(
        profile is None or (profile["family"] == "a01_flips_hv_r160" and profile["seed"] == 29),
        "Only seed29 control or H/V flips",
    )
    return orthomosaic_trainer.trainer_class(
        profile,
        reference_arguments,
        "flips_trace",
        "Flip epoch callback is missing",
        seed=29,
    )


def loader_audit(config, fold, reference):
    return orthomosaic_trainer.loader_audit(
        config, fold, reference, trainer_class, check_batch, seed=29,
    )
