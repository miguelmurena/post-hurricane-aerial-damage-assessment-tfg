"""Frozen H/V reflections followed by independent mild multiplicative brightness."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_trainer import (
    trainer_class as flips_trainer_class,
    ordinary_schedule as ordinary_schedule,
)
from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import FrozenFlipHVTransform
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import require

BRIGHTNESS = {"factor_uniform": [0.9, 1.1], "application_probability": 1.0,
              "operation": "multiply_rgb_clip_rint_uint8", "rng_namespace": "flips_brightness_v1",
              "invalid_rgb_fill": 0}


def validate_profile(profile):
    require(profile["family"] == "flips_brightness_r160" and profile["seed"] == 17,
            "Only the registered seed17 combination is allowed")
    require(profile["train_only"] is True and profile["validation_augmentation"] == "none",
            "Augmentation must remain TRAIN-only")
    require(profile["brightness"] == BRIGHTNESS, "Brightness parameters changed")
    require(profile["flips"]["seed"] == 17 and profile["flips"]["family"] == "a01_flips_hv_r160",
            "Frozen flip profile required")


def brightness_factor(profile, sample_id, epoch):
    validate_profile(profile)
    require(isinstance(epoch, int) and 0 <= epoch < 30, "Unexpected brightness epoch")
    key = f"{profile['brightness']['rng_namespace']}|17|{epoch}|{sample_id}"
    # Independent of Python/NumPy/Torch global RNGs and the existing flip RNG.
    unit = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64
    return 0.9 + 0.2 * unit


class MildBrightnessTransform:
    def __init__(self, profile):
        validate_profile(profile)
        self.profile = profile

    def __call__(self, labels):
        factor = brightness_factor(self.profile, Path(labels["im_file"]).stem,
                                   int(labels.get("_phase11_epoch", 0)))
        image = labels["img"]
        require(image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3,
                "Expected uint8 RGB/BGR input")
        result = np.rint(np.clip(image.astype(np.float64) * factor, 0, 255)).astype(np.uint8)
        if "semantic_mask" in labels:
            result[np.asarray(labels["semantic_mask"]) == 255] = 0
        labels["img"] = np.ascontiguousarray(result)
        return labels


def trainer_class(profile, reference_arguments):
    validate_profile(profile)
    base = flips_trainer_class(profile["flips"], reference_arguments)

    class OrthomosaicFlipsBrightnessTrainer(base):
        def build_dataset(self, img_path, mode="train", batch=None):
            dataset = super().build_dataset(img_path, mode, batch)
            if mode == "train":
                transforms = dataset.transforms.transforms
                indices = [i for i, t in enumerate(transforms) if isinstance(t, FrozenFlipHVTransform)]
                require(len(indices) == 1, "Exactly one frozen flip transform is required")
                transforms.insert(indices[0] + 1, MildBrightnessTransform(profile))
            return dataset

    return OrthomosaicFlipsBrightnessTrainer


def loader_audit(config, fold, reference):
    """Compare real loaders to flips: identical targets/order; clean held-out tensors."""
    import torch
    import yaml
    from types import SimpleNamespace
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.torch_utils import init_seeds
    from uavdamage.experiments.yolo.orthomosaic import run_yolov8_uav_orthomosaic_resampling_seed17 as legacy
    from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_trainer import (
        loader_audit as flips_loader_audit,
    )
    from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer
    from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import assert_control_arguments

    # First establish original R160 -> flips pairing using the frozen audit.
    flip_config = dict(config, profile=config["profile"]["flips"])
    schedule, original_check = flips_loader_audit(flip_config, fold, reference)
    resolved = legacy.run_config(config, fold, "control")
    arguments = legacy.shared.training_arguments(resolved, Path(config["local_output_root"]) / "unexecuted")
    arguments.update(task="segment", mode="train", model=str(legacy.ROOT / config["weights"]["local_path"]))
    args = get_cfg(overrides=arguments)
    refargs = reference["training"]["resolved_training_arguments"]
    assert_control_arguments(dict(vars(args), warmup_bias_lr=0.0), refargs)
    data = yaml.safe_load((legacy.ROOT / fold["dataset_yaml"]).read_text())
    data.update(nc=4, channels=3)
    classes = (
        flips_trainer_class(config["profile"]["flips"], refargs),
        trainer_class(config["profile"], refargs),
    )
    instances = []
    for cls in classes:
        require(cls.get_model is ValiditySegmentationTrainer.get_model, "Model factory changed")
        trainer = object.__new__(cls)
        trainer.args, trainer.data = args, data
        trainer.model = SimpleNamespace(stride=torch.tensor([32]))
        trainer.device, trainer.epoch = torch.device("cpu"), 0
        instances.append(trainer)
    checked, changed = 0, 0
    for mode in ("train", "val"):
        loaders = []
        try:
            for trainer in instances:
                init_seeds(17, deterministic=True)
                loader = trainer.get_dataloader(str(Path(data["path"]) / data[mode]), 16, -1, mode)
                if mode == "train":
                    trainer.train_loader = loader
                loaders.append(loader)
            require(loaders[0].dataset.im_files == loaders[1].dataset.im_files, "Sample order differs")
            if mode == "train":
                require(instances[1].flips_trace.schedule.epochs == schedule.epochs, "Native schedule differs")
                pairs = [(next(iter(loaders[0])), next(iter(loaders[1])))]
            else:
                pairs = zip(*loaders, strict=True)
            for original, candidate in pairs:
                require(original.keys() == candidate.keys(), "Loader fields differ")
                for key in original:
                    if mode == "train" and key == "img":
                        continue
                    a, b = original[key], candidate[key]
                    require(
                        torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b,
                        f"Non-RGB target or validation field changed: {key}",
                    )
                if mode == "val":
                    checked += len(original["im_file"])
                    continue
                for i, path in enumerate(original["im_file"]):
                    factor = brightness_factor(config["profile"], Path(path).stem, 0)
                    expected = torch.round(torch.clamp(original["img"][i].double() * factor, 0, 255)).to(
                        torch.uint8
                    )
                    require(torch.equal(expected, candidate["img"][i]), "Unexpected brightness RGB")
                    changed += int(not torch.equal(original["img"][i], candidate["img"][i]))
                raw = candidate["img"].clone()
                processed = instances[1].preprocess_batch(candidate)
                require(torch.equal(processed["img"], raw.float() / 255), "RGB normalization changed")
                require(instances[1].flips_trace.batch_count == 1, "Trace hook not exercised")
        finally:
            for loader in loaders:
                loader.close()
    require(checked == fold["validation_rows"] and changed > 0, "Incomplete real-loader audit")
    return schedule, {
        **original_check,
        "brightness_vs_flips_validation_images_bit_exact": checked,
        "brightness_vs_flips_targets_bit_exact": True,
        "first_batch_brightness_pixels_exact": True,
        "flip_decisions_unchanged": True,
    }
