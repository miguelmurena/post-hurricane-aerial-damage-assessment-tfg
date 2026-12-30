"""Frozen soft-shadow transform with the original ordinary TRAIN loader.

The index-only replay reconstructs the pinned native loader, not a new sampler.
It observes the actual sample order and optimizer budget during training.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import (
    validate_profile as historical_validate_profile,
)
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import require
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import RuntimeTrace, assert_control_arguments
from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer, ValiditySegmentationModel


class IdentityDataset:
    def __init__(self, sample_ids):
        self.ids = tuple(sample_ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self.ids[index]

    @staticmethod
    def collate_fn(batch):
        return batch


def ordinary_schedule(sample_ids):
    """Use the same native generator, batch sampler and epoch boundaries."""
    from ultralytics.data.build import build_dataloader

    ids = tuple(sample_ids)
    require(len(ids) == len(set(ids)) and len(ids) >= 16, "Invalid ordinary population")
    loader = build_dataloader(IdentityDataset(ids), batch=16, workers=0, shuffle=True, rank=-1)
    epochs = []
    try:
        for _ in range(30):
            epoch = tuple(s for batch in loader for s in batch)
            require(len(epoch) == len(ids) and set(epoch) == set(ids), "Ordinary epoch coverage differs")
            epochs.append(epoch)
    finally:
        loader.close()
    return SimpleNamespace(sample_ids=ids, epochs=tuple(epochs))



def validate_replication_profile(profile):
    seed = profile.get("seed")
    require(type(seed) is int and seed in (17, 29, 43), "Only registered shadow seeds17/29/43")
    frozen = historical_validate_profile(dict(profile, seed=17))
    require(frozen["variant_id"] == "Y8-UAV-A05-SHADOW10-25-R160", "Wrong shadow variant")
    require(frozen["direction_degrees_uniform"] == [0., 180.] and frozen["train_only"] is True
            and frozen["validation_augmentation"] == "none", "Shadow scope/direction changed")
    return dict(frozen, seed=seed)


def replication_parameters(profile, sample_id, epoch):
    from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import deterministic_rng
    frozen = validate_replication_profile(profile)
    rng = deterministic_rng(frozen["variant_id"], frozen["seed"], epoch, sample_id)
    if not bool(rng.random() < .5):
        return {"applied": False, "sample_id": sample_id, "epoch": epoch}
    return {"applied": True, "sample_id": sample_id, "epoch": epoch,
            "direction_degrees": float(rng.uniform(0., 180.)),
            "building_coverage": float(rng.uniform(*frozen["building_coverage_uniform"])),
            "transmission": float(rng.uniform(*frozen["transmission_uniform"])),
            "gaussian_radius_px": float(rng.uniform(*frozen["gaussian_radius_px_uniform"]))}


from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import (
    FrozenA05ShadowTransform,
    sample_id_from_labels,
)


class ReplicatedShadowTransform(FrozenA05ShadowTransform):
    """Reuse every frozen image/geometry operation; extend only the RNG seed key."""
    def __init__(self, profile):
        self.profile = validate_replication_profile(profile)
        self.variant_id, self.seed = self.profile["variant_id"], self.profile["seed"]

    def get_params(self, labels):
        return replication_parameters(self.profile, sample_id_from_labels(labels), int(labels.get("_phase11_epoch", 0)))


def trainer_class(profile, reference_arguments):
    profile = validate_replication_profile(profile) if profile is not None else None
    seed = reference_arguments["seed"]
    require(
        seed in (29, 43) and (profile is None or profile["seed"] == seed), "Only paired seed29/43 replication"
    )
    require(
        reference_arguments["close_mosaic"] == 0, "Seed/reset behavior differs from paired ordinary control"
    )
    reference_arguments = dict(reference_arguments)

    class OrthomosaicShadowTrainer(ValiditySegmentationTrainer):
        # The frozen factory validates seed17. Build its unchanged no-treatment
        # dataset, then insert the subclassed frozen renderer before Format.
        augmentation_profile = None
        replication_profile = profile

        def build_dataset(self, img_path, mode="train", batch=None):
            dataset = super().build_dataset(img_path, mode, batch)
            if mode == "train" and profile is not None:
                require(dataset.phase11_profile is None, "Unexpected upstream treatment")
                from uavdamage.validity.yolov8_uav_validity import RestoreInvalidPixels

                pipeline = dataset.transforms.transforms
                pipeline[-1:-1] = [ReplicatedShadowTransform(profile), RestoreInvalidPixels()]
                dataset.phase11_profile = dict(profile)
            return dataset

        def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
            loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
            if mode == "train":
                require(not hasattr(self, "shadow_trace"), "TRAIN rebuild/retry is not authorized")
                require(
                    batch_size == 16 and rank == -1 and self.args.workers == 0, "CPU batch16/workers0 required"
                )
                require(not loader.drop_last and not loader.sampler.replacement, "Ordinary sampling changed")
                self.shadow_trace = RuntimeTrace(
                    ordinary_schedule(Path(p).stem for p in loader.dataset.im_files)
                )
            else:
                require(loader.dataset.phase11_profile is None, "Held-out augmentation is prohibited")
            return loader

        def _build_train_pipeline(self):
            super()._build_train_pipeline()
            assert_control_arguments(vars(self.args), reference_arguments)
            require(
                str(self.device) == "cpu" and type(self.optimizer).__name__ == "AdamW",
                "Control optimizer/device differs",
            )
            require(type(self.model) is ValiditySegmentationModel, "Original alpha-aware model/loss required")

        def preprocess_batch(self, batch):
            require(self.train_loader.dataset.phase11_epoch == self.epoch, "Shadow epoch callback is missing")
            self.shadow_trace.observe_batch(self.epoch, batch["im_file"])
            return super().preprocess_batch(batch)

        def optimizer_step(self):
            super().optimizer_step()
            self.shadow_trace.observe_optimizer_step()

        def _handle_nan_recovery(self, epoch):
            finite = (self.loss is None or bool(self.loss.isfinite())) and (
                self.fitness is None or math.isfinite(self.fitness)
            )
            collapse = self.best_fitness and self.best_fitness > 0 and self.fitness == 0
            require(
                finite and not collapse, "Nonfinite loss/fitness or collapse; automatic retry is prohibited"
            )
            return False

    return OrthomosaicShadowTrainer


def loader_audit(config, fold, reference):
    """Check real TRAIN geometry and all held-out tensors, without a model."""
    import torch
    import yaml
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.torch_utils import init_seeds
    from uavdamage.experiments.yolo.orthomosaic import run_yolov8_uav_orthomosaic_resampling_seed17 as legacy
    

    resolved = legacy.run_config(config, fold, "control")
    arguments = legacy.shared.training_arguments(resolved, Path(config["local_output_root"]) / "unexecuted")
    arguments.update(task="segment", mode="train", model=str(legacy.ROOT / config["weights"]["local_path"]))
    args = get_cfg(overrides=arguments)
    assert_control_arguments(dict(vars(args), warmup_bias_lr=0.), reference["training"]["resolved_training_arguments"])
    data = yaml.safe_load((legacy.ROOT / fold["dataset_yaml"]).read_text())
    data.update(nc=4, channels=3)
    cls = trainer_class(config["profile"], reference["training"]["resolved_training_arguments"])
    control_cls = trainer_class(None, reference["training"]["resolved_training_arguments"])
    require(cls.get_model is ValiditySegmentationTrainer.get_model, "Model factory changed")
    instances = []
    for trainer_type in (control_cls, cls):
        init_seeds(config["training"]["seed"], deterministic=True)
        trainer = object.__new__(trainer_type)
        trainer.args, trainer.data = args, data
        trainer.model = SimpleNamespace(stride=torch.tensor([32]))
        trainer.device, trainer.epoch = torch.device("cpu"), 0
        instances.append(trainer)

    def same(a, b, title):
        require(a.keys() == b.keys(), f"{title} fields differ")
        for key in a:
            require(torch.equal(a[key], b[key]) if isinstance(a[key], torch.Tensor) else a[key] == b[key],
                    f"{title} differs: {key}")

    checked_validation, changed = 0, 0
    schedule = None
    for mode in ("train", "val"):
        loaders = []
        try:
            for trainer in instances:
                init_seeds(config["training"]["seed"], deterministic=True)
                loader = trainer.get_dataloader(str(Path(data["path"]) / data[mode]), 16, -1, mode)
                if mode == "train":
                    trainer.train_loader = loader
                loaders.append(loader)
            require(loaders[0].dataset.im_files == loaders[1].dataset.im_files, "Population/order differs")
            if mode == "val":
                for original, candidate in zip(*loaders, strict=True):
                    same(original, candidate, "Held-out tensor batch")
                    checked_validation += len(original["im_file"])
                continue
            schedule = instances[1].shadow_trace.schedule
            baseline_schedule = instances[0].shadow_trace.schedule
            require(schedule.epochs == baseline_schedule.epochs, "Ordinary index schedules differ")
            original, candidate = (next(iter(loader)) for loader in loaders)
            require(original["im_file"] == candidate["im_file"], "First batch IDs differ")
            require(torch.equal(original["cls"], candidate["cls"]), "Class labels changed")
            transforms = loaders[1].dataset.transforms.transforms
            shadows = [t for t in transforms if isinstance(t, ReplicatedShadowTransform)]
            require(len(shadows) == 1 and shadows[0].profile == config["profile"], "Wrong TRAIN shadow transform")
            same({k: v for k, v in original.items() if k != "img"},
                 {k: v for k, v in candidate.items() if k != "img"}, "TRAIN targets and validity")
            for i, name in enumerate(original["im_file"]):
                params = replication_parameters(config["profile"], Path(name).stem, 0)
                before, after = original["img"][i], candidate["img"][i]
                require(bool(torch.all(after <= before)), "Shadow brightened pixels")
                require(bool(torch.all(after[:, candidate["validity_masks"][i] == 0] == 0)), "Invalid RGB is not black")
                if not params["applied"]:
                    require(torch.equal(before, after), "Non-applied shadow changed RGB")
                else:
                    require(not torch.equal(before, after), "Applied shadow has no effect")
                    changed += 1
            raw_control = original["img"].clone()
            processed_control = instances[0].preprocess_batch(original)
            require(torch.equal(processed_control["img"], raw_control.float()/255), "Control normalization changed")
            require(instances[0].shadow_trace.batch_count == 1, "Control trace not exercised")
            raw = candidate["img"].clone()
            processed = instances[1].preprocess_batch(candidate)
            require(torch.equal(processed["img"], raw.float()/255), "RGB normalization differs")
            require(instances[1].shadow_trace.batch_count == 1, "Trace hook not exercised")
        finally:
            for loader in loaders:
                loader.close()
    require(checked_validation == fold["validation_rows"] and changed > 0, "Loader audit incomplete")
    return schedule, {"status": "PASS", "ordinary_native_index_epochs": 30,
                     "validation_images_bit_exact": checked_validation, "train_targets_and_validity_bit_exact": True,
                     "frozen_shadow_in_real_train_loader": True, "train_first_batch_changed_images": changed,
                     "training_arguments_match": True, "original_model_factory": True,
                     "models_loaded": 0, "epochs_started": 0,
                     "paired_native_streams_traced": True, "seed": config["training"]["seed"]}
