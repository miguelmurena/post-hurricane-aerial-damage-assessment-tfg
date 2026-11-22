"""Frozen soft-shadow transform with the original ordinary TRAIN loader.

The index-only replay reconstructs the pinned native loader, not a new sampler.
It observes the actual sample order and optimizer budget during training.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

from scripts.yolov8_uav_phase11_frozen_transforms import validate_profile
from scripts.yolov8_uav_repeat_factor_sampling import require
from scripts.yolov8_uav_repeat_factor_trainer import RuntimeTrace, assert_control_arguments
from scripts.yolov8_uav_validity import ValiditySegmentationTrainer, ValiditySegmentationModel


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


def trainer_class(profile, reference_arguments):
    profile = validate_profile(profile)
    require(profile["variant_id"] == "Y8-UAV-A05-SHADOW10-25-R160"
            and profile["family"] == "a05_cast_shadow" and profile["seed"] == 17, "Only seed17 soft shadows")
    require(profile["validation_augmentation"] == "none" and profile["train_only"] is True,
            "Shadow augmentation must remain TRAIN-only")
    require(reference_arguments["seed"] == 17 and reference_arguments["close_mosaic"] == 0,
            "Seed/reset behavior differs from paired ordinary control")
    reference_arguments = dict(reference_arguments)

    class OrthomosaicShadowTrainer(ValiditySegmentationTrainer):
        augmentation_profile = profile

        def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
            loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
            if mode == "train":
                require(not hasattr(self, "shadow_trace"), "TRAIN rebuild/retry is not authorized")
                require(batch_size == 16 and rank == -1 and self.args.workers == 0, "CPU batch16/workers0 required")
                require(not loader.drop_last and not loader.sampler.replacement, "Ordinary sampling changed")
                self.shadow_trace = RuntimeTrace(ordinary_schedule(Path(p).stem for p in loader.dataset.im_files))
            else:
                require(loader.dataset.phase11_profile is None, "Held-out augmentation is prohibited")
            return loader

        def _build_train_pipeline(self):
            super()._build_train_pipeline()
            assert_control_arguments(vars(self.args), reference_arguments)
            require(str(self.device) == "cpu" and type(self.optimizer).__name__ == "AdamW", "Control optimizer/device differs")
            require(type(self.model) is ValiditySegmentationModel, "Original alpha-aware model/loss required")

        def preprocess_batch(self, batch):
            require(self.train_loader.dataset.phase11_epoch == self.epoch, "Shadow epoch callback is missing")
            self.shadow_trace.observe_batch(self.epoch, batch["im_file"])
            return super().preprocess_batch(batch)

        def optimizer_step(self):
            super().optimizer_step()
            self.shadow_trace.observe_optimizer_step()

        def _handle_nan_recovery(self, epoch):
            finite = (self.loss is None or bool(self.loss.isfinite())) and (self.fitness is None or math.isfinite(self.fitness))
            collapse = self.best_fitness and self.best_fitness > 0 and self.fitness == 0
            require(finite and not collapse, "Nonfinite loss/fitness or collapse; automatic retry is prohibited")
            return False

    return OrthomosaicShadowTrainer


def loader_audit(config, fold, reference):
    """Check real TRAIN geometry and all held-out tensors, without a model."""
    import torch
    import yaml
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.torch_utils import init_seeds
    from scripts import run_yolov8_uav_orthomosaic_resampling_seed17 as legacy
    from scripts.yolov8_uav_phase11_frozen_transforms import a05_parameters, FrozenA05ShadowTransform

    resolved = legacy.run_config(config, fold, "control")
    arguments = legacy.shared.training_arguments(resolved, Path(config["local_output_root"]) / "unexecuted")
    arguments.update(task="segment", mode="train", model=str(legacy.ROOT / config["weights"]["local_path"]))
    args = get_cfg(overrides=arguments)
    assert_control_arguments(dict(vars(args), warmup_bias_lr=0.), reference["training"]["resolved_training_arguments"])
    data = yaml.safe_load((legacy.ROOT / fold["dataset_yaml"]).read_text())
    data.update(nc=4, channels=3)
    cls = trainer_class(config["profile"], reference["training"]["resolved_training_arguments"])
    require(cls.get_model is ValiditySegmentationTrainer.get_model, "Model factory changed")
    instances = []
    for trainer_type in (ValiditySegmentationTrainer, cls):
        init_seeds(17, deterministic=True)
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
                init_seeds(17, deterministic=True)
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
            baseline_schedule = ordinary_schedule(Path(p).stem for p in loaders[0].dataset.im_files)
            require(schedule.epochs == baseline_schedule.epochs, "Ordinary index schedules differ")
            original, candidate = (next(iter(loader)) for loader in loaders)
            require(original["im_file"] == candidate["im_file"], "First batch IDs differ")
            require(torch.equal(original["cls"], candidate["cls"]), "Class labels changed")
            transforms = loaders[1].dataset.transforms.transforms
            shadows = [t for t in transforms if isinstance(t, FrozenA05ShadowTransform)]
            require(len(shadows) == 1 and shadows[0].profile == config["profile"], "Wrong TRAIN shadow transform")
            same({k: v for k, v in original.items() if k != "img"},
                 {k: v for k, v in candidate.items() if k != "img"}, "TRAIN targets and validity")
            for i, name in enumerate(original["im_file"]):
                params = a05_parameters(config["profile"], Path(name).stem, 0)
                before, after = original["img"][i], candidate["img"][i]
                require(bool(torch.all(after <= before)), "Shadow brightened pixels")
                require(bool(torch.all(after[:, candidate["validity_masks"][i] == 0] == 0)), "Invalid RGB is not black")
                if not params["applied"]:
                    require(torch.equal(before, after), "Non-applied shadow changed RGB")
                else:
                    require(not torch.equal(before, after), "Applied shadow has no effect")
                    changed += 1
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
                     "historical_control_stream_limitation": "Native order reconstructed; historical control did not log per-batch identities."}
