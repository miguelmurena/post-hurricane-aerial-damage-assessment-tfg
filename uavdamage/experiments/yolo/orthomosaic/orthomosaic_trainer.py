"""Native training and loader checks shared by the ordinary R160 pilots."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import require
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import RuntimeTrace, assert_control_arguments
from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer, ValiditySegmentationModel


class IdentityDataset:
    def __init__(self, sample_ids):
        """Freeze the ordered sample identifiers for a loader audit."""
        self.ids = tuple(sample_ids)

    def __len__(self):
        """Return the number of registered sample IDs."""
        return len(self.ids)

    def __getitem__(self, index):
        """Return the sample ID at the requested dataset index."""
        return self.ids[index]

    @staticmethod
    def collate_fn(batch):
        """Preserve sample IDs and their order when forming an audit batch."""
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


def trainer_class(profile, reference_arguments, trace_name, epoch_error, *, seed=17):
    """Build the ordinary trainer after the treatment has validated its own profile."""
    require(
        reference_arguments["seed"] == seed and reference_arguments["close_mosaic"] == 0,
        "Seed/reset behavior differs from paired ordinary control",
    )
    reference_arguments = dict(reference_arguments)

    class OrthomosaicPilotTrainer(ValiditySegmentationTrainer):
        augmentation_profile = profile

        def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
            """Construct the fold loader and check its sampling configuration."""
            loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
            if mode == "train":
                require(not hasattr(self, trace_name), "TRAIN rebuild/retry is not authorized")
                require(
                    batch_size == 16 and rank == -1 and self.args.workers == 0, "CPU batch16/workers0 required"
                )
                require(not loader.drop_last and not loader.sampler.replacement, "Ordinary sampling changed")
                self.pilot_trace = RuntimeTrace(
                    ordinary_schedule(Path(p).stem for p in loader.dataset.im_files)
                )
                # The brightness extension also reads the original treatment-specific attribute.
                setattr(self, trace_name, self.pilot_trace)
            else:
                require(loader.dataset.phase11_profile is None, "Held-out augmentation is prohibited")
            return loader

        def _build_train_pipeline(self):
            """Set up the training pipeline for the registered treatment."""
            super()._build_train_pipeline()
            assert_control_arguments(vars(self.args), reference_arguments)
            require(
                str(self.device) == "cpu" and type(self.optimizer).__name__ == "AdamW",
                "Control optimizer/device differs",
            )
            require(type(self.model) is ValiditySegmentationModel, "Original alpha-aware model/loss required")

        def preprocess_batch(self, batch):
            """Record batch evidence as part of the standard preprocessing step."""
            require(self.train_loader.dataset.phase11_epoch == self.epoch, epoch_error)
            self.pilot_trace.observe_batch(self.epoch, batch["im_file"])
            return super().preprocess_batch(batch)

        def optimizer_step(self):
            """Track optimizer updates for comparison with the control budget."""
            super().optimizer_step()
            self.pilot_trace.observe_optimizer_step()

        def _handle_nan_recovery(self, epoch):
            """Reject invalid losses or collapsed fitness instead of retrying an epoch."""
            finite = (self.loss is None or bool(self.loss.isfinite())) and (
                self.fitness is None or math.isfinite(self.fitness)
            )
            collapse = self.best_fitness and self.best_fitness > 0 and self.fitness == 0
            require(
                finite and not collapse, "Nonfinite loss/fitness or collapse; automatic retry is prohibited"
            )
            return False

    return OrthomosaicPilotTrainer


def loader_audit(config, fold, reference, trainer_class, check_batch, *, seed=17):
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
    require(cls.get_model is ValiditySegmentationTrainer.get_model, "Model factory changed")
    instances = []
    paired = seed == 29
    control = (trainer_class(None, reference["training"]["resolved_training_arguments"])
               if paired else ValiditySegmentationTrainer)
    for trainer_type in (control, cls):
        init_seeds(seed, deterministic=True)
        trainer = object.__new__(trainer_type)
        trainer.args, trainer.data = args, data
        trainer.model = SimpleNamespace(stride=torch.tensor([32]))
        trainer.device, trainer.epoch = torch.device("cpu"), 0
        instances.append(trainer)

    def same(a, b, title):
        """Compare loader fields exactly, including tensors, and reject mismatches."""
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
                init_seeds(seed, deterministic=True)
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
            schedule = instances[1].pilot_trace.schedule
            baseline_schedule = (instances[0].pilot_trace.schedule if paired else
                                 ordinary_schedule(Path(p).stem for p in loaders[0].dataset.im_files))
            require(schedule.epochs == baseline_schedule.epochs, "Ordinary index schedules differ")
            original, candidate = (next(iter(loader)) for loader in loaders)
            require(original["im_file"] == candidate["im_file"], "First batch IDs differ")
            require(torch.equal(original["cls"], candidate["cls"]), "Class labels changed")
            changed, treatment_checks = check_batch(
                config["profile"], loaders[1], original, candidate, same,
            )
            if paired:
                raw_control = original["img"].clone()
                processed_control = instances[0].preprocess_batch(original)
                require(
                    torch.equal(processed_control["img"], raw_control.float() / 255),
                    "Control RGB normalization differs",
                )
                require(instances[0].pilot_trace.batch_count == 1, "Control trace hook not exercised")
            raw = candidate["img"].clone()
            processed = instances[1].preprocess_batch(candidate)
            require(torch.equal(processed["img"], raw.float()/255), "RGB normalization differs")
            require(instances[1].pilot_trace.batch_count == 1, "Trace hook not exercised")
        finally:
            for loader in loaders:
                loader.close()
    require(checked_validation == fold["validation_rows"] and changed > 0, "Loader audit incomplete")
    evidence = ({"both_seed29_streams_traced": True, "seed": 29} if paired else
                {"historical_control_stream_limitation":
                 "Native order reconstructed; historical control did not log per-batch identities."})
    return schedule, {"status": "PASS", "ordinary_native_index_epochs": 30,
                     "validation_images_bit_exact": checked_validation, **treatment_checks,
                     "training_arguments_match": True, "original_model_factory": True,
                     "models_loaded": 0, "epochs_started": 0,
                     **evidence}
