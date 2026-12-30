"""Bind fixed bootstrap indices to the unchanged alpha-aware YOLO model."""
from __future__ import annotations

import math

from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import require, build_index_loader
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import RuntimeTrace, assert_control_arguments
from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer, ValiditySegmentationModel


def trainer_class(schedule, reference_arguments):
    """Own dispatch, reusing audited generic stream/budget trace without edits."""
    require(len(schedule.epochs) == 30, "Trainer requires the frozen 30-epoch budget")
    require(
        reference_arguments.get("seed") == schedule.member_seed,
        "Bootstrap member must match the paired control's training seed",
    )
    reference_arguments = dict(reference_arguments)

    class StratifiedBootstrapTrainer(ValiditySegmentationTrainer):
        augmentation_profile = None

        def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
            if mode != "train":
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            require(not hasattr(self, "bootstrap_trace"), "TRAIN rebuild/retry is not authorized")
            require(batch_size == 16 and rank == -1 and self.args.workers == 0, "CPU batch16/workers0 required")
            self.bootstrap_trace = RuntimeTrace(schedule)
            return build_index_loader(
                schedule, self.build_dataset(dataset_path, mode="train", batch=batch_size)
            )

        def _build_train_pipeline(self):
            super()._build_train_pipeline()
            assert_control_arguments(vars(self.args), reference_arguments)
            require(
                str(self.device) == "cpu" and type(self.optimizer).__name__ == "AdamW",
                "Control optimizer/device differs",
            )
            require(type(self.model) is ValiditySegmentationModel, "Original alpha-aware model/loss required")

        def preprocess_batch(self, batch):
            self.bootstrap_trace.observe_batch(self.epoch, batch["im_file"])
            return super().preprocess_batch(batch)

        def optimizer_step(self):
            super().optimizer_step()
            self.bootstrap_trace.observe_optimizer_step()

        def _handle_nan_recovery(self, epoch):
            finite = (self.loss is None or bool(self.loss.isfinite())) and (
                self.fitness is None or math.isfinite(self.fitness)
            )
            collapse = self.best_fitness and self.best_fitness > 0 and self.fitness == 0
            require(
                finite and not collapse,
                "Nonfinite loss/fitness or collapse; automatic training retry is prohibited",
            )
            return False

    return StratifiedBootstrapTrainer
