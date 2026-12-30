"""Bind the frozen RFS stream to the alpha-aware trainer and audit actual work."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import (
    build_index_loader, planned_budget, require, sequence_hash,
)
from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer


def assert_control_arguments(actual, reference):
    # Output locations and the model's display name cannot affect optimization.
    allowed = {"project", "name", "save_dir", "model"}
    differences = {k: (actual.get(k), v) for k, v in reference.items()
                   if k not in allowed and actual.get(k) != v}
    require(not differences, f"Training arguments differ from the paired control: {differences}")


class RuntimeTrace:
    """Validate each actual training batch, including partial epoch-end batches."""

    def __init__(self, schedule):
        self.schedule = schedule
        self.budget = planned_budget(len(schedule.sample_ids))
        self.batch_count = 0
        self.draw_count = 0
        self.digest = hashlib.sha256()
        self.optimizer_indices = []

    def observe_batch(self, epoch, paths):
        nb = self.budget["batches_per_epoch"]
        expected_epoch, batch_index = divmod(self.batch_count, nb)
        require(expected_epoch < 30 and epoch == expected_epoch, "Epoch replay or extra epoch detected")
        expected = self.schedule.epochs[epoch][batch_index * 16 : (batch_index + 1) * 16]
        actual = tuple(Path(p).stem for p in paths)
        require(actual == expected, "Actual training batch differs from the frozen RFS identities/order")
        for sid in actual:
            self.digest.update((sid + "\n").encode())
        self.batch_count += 1
        self.draw_count += len(actual)

    def observe_optimizer_step(self):
        index = self.batch_count - 1
        require(
            index >= 0 and (not self.optimizer_indices or index > self.optimizer_indices[-1]),
            "Unexpected or duplicate optimizer step",
        )
        self.optimizer_indices.append(index)

    def finish(self):
        require(self.batch_count == self.budget["total_batches"], "Actual batch budget differs")
        require(self.draw_count == self.budget["total_presentations"], "Actual presentation budget differs")
        require(
            len(self.optimizer_indices) == self.budget["planned_optimizer_updates"],
            "Optimizer update count differs",
        )
        require(
            sequence_hash(self.optimizer_indices) == self.budget["optimizer_step_indices_sha256"],
            "Actual optimizer update positions differ from the control schedule",
        )
        require(
            self.digest.hexdigest() == sequence_hash(s for e in self.schedule.epochs for s in e),
            "Actual sample stream hash differs",
        )
        return {
            "status": "PASS",
            "epochs": 30,
            "batches": self.batch_count,
            "presentations": self.draw_count,
            "optimizer_updates": len(self.optimizer_indices),
            "optimizer_step_indices_sha256": sequence_hash(self.optimizer_indices),
            "sample_stream_sha256": self.digest.hexdigest(),
            "budget": {**self.budget, "actual_optimizer_steps_observed": True},
        }


def trainer_class(schedule, reference_arguments):
    class RepeatFactorTrainer(ValiditySegmentationTrainer):
        augmentation_profile = None

        def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
            if mode != "train":
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            require(not hasattr(self, "rfs_trace"), "Rebuilding TRAIN/retrying is not authorized")
            require(batch_size == 16 and rank == -1 and self.args.workers == 0,
                    "Only the registered CPU batch-16, workers-0 loader is supported")
            self.rfs_trace = RuntimeTrace(schedule)
            dataset = self.build_dataset(dataset_path, mode="train", batch=batch_size)
            return build_index_loader(schedule, dataset)

        def _build_train_pipeline(self):
            super()._build_train_pipeline()
            assert_control_arguments(vars(self.args), reference_arguments)
            require(str(self.device) == "cpu" and type(self.optimizer).__name__ == "AdamW",
                    "Optimizer/device differ from paired control")

        def preprocess_batch(self, batch):
            self.rfs_trace.observe_batch(self.epoch, batch["im_file"])
            return super().preprocess_batch(batch)

        def optimizer_step(self):
            super().optimizer_step()
            self.rfs_trace.observe_optimizer_step()

        def _handle_nan_recovery(self, epoch):
            # The upstream recovery replays an epoch, violating the fixed budget.
            finite_loss = self.loss is None or bool(self.loss.isfinite())
            finite_fitness = self.fitness is None or math.isfinite(self.fitness)
            collapse = self.best_fitness and self.best_fitness > 0 and self.fitness == 0
            require(finite_loss and finite_fitness and not collapse,
                    "Non-finite loss/fitness or fitness collapse: automatic retry is not authorized")
            return False

    return RepeatFactorTrainer
