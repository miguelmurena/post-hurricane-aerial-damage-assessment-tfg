"""Isolated, training-only positive BCE weighting for the four UAV classes.

The existing alpha-aware loss, target assignment, normalization, dataset and
ordinary loader are inherited unchanged. This is not a grouped binary loss.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from uavdamage.validity.yolov8_uav_validity import (
    MaskedV8SegmentationLoss, ValiditySegmentationModel, ValiditySegmentationTrainer,
)

CLASS_NAMES = ("no damage", "minor damage", "major damage", "destroyed")
POSITIVE_WEIGHTS = (1.0, 1.0, 2.0, 2.0)


class PositiveOnlyBCE(nn.Module):
    """Weight only positive soft-target terms; default to ordinary validation."""

    def __init__(self, weights=POSITIVE_WEIGHTS):
        super().__init__()
        weights = torch.as_tensor(weights, dtype=torch.float32)
        if weights.shape != (4,) or not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Expected four finite positive class weights")
        self.register_buffer("positive_weights", weights.clone())
        self.enabled = False

    def forward(self, logits, targets):
        if logits.shape != targets.shape or logits.shape[-1] != 4:
            raise ValueError("Expected matching logits/soft targets with four classes last")
        weights = self.positive_weights.to(device=logits.device, dtype=logits.dtype) if self.enabled else None
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weights, reduction="none")


class SeverePositiveSegmentationLoss(MaskedV8SegmentationLoss):
    def __init__(self, model):
        super().__init__(model)
        if self.nc != 4 or self.class_weights is not None:
            raise ValueError("Four classes and no additional symmetric class weighting required")
        self.bce = PositiveOnlyBCE().to(self.device)


class SeverePositiveSegmentationModel(ValiditySegmentationModel):
    def init_criterion(self):
        if getattr(self, "end2end", False):
            raise ValueError("Only the registered non-end-to-end YOLOv8n-seg head is supported")
        return SeverePositiveSegmentationLoss(self)

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if not isinstance(self.criterion, SeverePositiveSegmentationLoss):
            raise TypeError("Unexpected criterion: positive weighting would not be applied")
        self.criterion.bce.enabled = bool(self.training)
        try:
            return super().loss(batch, preds)
        finally:
            # No model reference in the loss: checkpoint serialization and EMA
            # copying remain safe. Every train/eval call sets its own mode.
            self.criterion.bce.enabled = False


class SeverePositiveSegmentationTrainer(ValiditySegmentationTrainer):
    """Same ordinary image stream; only model criterion dispatch changes."""

    augmentation_profile = None

    def get_model(self, cfg=None, weights=None, verbose=True):
        names = self.data["names"]
        names = tuple(names[i] for i in range(4)) if isinstance(names, dict) else tuple(names)
        if names != CLASS_NAMES or self.data["nc"] != 4 or self.data["channels"] != 3:
            raise ValueError("Frozen four-class order and three RGB channels required")
        model = self.set_model_names_for_load(SeverePositiveSegmentationModel(
            cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose,
        ))
        if weights:
            model.load(weights)
        return model
