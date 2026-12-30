"""Offline preparation of UAV-P01 losses for native YOLO11/YOLO26 models.

Uses the installed, pinned Ultralytics API without modifying historical code.
Importing this module never downloads weights or starts scientific training.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils.loss import E2ELoss

from uavdamage.validity.yolov8_uav_validity import (
    MaskedV8SegmentationLoss,
    ValiditySegmentationTrainer,
)


class ValiditySemanticBCEDice(nn.Module):
    """Exclude alpha-invalid pixels from both native semantic BCE and Dice.

    With all-valid inputs this is the native BCEDiceLoss (0.5/0.5, smooth=1).
    Validity is supplied by the loss call, not inferred from RGB or targets.
    Entirely invalid samples do not affect the semantic batch mean.
    """

    def __init__(self):
        super().__init__()
        self.validity = None

    def forward(self, logits, target):
        if self.validity is None:
            raise RuntimeError("Semantic loss requires alpha validity")
        if logits.ndim != 4 or target.ndim != 4:
            raise ValueError("Semantic logits/targets must be BCHW")
        if target.shape[:2] != logits.shape[:2]:
            raise ValueError("Semantic batch/class shape mismatch")
        if self.validity.ndim != 3 or self.validity.shape[0] != logits.shape[0]:
            raise ValueError("Validity must be BHW with the same batch")
        if not torch.all((self.validity == 0) | (self.validity == 1)):
            raise ValueError("Validity must be binary")
        size = logits.shape[-2:]
        if target.shape[-2:] != size:
            target = F.interpolate(target, size, mode="nearest")
        valid = F.interpolate(self.validity[:, None].to(logits), size, mode="nearest")
        support = valid.sum((1, 2, 3))
        active = support > 0
        if not active.any():
            return logits.sum() * 0
        # Native BCE is a global pixel mean. Retain it over valid pixels.
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        bce = (bce * valid).sum() / (support.sum() * logits.shape[1])
        probability = logits.sigmoid() * valid
        target = target * valid
        intersection = (probability * target).sum((2, 3))
        union = probability.sum((2, 3)) + target.sum((2, 3))
        dice = (1 - (2 * intersection + 1) / (union + 1)).mean(1)[active].mean()
        return 0.5 * bce + 0.5 * dice


class NativeValiditySegmentationLoss(MaskedV8SegmentationLoss):
    """Keep native assignment/box/class terms and protect both mask losses."""

    def __init__(self, model, tal_topk=10, tal_topk2=None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.bcedice_loss = ValiditySemanticBCEDice()

    def loss(self, preds, batch):
        if "validity_masks" not in batch:
            raise KeyError("Batch is missing required validity_masks")
        self.bcedice_loss.validity = batch["validity_masks"].to(self.device).float()
        try:
            return super().loss(preds, batch)
        finally:
            self.bcedice_loss.validity = None


class NativeValiditySegmentationModel(SegmentationModel):
    def init_criterion(self):
        if getattr(self, "end2end", False):
            # Preserve both native heads, their assignment and decay schedule.
            return E2ELoss(self, NativeValiditySegmentationLoss)
        return NativeValiditySegmentationLoss(self)


class NativeValiditySegmentationTrainer(ValiditySegmentationTrainer):
    """Reuse the alpha-sidecar loader; keep the old trainer immutable."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(NativeValiditySegmentationModel(
            cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose))
        if weights:
            model.load(weights)
        return model
