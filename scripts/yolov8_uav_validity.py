#!/usr/bin/env python3
"""Ultralytics adapters that preserve UAV alpha-validity during mask training."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ultralytics.data.augment import BaseTransform
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.segment.train import SegmentationTrainer
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import colorstr
from ultralytics.utils.loss import crop_mask, v8SegmentationLoss
from ultralytics.utils.torch_utils import unwrap_model
from ultralytics.utils.ops import xyxy2xywh


VALIDITY_SUFFIX = ".valid.png"


def validity_path_for_image(image_path: str | Path) -> Path:
    """Map ``dataset/images/<role>/<id>.png`` to its validity sidecar."""

    image = Path(image_path)
    if image.parent.name not in {"train", "val"} or image.parent.parent.name != "images":
        raise ValueError(f"Unexpected phase-7 image path: {image}")
    dataset_root = image.parent.parent.parent
    return dataset_root / "validity" / image.parent.name / f"{image.stem}{VALIDITY_SUFFIX}"


def load_validity_mask(image_path: str | Path, expected_shape: tuple[int, int]) -> torch.Tensor:
    """Load one lossless binary sidecar without consulting RGB intensity."""

    path = validity_path_for_image(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing validity sidecar: {path}")
    with Image.open(path) as image:
        if image.mode != "L":
            raise ValueError(f"Validity sidecar must use mode L: {path}")
        validity = np.asarray(image)
    if validity.shape != expected_shape:
        raise ValueError(
            f"Validity/image shape mismatch for {path}: {validity.shape} versus {expected_shape}"
        )
    values = set(int(value) for value in np.unique(validity))
    if not values <= {0, 255}:
        raise ValueError(f"Validity sidecar is not binary: {path} contains {sorted(values)}")
    return torch.from_numpy((validity > 0).astype(np.float32))


def load_validity_semantic_mask(
    image_path: str | Path, expected_shape: tuple[int, int]
) -> np.ndarray:
    """Load validity as an augmentation-aligned semantic mask.

    Ultralytics uses ``255`` as the fill value for semantic masks introduced by
    geometric transforms. UAV-P01 uses the opposite convention on disk
    (``255`` valid, ``0`` invalid), so this in-memory representation is
    deliberately inverted: ``0`` is valid and ``255`` is invalid. This makes
    newly padded pixels invalid and lets every geometric transform update the
    image, polygon, and validity support with the same sampled parameters.
    """

    validity = load_validity_mask(image_path, expected_shape).numpy()
    return np.where(validity > 0, 0, 255).astype(np.uint8)


def validity_tensor_from_semantic_mask(mask: np.ndarray) -> torch.Tensor:
    """Convert the inverted in-memory mask back to a binary valid tensor."""

    if mask.ndim != 2:
        raise ValueError(f"Augmented validity mask must be 2D, found {mask.shape}")
    values = set(int(value) for value in np.unique(mask))
    if not values <= {0, 255}:
        raise ValueError(
            f"Augmented validity mask is not binary: found {sorted(values)}"
        )
    return torch.from_numpy((mask == 0).astype(np.float32))


class RestoreInvalidPixels(BaseTransform):
    """Restore UAV-P01 black fill after any train-time transformation."""

    def apply_image(
        self, labels: dict[str, Any], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        mask = labels.get("semantic_mask")
        if mask is None:
            raise KeyError("Missing augmentation-aligned validity mask")
        image = labels["img"].copy()
        image[mask == 255] = 0
        labels["img"] = image
        return labels


class ValidOnlyContrast(BaseTransform):
    """Apply mild contrast jitter only where UAV-P01 marks pixels valid."""

    def __init__(self, maximum_fraction: float) -> None:
        if not 0.0 <= maximum_fraction <= 1.0:
            raise ValueError("Contrast fraction must be between zero and one")
        self.maximum_fraction = float(maximum_fraction)

    def get_params(self, labels: dict[str, Any]) -> dict[str, float]:
        return {
            "factor": random.uniform(
                1.0 - self.maximum_fraction, 1.0 + self.maximum_fraction
            )
        }

    def apply_image(
        self, labels: dict[str, Any], params: dict[str, float]
    ) -> dict[str, Any]:
        mask = labels.get("semantic_mask")
        if mask is None:
            raise KeyError("Missing augmentation-aligned validity mask")
        valid = mask == 0
        if not np.any(valid):
            raise ValueError("A training sample has no alpha-valid pixels")
        image = labels["img"].astype(np.float32)
        mean = image[valid].reshape(-1, image.shape[2]).mean(axis=0)
        transformed = (image - mean) * params["factor"] + mean
        image[valid] = transformed[valid]
        labels["img"] = np.clip(np.rint(image), 0, 255).astype(np.uint8)
        return labels


class ValidOnlyBrightness(BaseTransform):
    """Apply mild multiplicative brightness jitter to alpha-valid pixels."""

    def __init__(self, maximum_fraction: float) -> None:
        if not 0.0 <= maximum_fraction <= 1.0:
            raise ValueError("Brightness fraction must be between zero and one")
        self.maximum_fraction = float(maximum_fraction)

    def get_params(self, labels: dict[str, Any]) -> dict[str, float]:
        return {
            "factor": random.uniform(
                1.0 - self.maximum_fraction, 1.0 + self.maximum_fraction
            )
        }

    def apply_image(
        self, labels: dict[str, Any], params: dict[str, float]
    ) -> dict[str, Any]:
        mask = labels.get("semantic_mask")
        if mask is None:
            raise KeyError("Missing augmentation-aligned validity mask")
        valid = mask == 0
        image = labels["img"].astype(np.float32)
        image[valid] *= params["factor"]
        labels["img"] = np.clip(np.rint(image), 0, 255).astype(np.uint8)
        return labels


class RandomRightAngleRotation(BaseTransform):
    """Rotate a square crop by a uniformly sampled multiple of 90 degrees."""

    def get_params(self, labels: dict[str, Any]) -> dict[str, int]:
        height, width = labels["img"].shape[:2]
        if height != width:
            raise ValueError("Exact right-angle rotation requires a square model canvas")
        return {"quarter_turns": random.randrange(4), "size": width}

    def apply_image(
        self, labels: dict[str, Any], params: dict[str, int]
    ) -> dict[str, Any]:
        labels["img"] = np.ascontiguousarray(
            np.rot90(labels["img"], params["quarter_turns"])
        )
        return labels

    def apply_instances(
        self, labels: dict[str, Any], params: dict[str, int]
    ) -> dict[str, Any]:
        turns = params["quarter_turns"]
        if turns == 0:
            return labels
        instances = labels["instances"]
        if instances.segments is None or not len(instances.segments):
            raise ValueError("Right-angle segmentation rotation requires polygons")
        limit = 1.0 if instances.normalized else float(params["size"])
        segments = instances.segments.copy()
        x = segments[..., 0].copy()
        y = segments[..., 1].copy()
        if turns == 1:
            segments[..., 0] = y
            segments[..., 1] = limit - x
        elif turns == 2:
            segments[..., 0] = limit - x
            segments[..., 1] = limit - y
        elif turns == 3:
            segments[..., 0] = limit - y
            segments[..., 1] = x
        bboxes = np.stack(
            (
                segments[..., 0].min(axis=1),
                segments[..., 1].min(axis=1),
                segments[..., 0].max(axis=1),
                segments[..., 1].max(axis=1),
            ),
            axis=1,
        ).astype(np.float32)
        instances.convert_bbox("xyxy")
        instances.update(bboxes=bboxes, segments=segments)
        labels["instances"] = instances
        return labels

    def apply_semantic(
        self, labels: dict[str, Any], params: dict[str, int]
    ) -> dict[str, Any]:
        mask = labels.get("semantic_mask")
        if mask is not None:
            labels["semantic_mask"] = np.ascontiguousarray(
                np.rot90(mask, params["quarter_turns"])
            )
        return labels


class ValidityYOLODataset(YOLODataset):
    """YOLO dataset that attaches one aligned alpha-validity tensor per image."""

    def __init__(self, *args: Any, phase11_profile: dict[str, Any] | None = None, **kwargs: Any) -> None:
        self.phase11_profile = phase11_profile
        self.phase11_epoch = 0
        self.phase11_source_renderer = None
        super().__init__(*args, **kwargs)
        if (
            self.augment
            and self.phase11_profile
            and self.phase11_profile.get("family") == "a03_adaptive_source_crop"
        ):
            try:
                from scripts.yolov8_uav_phase11_frozen_transforms import (
                    FrozenA03CachedRenderer,
                    FrozenA03SourceRenderer,
                )
            except ImportError:  # Support ``python scripts/...py``.
                from yolov8_uav_phase11_frozen_transforms import (
                    FrozenA03CachedRenderer,
                    FrozenA03SourceRenderer,
                )

            renderer_class = (
                FrozenA03CachedRenderer
                if self.phase11_profile.get("source_window_cache_root")
                else FrozenA03SourceRenderer
            )
            self.phase11_source_renderer = renderer_class(self.phase11_profile)

    def set_phase11_epoch(self, epoch: int) -> None:
        """Set the epoch used by order-independent frozen phase-11 draws."""

        if epoch < 0:
            raise ValueError("Phase-11 epoch must be nonnegative")
        self.phase11_epoch = int(epoch)

    def get_image_and_label(self, index: int) -> dict[str, Any]:
        labels = super().get_image_and_label(index)
        if self.phase11_source_renderer is None:
            return labels
        try:
            from scripts.yolov8_uav_phase11_frozen_transforms import (
                replace_instances_with_polygon,
                sample_id_from_labels,
            )
        except ImportError:  # Support ``python scripts/...py``.
            from yolov8_uav_phase11_frozen_transforms import (
                replace_instances_with_polygon,
                sample_id_from_labels,
            )

        rendered = self.phase11_source_renderer.render(
            sample_id_from_labels(labels), self.phase11_epoch
        )
        labels["img"] = rendered["image"]
        labels["ori_shape"] = rendered["image"].shape[:2]
        labels["resized_shape"] = rendered["image"].shape[:2]
        labels["ratio_pad"] = (1.0, 1.0)
        labels["_phase11_semantic_mask"] = np.where(
            rendered["valid"], 0, 255
        ).astype(np.uint8)
        labels["_phase11_parameters"] = rendered["parameters"]
        replace_instances_with_polygon(labels, rendered["normalized_polygon"])
        return labels

    def build_transforms(self, hyp: Any = None):
        transforms = super().build_transforms(hyp)
        profile_scope = (
            self.phase11_profile.get("application_scope")
            if self.phase11_profile
            else None
        )
        apply_profile = bool(
            self.phase11_profile
            and (self.augment or profile_scope == "train_and_validation")
        )
        if apply_profile:
            family = self.phase11_profile["family"]
            format_transform = transforms.transforms.pop()
            if family == "right_angle_rotations":
                transforms.append(RandomRightAngleRotation())
            elif family == "contrast":
                transforms.append(
                    ValidOnlyContrast(self.phase11_profile["maximum_fraction"])
                )
            elif family == "brightness":
                transforms.append(
                    ValidOnlyBrightness(self.phase11_profile["maximum_fraction"])
                )
            elif family in {
                "p09_exterior_blur",
                "p09_exterior_attenuation",
                "a03_adaptive_source_crop",
                "a05_cast_shadow",
            }:
                try:
                    from scripts.yolov8_uav_phase11_frozen_transforms import transform_for_profile
                except ImportError:  # Support ``python scripts/...py``.
                    from yolov8_uav_phase11_frozen_transforms import transform_for_profile

                frozen_transform = transform_for_profile(self.phase11_profile)
                if frozen_transform is not None:
                    transforms.append(frozen_transform)
            elif family in {
                "a01_flips_hv_r160",
                "a01_safe_small_rotation_r160",
                "a07_gaussian_noise_r160",
            }:
                try:
                    from scripts.yolov8_uav_advisor_augmentations import (
                        transform_for_profile,
                    )
                except ImportError:  # Support ``python scripts/...py``.
                    from yolov8_uav_advisor_augmentations import transform_for_profile

                transforms.append(transform_for_profile(self.phase11_profile))
            elif family == "p09_exterior_attenuation_b00":
                try:
                    from scripts.yolov8_uav_phase11_p09_attenuated import (
                        FrozenP09AttenuatedTransform,
                    )
                except ImportError:  # Support ``python scripts/...py``.
                    from yolov8_uav_phase11_p09_attenuated import (
                        FrozenP09AttenuatedTransform,
                    )

                transforms.append(FrozenP09AttenuatedTransform(self.phase11_profile))
            elif family == "p02_global_autocontrast":
                try:
                    from scripts.yolov8_uav_phase11_p02_autocontrast import (
                        FrozenP02AutocontrastTransform,
                    )
                except ImportError:  # Support ``python scripts/...py``.
                    from yolov8_uav_phase11_p02_autocontrast import (
                        FrozenP02AutocontrastTransform,
                    )

                transforms.append(FrozenP02AutocontrastTransform(self.phase11_profile))
            elif family == "p03_median3_b00":
                try:
                    from scripts.yolov8_uav_phase11_p03_median3 import (
                        FrozenP03Median3Transform,
                    )
                except ImportError:  # Support ``python scripts/...py``.
                    from yolov8_uav_phase11_p03_median3 import (
                        FrozenP03Median3Transform,
                    )

                transforms.append(FrozenP03Median3Transform(self.phase11_profile))
            elif family == "p04_masked_building_b00":
                try:
                    from scripts.yolov8_uav_phase11_p04_mask import (
                        FrozenP04MaskTransform,
                    )
                except ImportError:  # Support ``python scripts/...py``.
                    from yolov8_uav_phase11_p04_mask import (
                        FrozenP04MaskTransform,
                    )

                transforms.append(FrozenP04MaskTransform(self.phase11_profile))
            elif family not in {
                "flips",
                "translation",
                "none",
                "balanced_class_source_sampling_r160",
                "class_only_tempered_sampling_orthomosaic_looo",
            }:
                raise ValueError(f"Unsupported phase-11 augmentation family: {family}")
            transforms.append(RestoreInvalidPixels())
            transforms.append(format_transform)
        return transforms

    def __getitem__(self, index: int) -> dict[str, Any]:
        labels = self.get_image_and_label(index)
        shape = tuple(int(value) for value in labels["img"].shape[:2])
        labels["semantic_mask"] = labels.pop(
            "_phase11_semantic_mask",
            None,
        )
        if labels["semantic_mask"] is None:
            labels["semantic_mask"] = load_validity_semantic_mask(
                labels["im_file"], shape
            )
        labels["_phase11_epoch"] = self.phase11_epoch
        sample = self.transforms(labels)
        sample.pop("_phase11_epoch", None)
        sample.pop("_phase11_parameters", None)
        semantic_mask = sample.pop("semantic_mask")
        sample["validity_masks"] = validity_tensor_from_semantic_mask(
            semantic_mask
        )
        transformed_shape = tuple(int(value) for value in sample["img"].shape[-2:])
        if tuple(sample["validity_masks"].shape) != transformed_shape:
            raise ValueError(
                "Augmented validity/image shape mismatch: "
                f"{tuple(sample['validity_masks'].shape)} versus {transformed_shape}"
            )
        return sample

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        validity = torch.stack([sample.pop("validity_masks") for sample in batch], dim=0)
        collated = YOLODataset.collate_fn(batch)
        collated["validity_masks"] = validity
        return collated


def masked_single_mask_loss(
    gt_mask: torch.Tensor,
    pred: torch.Tensor,
    proto: torch.Tensor,
    xyxy: torch.Tensor,
    area: torch.Tensor,
    validity: torch.Tensor,
) -> torch.Tensor:
    """Return YOLO's crop-normalized BCE after excluding invalid pixels.

    The valid-fraction normalization makes an all-valid sidecar numerically
    identical to Ultralytics' ordinary ``single_mask_loss`` while assigning
    exactly zero gradient to invalid prototype pixels.
    """

    pred_mask = torch.einsum("in,nhw->ihw", pred, proto)
    pointwise = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
    validity = validity.to(device=pointwise.device, dtype=pointwise.dtype)
    if validity.ndim != 2 or tuple(validity.shape) != tuple(pointwise.shape[-2:]):
        raise ValueError(
            f"Validity shape {tuple(validity.shape)} does not match mask logits {tuple(pointwise.shape[-2:])}"
        )
    expanded_validity = validity.unsqueeze(0).expand_as(pointwise).clone()
    cropped_support = crop_mask(torch.ones_like(pointwise), xyxy)
    cropped_validity = crop_mask(expanded_validity, xyxy)
    support_count = cropped_support.sum(dim=(1, 2)).clamp_min(1.0)
    valid_count = cropped_validity.sum(dim=(1, 2))
    valid_fraction = valid_count / support_count
    masked_loss = crop_mask(pointwise * expanded_validity, xyxy).mean(dim=(1, 2))
    denominator = (area * valid_fraction).clamp_min(torch.finfo(pointwise.dtype).eps)
    return (masked_loss / denominator).sum()


class MaskedV8SegmentationLoss(v8SegmentationLoss):
    """YOLOv8 instance-segmentation loss with UAV-P01 pixel exclusion."""

    def loss(
        self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if "validity_masks" not in batch:
            raise KeyError("Batch is missing required validity_masks")
        self._validity_masks = batch["validity_masks"].to(self.device).float()
        try:
            return super().loss(preds, batch)
        finally:
            del self._validity_masks

    def calculate_segmentation_loss(
        self,
        fg_mask: torch.Tensor,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        target_bboxes: torch.Tensor,
        batch_idx: torch.Tensor,
        proto: torch.Tensor,
        pred_masks: torch.Tensor,
        imgsz: torch.Tensor,
    ) -> torch.Tensor:
        if not hasattr(self, "_validity_masks"):
            raise RuntimeError("Validity masks were not attached before segmentation loss")

        _, _, mask_h, mask_w = proto.shape
        validity = self._validity_masks
        if tuple(validity.shape[-2:]) != (mask_h, mask_w):
            validity = F.interpolate(
                validity.unsqueeze(1), size=(mask_h, mask_w), mode="nearest"
            ).squeeze(1)

        loss = torch.zeros((), device=proto.device, dtype=proto.dtype)
        target_bboxes_normalized = target_bboxes / imgsz[[1, 0, 1, 0]]
        marea = xyxy2xywh(target_bboxes_normalized)[..., 2:].prod(2)
        mxyxy = target_bboxes_normalized * torch.tensor(
            [mask_w, mask_h, mask_w, mask_h], device=proto.device
        )

        for image_index, single_i in enumerate(
            zip(fg_mask, target_gt_idx, pred_masks, proto, mxyxy, marea)
        ):
            fg_mask_i, target_gt_idx_i, pred_masks_i, proto_i, mxyxy_i, marea_i = single_i
            if fg_mask_i.any():
                mask_idx = target_gt_idx_i[fg_mask_i]
                if self.overlap:
                    gt_mask = masks[image_index] == (mask_idx + 1).view(-1, 1, 1)
                    gt_mask = gt_mask.float()
                else:
                    gt_mask = masks[batch_idx.view(-1) == image_index][mask_idx]
                loss = loss + masked_single_mask_loss(
                    gt_mask,
                    pred_masks_i[fg_mask_i],
                    proto_i,
                    mxyxy_i[fg_mask_i],
                    marea_i[fg_mask_i],
                    validity[image_index],
                )
            else:
                loss = loss + (proto * 0).sum() + (pred_masks * 0).sum()

        return loss / fg_mask.sum()


class ValiditySegmentationModel(SegmentationModel):
    """Segmentation model whose criterion enforces UAV-P01 validity."""

    def init_criterion(self):
        if getattr(self, "end2end", False):
            raise RuntimeError("The registered YOLOv8n-seg model must not use an end-to-end head")
        return MaskedV8SegmentationLoss(self)


class ValiditySegmentationTrainer(SegmentationTrainer):
    """Local trainer using the validity-aware dataset and model."""

    augmentation_profile: dict[str, Any] | None = None

    def get_dataloader(
        self,
        dataset_path: str,
        batch_size: int = 16,
        rank: int = -1,
        mode: str = "train",
    ):
        """Use the registered A06 sampler only for TRAIN; keep VALIDATION unchanged."""

        if (
            mode == "train"
            and self.augmentation_profile is not None
            and self.augmentation_profile.get("family")
            in {
                "balanced_class_source_sampling_r160",
                "class_only_tempered_sampling_orthomosaic_looo",
            }
        ):
            if (
                self.augmentation_profile.get("family")
                == "class_only_tempered_sampling_orthomosaic_looo"
            ):
                try:
                    from scripts.yolov8_uav_class_only_sampling import (
                        build_train_dataloader,
                    )
                except ImportError:  # Support ``python scripts/...py``.
                    from yolov8_uav_class_only_sampling import build_train_dataloader
            else:
                try:
                    from scripts.yolov8_uav_balanced_sampling import (
                        build_train_dataloader,
                    )
                except ImportError:  # Support ``python scripts/...py``.
                    from yolov8_uav_balanced_sampling import build_train_dataloader

            return build_train_dataloader(self, dataset_path, batch_size, rank)
        return super().get_dataloader(dataset_path, batch_size, rank, mode)

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        fraction = self.args.fraction if mode == "train" else 1.0
        phase11_profile = None
        if self.augmentation_profile is not None:
            scope = self.augmentation_profile.get("application_scope", "train_only")
            if mode == "train" or scope == "train_and_validation":
                phase11_profile = self.augmentation_profile
        return ValidityYOLODataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=False,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=stride,
            pad=0.0,
            prefix=colorstr(f"{mode}: "),
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=fraction,
            phase11_profile=phase11_profile,
        )

    def get_model(self, cfg: dict | str | None = None, weights: str | Path | None = None, verbose: bool = True):
        model = self.set_model_names_for_load(
            ValiditySegmentationModel(
                cfg,
                nc=self.data["nc"],
                ch=self.data["channels"],
                verbose=verbose,
            )
        )
        if weights:
            model.load(weights)
        return model


def set_phase11_dataset_epoch(trainer: Any) -> None:
    """Synchronize frozen per-sample draws with Ultralytics' current epoch."""

    loader = getattr(trainer, "train_loader", None)
    dataset = getattr(loader, "dataset", None)
    if dataset is None:
        raise RuntimeError("Phase-11 epoch callback cannot find the training dataset")
    while not hasattr(dataset, "set_phase11_epoch") and hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    if not hasattr(dataset, "set_phase11_epoch"):
        raise RuntimeError("Phase-11 training dataset does not expose its epoch setter")
    dataset.set_phase11_epoch(int(trainer.epoch))
