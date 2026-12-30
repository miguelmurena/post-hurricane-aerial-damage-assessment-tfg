"""Native RTMDet adapter: CPU BN, four labels and alpha-valid supervision."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from mmengine.config import Config
from mmengine.structures import InstanceData
from mmengine.registry import init_default_scope
from mmengine.logging import MMLogger
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from mmdet.structures.mask import BitmapMasks
from mmdet.models.dense_heads.rtmdet_ins_head import RTMDetInsSepBNHead
from mmdet.models.losses.dice_loss import dice_loss


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class AlphaDice(nn.Module):
    """Retain native Dice exactly on all-valid input; mask probabilities otherwise."""
    def __init__(self, native):
        super().__init__()
        self.native = native
        self.validity = None

    def forward(self, pred, target, weight=None, avg_factor=None, **kwargs):
        valid = self.validity
        require(valid is not None and valid.shape == pred.shape, "Mask/alpha pairing differs")
        if bool(valid.all()):
            return self.native(pred, target, weight=weight, avg_factor=avg_factor, **kwargs)
        require(self.native.activate and self.native.use_sigmoid, "Native sigmoid Dice expected")
        valid = valid.to(pred)
        supported = valid.flatten(1).any(1).to(pred)
        instance_weight = supported if weight is None else weight * supported
        factor = avg_factor
        if factor is not None and not bool(supported.all()):
            factor = max(float(supported.sum()), 1.)
        return self.native.loss_weight * dice_loss(
            pred.sigmoid() * valid, target * valid, weight=instance_weight,
            eps=self.native.eps, reduction=kwargs.get("reduction_override") or self.native.reduction,
            naive_dice=self.native.naive_dice, avg_factor=factor)


@MODELS.register_module()
class UAVRTMDetInsHead(RTMDetInsSepBNHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_mask = AlphaDice(self.loss_mask)

    def get_anchors(self, featmap_sizes, batch_img_metas, device="cuda"):
        anchors, flags = super().get_anchors(featmap_sizes, batch_img_metas, device)
        for per_image, per_flags, meta in zip(anchors, flags, batch_img_metas):
            validity = meta.get("alpha_valid")
            require(validity is not None, "Training alpha metadata missing")
            for priors, valid_flag in zip(per_image, per_flags):
                xy = priors[:, :2].long()
                h, w = validity.shape
                inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
                keep = validity[xy[:, 1].clamp(0, h - 1), xy[:, 0].clamp(0, w - 1)]
                valid_flag &= inside & keep.to(device)
        return anchors, flags

    def loss_mask_by_feat(self, mask_feats, flatten_kernels, sampling_results_list, batch_gt_instances):
        validity = []
        stride = self.mask_loss_stride
        for sample, gt in zip(sampling_results_list, batch_gt_instances):
            valid = gt.metainfo["alpha_valid"][stride // 2::stride, stride // 2::stride]
            validity.append(valid.unsqueeze(0).expand(len(sample.pos_inds), -1, -1))
        self.loss_mask.validity = torch.cat(validity)
        try:
            return super().loss_mask_by_feat(mask_feats, flatten_kernels, sampling_results_list, batch_gt_instances)
        finally:
            self.loss_mask.validity = None


def native_config(*, adapted=True):
    import mmdet
    path = Path(mmdet.__file__).parent / ".mim/configs/rtmdet/rtmdet-ins_tiny_8xb32-300e_coco.py"
    cfg = deepcopy(Config.fromfile(path).model)

    def cpu_only(value):
        if isinstance(value, dict):
            if value.get("type") == "SyncBN":
                value["type"] = "BN"
            if "init_cfg" in value:
                value["init_cfg"] = None
            for child in value.values():
                cpu_only(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                cpu_only(child)

    cpu_only(cfg)
    cfg.bbox_head.num_classes = 4
    if adapted:
        cfg.bbox_head.type = "UAVRTMDetInsHead"
    cfg.test_cfg.update(score_thr=.001, nms_pre=30000, max_per_img=300,
                        nms=dict(type="nms", iou_threshold=.7), mask_thr_binary=.5)
    return cfg


def build_model():
    init_default_scope("mmdet")
    MMLogger.get_current_instance().setLevel("WARNING")
    model = MODELS.build(native_config())
    model.init_weights()
    require(not any(isinstance(m, nn.SyncBatchNorm) for m in model.modules()), "CPU SyncBN conversion incomplete")
    return model.cpu()


def transfer_weights(model, checkpoint):
    """Official trusted file must be hash-checked by the caller before this call."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved.get("state_dict", saved)
    current = model.state_dict()
    compatible, changed = {}, []
    for name, tensor in state.items():
        if name in current and current[name].shape == tensor.shape:
            compatible[name] = tensor
        else:
            require(name.startswith("bbox_head.rtm_cls."), f"Unexpected pretrained mismatch: {name}")
            changed.append(name)
    missing = set(current) - set(compatible)
    require(all(n.startswith("bbox_head.rtm_cls.") for n in missing), "A pretrained backbone/mask tensor is missing")
    require(compatible and any(n.startswith("backbone.") for n in compatible)
            and any("mask_head" in n for n in compatible), "Full pretrained transfer required")
    result = model.load_state_dict(compatible, strict=False)
    require(set(result.missing_keys) == missing and not result.unexpected_keys, "Pretrained loading differs")
    return {"compatible_tensors": len(compatible), "changed_class_tensors": sorted(changed),
            "missing_four_class_tensors": sorted(missing), "random_backbone_fallback": False}


def metadata():
    return dict(img_shape=(160, 160), ori_shape=(160, 160), scale_factor=(1., 1.),
                batch_input_shape=(160, 160), pad_shape=(160, 160))


def training_item(rgb, building, valid, class_id, box):
    require(rgb.shape == (160, 160, 3) and building.shape == valid.shape == (160, 160), "R160 shapes required")
    require(np.all(rgb[~valid] == 0), "Alpha-invalid RGB must remain black")
    sample = DetDataSample(metainfo={**metadata(), "alpha_valid": torch.from_numpy(valid.copy())})
    gt = InstanceData(metainfo={"alpha_valid": torch.from_numpy(valid.copy())})
    gt.bboxes = torch.tensor([box], dtype=torch.float32)
    gt.labels = torch.tensor([class_id], dtype=torch.long)
    gt.masks = BitmapMasks(building[None].astype(np.uint8), 160, 160)
    sample.gt_instances = gt
    # Upstream LoadImageFromFile uses BGR; native mean/std are BGR in 0..255.
    image = torch.from_numpy(rgb[:, :, ::-1].copy()).permute(2, 0, 1)
    return image, sample


def batch_loss(model, items):
    images, samples = zip(*items)
    batch = model.data_preprocessor(dict(inputs=list(images), data_samples=list(samples)), training=True)
    values = model.loss(batch["inputs"], batch["data_samples"])
    components = {k: sum(v) if isinstance(v, list) else v for k, v in values.items()}
    loss = sum(components.values())
    require(bool(torch.isfinite(loss)), "Nonfinite native loss")
    return loss, components


def predict_rgb(model, rgb):
    """Only RGB enters model prediction; no annotation, validity or target argument."""
    require(rgb.shape == (160, 160, 3), "Prediction requires the unchanged R160 RGB")
    sample = DetDataSample(metainfo=metadata())
    image = torch.from_numpy(rgb[:, :, ::-1].copy()).permute(2, 0, 1)
    with torch.inference_mode():
        batch = model.data_preprocessor(dict(inputs=[image], data_samples=[sample]), training=False)
        prediction = model.predict(batch["inputs"], batch["data_samples"], rescale=True)[0].pred_instances
    instances = []
    for mask, score, label in zip(
        prediction.masks.cpu().numpy(), prediction.scores.tolist(), prediction.labels.tolist()
    ):
        if mask.any():
            require(mask.shape == (160, 160), "Predicted mask geometry changed")
            instances.append(dict(mask=mask.astype(bool), confidence=float(score), class_id=int(label)))
    return sorted(instances, key=lambda x: (-x["confidence"], x["class_id"]))[:300]
