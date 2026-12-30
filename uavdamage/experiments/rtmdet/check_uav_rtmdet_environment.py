"""Check isolated RTMDet CPU components on artificial tensors, without weights."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from unittest.mock import patch

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT

logger = get_logger(__name__)

OUT = ROOT / "outputs/local_context/uav_rtmdet_five_orthomosaics_seed17"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
EXPECTED = {"torch": "2.1.2", "torchvision": "0.16.2", "numpy": "1.26.4",
            "mmcv": "2.1.0", "mmengine": "0.10.7", "mmdet": "3.3.0"}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_scope(state):
    block = state["rtmdet_five_orthomosaics_seed17"]
    gate = block["environment_setup"]
    require(state["current_candidate"]["candidate_id"] == block["experiment_id"]
            == "UAV-RTMDET-FIVE-ORTHO-R160-S17", "Another scientific scope is current")
    require(gate["operation_id"] == "UAV-RTMDET-ENV-CPU-20261017"
            and gate["compiled_cpu_operator_check_authorized"] is True,
            "Explicit artificial component-check permission is required")
    require(all(gate[k] is False for k in ("pretrained_weight_download_authorized",
            "uav_asset_reads_authorized", "real_data_timing_authorized",
            "scientific_training_authorized", "final_event_access_authorized")),
            "Synthetic component scope must exclude scientific work")
    require(block["reference_macro_f1"] == .42357982120034654
            and block["reference_population"] == 3242, "Global reference scope changed")


def denied(*args, **kwargs):
    raise RuntimeError("Network access is disabled during artificial component checks")


def verify_components(environment):
    require(
        Path(sys.prefix).resolve() == (environment / "venv").resolve(),
        "Run with the candidate's isolated virtual environment",
    )
    require(
        platform.machine() == "arm64" and sys.version_info[:2] == (3, 11), "Native arm64 Python3.11 required"
    )
    versions = {name: importlib.metadata.version(name) for name in EXPECTED}
    require(versions == EXPECTED, "Direct package versions differ from approved constraints")
    try:
        importlib.metadata.version("mmcv-lite")
    except importlib.metadata.PackageNotFoundError:
        pass
    else:
        raise RuntimeError("mmcv-lite must not replace the compiled CPU operator package")

    # Block network before importing frameworks; never construct a full detector.
    with ExitStack() as stack:
        for target in ("socket.socket.connect", "socket.create_connection", "urllib.request.urlopen"):
            stack.enter_context(patch(target, denied))
        import numpy as np
        import torch
        import torchvision
        import mmcv
        import mmengine
        import mmdet
        from mmcv.cnn import ConvModule
        from mmcv.ops import batched_nms, nms
        from mmengine.config import Config
        from mmdet.models.losses import DiceLoss
        from pycocotools import mask as coco_mask

        origins = {}
        for module in (np, torch, torchvision, mmcv, mmengine, mmdet):
            path = Path(module.__file__).resolve()
            require(
                path.is_relative_to(environment.resolve()),
                f"Package escapes isolated environment: {module.__name__}",
            )
            origins[module.__name__] = str(path)
        torch.set_num_threads(2)
        torch.manual_seed(17)
        checks = {}
        a = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
        require(np.array_equal(torch.from_numpy(a).numpy(), a), "PyTorch/NumPy bridge failed")
        checks["torch_numpy_bridge"] = True
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0], [20.0, 20.0, 30.0, 30.0]])
        scores = torch.tensor([0.9, 0.8, 0.7])
        _, keep = nms(boxes, scores, 0.5)
        require(keep.tolist() == [0, 2], "Compiled CPU NMS result differs")
        checks["compiled_mmcv_cpu_nms"] = True
        _, keep = batched_nms(
            boxes, scores, torch.zeros(3, dtype=torch.long), dict(type="nms", iou_threshold=0.5)
        )
        require(keep.tolist() == [0, 2], "Batched CPU NMS result differs")
        checks["compiled_mmcv_cpu_batched_nms"] = True
        require(torchvision.ops.nms(boxes, scores, 0.5).tolist() == [0, 2], "Torchvision CPU operators failed")
        checks["torchvision_cpu_nms"] = True

        component = ConvModule(3, 8, 3, padding=1, norm_cfg=dict(type="BN"), act_cfg=dict(type="SiLU"))
        artificial = torch.randn(2, 3, 16, 16, requires_grad=True)
        result = component(artificial)
        result.square().mean().backward()
        require(
            result.shape == (2, 8, 16, 16)
            and torch.isfinite(result).all().item()
            and artificial.grad is not None
            and torch.isfinite(artificial.grad).all().item(),
            "Native convolution/BatchNorm backward failed",
        )
        checks["mmcv_conv_bn_forward_backward"] = True
        logits = torch.randn(2, 8, 8, requires_grad=True)
        targets = torch.zeros(2, 8, 8)
        targets[:, 2:6, 2:6] = 1
        loss = DiceLoss(use_sigmoid=True)(logits, targets)
        loss.backward()
        require(
            torch.isfinite(loss).item()
            and logits.grad is not None
            and torch.isfinite(logits.grad).all().item(),
            "Native Dice backward failed",
        )
        checks["native_dice_finite_backward"] = True
        artificial_mask = np.asfortranarray(targets[0].numpy().astype(np.uint8))
        require(
            np.array_equal(coco_mask.decode(coco_mask.encode(artificial_mask)), artificial_mask),
            "COCO mask binary extension failed",
        )
        checks["pycocotools_artificial_mask_roundtrip"] = True

        native = (
            Path(mmdet.__file__).resolve().parent / ".mim/configs/rtmdet/rtmdet-ins_tiny_8xb32-300e_coco.py"
        )
        require(native.is_file(), "Packaged upstream tiny configuration is missing")
        cfg = Config.fromfile(native)
        require(
            cfg.model.type == "RTMDet" and cfg.model.bbox_head.type == "RTMDetInsSepBNHead",
            "Unexpected native instance architecture",
        )
        checks["upstream_config_resolves_without_download_or_model"] = True
        native_recipe = {
            "configuration": str(native),
            "configuration_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
            "normalization": dict(cfg.model.data_preprocessor),
            "backbone_norm": dict(cfg.model.backbone.norm_cfg),
            "head": cfg.model.bbox_head.type,
            "adapted_for_uav": False,
            "full_detector_constructed": False,
        }

    return {
        "status": "PASS_COMPONENTS_ONLY",
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "versions": versions,
        "package_origins": origins,
        "checks": checks,
        "native_recipe": native_recipe,
        "full_detector_constructions": 0,
        "pretrained_weights": 0,
        "uav_asset_reads": 0,
        "final_event_asset_reads": 0,
        "scientific_trainings": 0,
        "timing_runs": 0,
        "network_disabled_during_checks": True,
        "limit": (
            "Components pass only; four-class pretrained transfer, alpha-safe assignment/loss, UAV "
            "adapter, timing and scientific results are untested."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    try:
        require(subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
                == "miguel/uav-preprocessing", "Wrong branch")
        check_scope(json.loads(STATE.read_text()))
        require(output.is_relative_to(OUT.resolve()) and not output.exists(), "Preserve existing/outside receipts")
        result = verify_components(OUT / "environment")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    except (RuntimeError, ImportError, KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"STOPPED: {exc}\n")
    logger.info(f"CPU components verified: {len(result['checks'])} synthetic checks. No weights or UAV training.")


if __name__ == "__main__":
    main()
