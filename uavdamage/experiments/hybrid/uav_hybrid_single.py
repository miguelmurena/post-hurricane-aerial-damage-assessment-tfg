"""Offline, one-source YOLOv8 -> frozen encoder -> damage head experiment.

Preparation never constructs a pretrained model or runs UAV inference. Ground
truth is accepted only by training association and evaluation, not prediction.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import math
import os
import platform
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.classification import uav_pretrained_segmentation as segmentation
from uavdamage.experiments.classification import uav_pretrained_model_screen as model_screen

logger = get_logger(__name__)

common = segmentation  # Historical module alias.
shared = model_screen  # Historical module alias.

ROOT = segmentation.ROOT
CONFIG = ROOT / "configs/uav_hybrid_single_kennedy_seed17.json"
OUT = ROOT / "outputs/local_context/uav_hybrid_single_kennedy_seed17"
STATE = segmentation.STATE
MODELS = ("mobilenet", "dinov3")
read_json, write_json, require, sha256 = (
    segmentation.read_json,
    segmentation.write_json,
    segmentation.require,
    segmentation.sha256,
)
GEOMETRY = ("building_coverage", "missed_building_rate", "matched_targets", "missed_targets",
            "ignore_aware_mean_iou", "ignore_aware_foreground_mean_iou", "ignore_aware_dice")


def load_config():
    experiment_config = read_json(CONFIG)
    require(experiment_config["experiment_id"] == "UAV-HYBRID-SINGLE-KENNEDY-R160-S17", "Wrong experiment")
    require(tuple(experiment_config["models"]) == MODELS, "Only the two prepared classifiers are allowed")
    require(experiment_config["fold_id"] == "fold_01_kennedy_green", "Another fold is not prepared")
    require(
        experiment_config["training"]["seed"] == 17
        and experiment_config["training"]["epochs"] == experiment_config["training"]["checkpoint_epoch"] == 30,
        "Fixed seed17/epoch30 required",
    )
    require(
        experiment_config["input"]["size"] == 160 and experiment_config["input"]["augmentation"] == "none",
        "Input recipe changed",
    )
    require(
        experiment_config["evaluation"]["confidence_threshold"]
        == experiment_config["evaluation"]["instance_match_mask_iou"]
        == 0.5,
        "Fixed evaluation thresholds required",
    )
    require(
        experiment_config["training"]["frozen_encoders"]
        and not experiment_config["authorization"]["assistant_scientific_execution"]
        and not experiment_config["authorization"]["final_event"],
        "Frozen/manual/local scope required",
    )
    require(
        sha256(ROOT / experiment_config["parent_config"]) == experiment_config["parent_config_sha256"],
        "Parent protocol changed",
    )
    parent = read_json(ROOT / experiment_config["parent_config"])
    for key in (
        "reference_config",
        "reference_config_sha256",
        "reference_preparation",
        "reference_preparation_sha256",
        "classes",
        "yolo_reference",
    ):
        experiment_config[key] = parent[key]
    return experiment_config


def vendor_path(c):
    config = c
    path = ROOT / config["vendor_root"]
    require(path.is_dir(), "Local libraries missing. No automatic installation.")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
        importlib.invalidate_caches()
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_XET="1",
                      TIMM_USE_NAFLEX="0", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    return path


def environment_check(c):
    config = c
    require(platform.python_version() == config["environment"]["python"], "Python version changed")
    vendor = vendor_path(config)
    for name, version in config["environment"]["packages"].items():
        require(importlib.metadata.version(name) == version, f"Dependency changed: {name}")
    for name in ("timm", "safetensors"):
        module = importlib.import_module(name)
        require(Path(module.__file__).resolve().is_relative_to(vendor.resolve()), "Vendor path changed")
    for model_id in MODELS:
        spec = config["models"][model_id]
        path = ROOT / spec["local_weight"]
        require(path.is_file() and path.stat().st_size == spec["size_bytes"] and sha256(path) == spec["sha256"],
                f"Missing or invalid local weights: {model_id}. No automatic download.")


def source_pins(c):
    config = c
    names = [
        CONFIG.relative_to(ROOT).as_posix(),
        config["parent_config"],
        "uavdamage/experiments/hybrid/uav_hybrid_single.py",
        "uavdamage/experiments/hybrid/run_uav_hybrid_single.py",
        "scripts/run_uav_hybrid_single.sh",
        "uavdamage/experiments/classification/uav_pretrained_segmentation.py",
        "uavdamage/experiments/classification/uav_pretrained_model_screen.py",
        "uavdamage/experiments/classification/uav_mobilenet_classifier.py",
        "uavdamage/reporting/yolov8_uav_phase9_metrics.py",
        "uavdamage/validity/yolov8_uav_validity.py",
        "uavdamage/experiments/yolo/orthomosaic/validate_yolov8_uav_orthomosaic_resampling_seed17_results.py",
        "uavdamage/validity/validate_yolov8_uav_final_event_seal.py",
    ]
    for name in ("timm", "safetensors"):
        directory = ROOT / config["vendor_root"] / name
        names.extend(p.relative_to(ROOT).as_posix() for p in sorted(directory.rglob("*.py")))
    import ultralytics
    import torchvision

    for directory in (Path(ultralytics.__file__).parent, Path(torchvision.__file__).parent):
        names.extend(p.relative_to(ROOT).as_posix() for p in sorted(directory.rglob("*.py")))
    names.extend(spec["local_weight"] for spec in config["models"].values())
    return {name: sha256(ROOT / name) for name in names}


def data(c, *, assets=True):
    config = c
    folds, targets, audit, pins = segmentation.data_and_targets(config, assets=assets)
    fold = next(f for f in folds if f["info"]["fold_id"] == config["fold_id"])
    require((len(fold["train"]), len(fold["val"])) == (2254, 988), "Frozen population changed")
    require(fold["info"]["held_out_source"] == config["held_out_source"], "Held-out source changed")
    return folds, fold, targets, audit, pins


def prepare(c):
    config = c
    model_screen.metrics.branch_check()
    require(
        not any((OUT / name).exists() for name in ("segmentation", *MODELS)),
        "Cannot replace the setup after an experiment has started.",
    )
    environment_check(config)
    folds, fold, targets, audit, pins = data(config)
    records, reference_pins = segmentation.historical_yolo(config, folds, verify_checkpoints=True)
    reference = [r for r in records if r["source_file"] == config["held_out_source"]]
    segmentation.validate_records(reference, fold["val"])
    summary_path = (
        ROOT
        / config["yolo_reference"]["root"]
        / "runs"
        / f"{config['fold_id']}__control__seed17"
        / "fixed_evaluation_summary.json"
    )
    summary = read_json(summary_path)
    checkpoint = Path(summary["checkpoint_path"])
    require(
        sha256(checkpoint) == config["segmenter"]["checkpoint_sha256"]
        and checkpoint == ROOT / config["segmenter"]["checkpoint"],
        "YOLO checkpoint differs",
    )
    for f in folds:
        pins[f["manifest"].relative_to(ROOT).as_posix()] = sha256(f["manifest"])
    for row in fold["rows"]:
        for kind in ("image", "validity", "label"):
            p = model_screen.safe_asset(
                fold["manifest"],
                row,
                kind,
                (ROOT / read_json(ROOT / config["reference_config"])["base_r160_manifest"]).parent,
            )
            pins[p.relative_to(ROOT).as_posix()] = sha256(p)
    reps = [next(r["sample_id"] for r in fold["val"] if int(r["class_id"]) == k) for k in range(4)]
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "reference_predictions.json", reference)
    write_json(OUT / "reference_metrics.json", segmentation.grouped_metrics(reference, config))
    audit.update(
        selected_fold=config["fold_id"],
        train=2254,
        validation=988,
        scientific_trainings=0,
        uav_inferences=0,
        downloads=0,
        installations=0,
        training_proposal_attrition="PENDING until separately consented YOLO inference",
    )
    write_json(OUT / "preparation_audit.json", audit)
    write_json(
        OUT / "registration.json",
        {
            "status": "PREPARED",
            "config_sha256": sha256(CONFIG),
            "sources": source_pins(config),
            "input_reference_pins": {**pins, **reference_pins},
            "representatives": reps,
            "train_ids": [r["sample_id"] for r in fold["train"]],
            "validation_ids": [r["sample_id"] for r in fold["val"]],
            "reference_predictions_sha256": sha256(OUT / "reference_predictions.json"),
            "reference_metrics_sha256": sha256(OUT / "reference_metrics.json"),
        },
    )
    logger.info(
        "READY: 2,254 TRAIN / 988 VALIDATION. Local weights verified. No UAV training or inference.",
        extra={"flush": True},
    )
    return audit


def registration_check(c):
    config = c
    model_screen.metrics.branch_check()
    environment_check(config)
    r = read_json(OUT / "registration.json")
    require(r["status"] == "PREPARED" and r["config_sha256"] == sha256(CONFIG), "Preparation changed")
    for name, digest in {**r["sources"], **r["input_reference_pins"]}.items():
        require(sha256(ROOT / name) == digest, f"Prepared artifact changed: {name}")
    for name in ("reference_predictions", "reference_metrics"):
        require(sha256(OUT / f"{name}.json") == r[f"{name}_sha256"], "Reference changed")
    return r


def predicted_crop(rgb, valid, mask, size=160):
    """Predicted-mask box; keep exterior RGB, preserve aspect and alpha validity.

    No annotation, damage label or GT mask is an argument. This is not the
    rejected annotation-exterior masking. RGB is bilinear; validity nearest.
    """
    require(rgb.shape == (*mask.shape, 3) and valid.shape == mask.shape and mask.any(), "Invalid predicted ROI")
    x0, y0, x1, y1 = map(int, segmentation.mask_box(mask))
    crop, alpha = rgb[y0:y1, x0:x1].copy(), valid[y0:y1, x0:x1]
    crop[~alpha] = 0
    h, w = alpha.shape
    nw, nh = max(1, round(w * size / max(w, h))), max(1, round(h * size / max(w, h)))
    resized = np.asarray(Image.fromarray(crop).resize((nw, nh), Image.Resampling.BILINEAR)).copy()
    resized_valid = (
        np.asarray(Image.fromarray(alpha.astype(np.uint8) * 255).resize((nw, nh), Image.Resampling.NEAREST)) > 0
    )
    result = np.zeros((size, size, 3), np.uint8)
    validity = np.zeros((size, size), bool)
    left, top = (size - nw) // 2, (size - nh) // 2
    result[top : top + nh, left : left + nw] = resized
    validity[top : top + nh, left : left + nw] = resized_valid
    result[~validity] = 0
    return result, validity


def write_yolo_source_list(destination, image_paths):
    """Use the historical file loader, not Ultralytics' in-memory Python-list loader."""
    paths = [Path(p).resolve() for p in image_paths]
    require(paths and len(paths) == len(set(paths)), "YOLO source paths are empty or repeated")
    require(all(p.is_file() and p.suffix.lower() == ".png" and str(p).strip() == str(p)
                and not any(v in str(p) for v in ("\n", "\r", "*", "?", "[")) for p in paths),
            "YOLO source list requires exact local PNG paths")
    if _platform.WINDOWS:
        identities = {(st.st_dev, st.st_ino) for st in map(Path.stat, paths)}
        require(len(identities) == len(paths), "YOLO source paths are empty or repeated")
    with Path(destination).open("x") as handle:
        handle.write("\n".join(map(str, paths)) + "\n")
    return Path(destination)


def predict_yolo(model, source_list, c):
    """Local path list file only, no GT; preserve paths and historical batch16."""
    from ultralytics.data.build import load_inference_source
    from ultralytics.data.loaders import LoadImagesAndVideos
    source_list = Path(source_list)
    require(source_list.is_file() and source_list.suffix == ".txt", "YOLO needs a local source-list file")
    names = source_list.read_text().splitlines()
    require(names and all(Path(n).is_absolute() for n in names), "YOLO sources must be absolute local paths")
    expected = {Path(n).resolve() for n in names}
    require(len(expected) == len(names), "Repeated YOLO source image")
    # Inspect file-loader selection and coverage BEFORE any model forward.
    loader = load_inference_source(str(source_list), batch=16)
    require(isinstance(loader, LoadImagesAndVideos) and loader.mode == "image" and loader.bs == 16
            and len(loader.files) == len(expected) and {Path(p).resolve() for p in loader.files} == expected,
            "YOLO file-loader paths/batch changed; stop before inference")
    seen = set()
    results = model.predict(source=str(source_list), stream=True, imgsz=160, batch=16,
                            device="cpu", conf=.001, iou=.7, max_det=300, retina_masks=True,
                            end2end=False, save=False, verbose=False)
    for result in results:
        path = Path(result.path).resolve()
        require(path in expected and path not in seen, f"YOLO returned repeated/unknown image: {result.path}")
        seen.add(path)
        instances = []
        if len(result.boxes):
            require(result.masks is not None and len(result.masks.data) == len(result.boxes), "Missing YOLO masks")
            masks = result.masks.data.cpu().numpy() > .5
            require(masks.shape[1:] == (160, 160), "YOLO mask geometry changed")
            for mask, k, score in zip(masks, result.boxes.cls.tolist(), result.boxes.conf.tolist(), strict=True):
                require(mask.any(), "Empty YOLO mask; review before proceeding")
                instances.append({"mask": mask, "class_id": int(k), "confidence": float(score)})
        instances.sort(key=lambda v: (-v["confidence"], v["class_id"]))
        yield path, instances
    require(seen == expected, "Incomplete YOLO inference; missing registered images")


@contextmanager
def historical_checkpoint_namespace():
    """Resolve the original script-mode pickle name to the unchanged local class.

    Original checkpoints were saved with `yolov8_uav_validity`, while `python -m`
    imports the same implementation as `uavdamage.validity.yolov8_uav_validity`. Alias only
    that historical namespace during deserialization; preserve prior imports.
    """
    module = importlib.import_module("uavdamage.validity.yolov8_uav_validity")
    require(
        Path(module.__file__).resolve()
        == (Path(__file__).resolve().parents[2] / "validity/yolov8_uav_validity.py").resolve(),
        "Historical checkpoint adapter must be the local project implementation",
    )
    name = "yolov8_uav_validity"
    previous = sys.modules.get(name)
    if previous is not None:
        require(
            Path(getattr(previous, "__file__", "")).resolve() == Path(module.__file__).resolve(),
            "Conflicting historical module; do not substitute another implementation",
        )
    sys.modules[name] = module
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def load_segmenter(c):
    """Verified local checkpoint only; never install a module named by a pickle."""
    config = c
    from unittest.mock import patch
    from ultralytics import YOLO

    path = ROOT / config["segmenter"]["checkpoint"]
    require(
        path.is_file() and sha256(path) == config["segmenter"]["checkpoint_sha256"],
        "YOLO checkpoint changed/missing",
    )

    def denied(*args, **kwargs):
        raise RuntimeError(
            "The checkpoint requires another module. Keep this error. No dependencies will be installed."
        )

    with historical_checkpoint_namespace(), patch("ultralytics.nn.tasks.check_requirements", denied):
        return YOLO(str(path), task="segment")


def training_association(row, instances, target, valid):
    """Only TRAIN annotations may select the supervised proposal; no fallback."""
    require(row["future_split"] == "TRAIN", "Validation annotations cannot enter training association")
    for i, item in enumerate(instances):
        if (
            item["confidence"] >= 0.5
            and segmentation.mask_statistics(item["mask"], target, valid)["mask_iou_ignore"] >= 0.5
        ):
            return i
    return None


def read_instances(folder, sid):
    require(Path(sid).name == sid and sid not in (".", ".."), "Unsafe sample ID")
    return segmentation.load_instances(folder / "masks" / f"{sid}.npz")


def artifacts(folder):
    return {p.relative_to(folder).as_posix(): sha256(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "complete.json"}


def save_completion(folder, c, **details):
    write_json(folder / "complete.json", {"config_sha256": sha256(CONFIG),
               "artifacts": artifacts(folder), **details})


def verify_artifacts(folder):
    done = read_json(folder / "complete.json")
    require(done["config_sha256"] == sha256(CONFIG), "Completion config changed")
    require(done["artifacts"] == artifacts(folder), "Result is missing, altered or has unexpected files")
    return done


def verify_segmentation(c, fold, targets):
    config = c
    folder = OUT / "segmentation"
    done = verify_artifacts(folder)
    require(
        done["inference_cases"] == len(fold["rows"])
        and done["new_yolo_trainings"] == 0
        and done["checkpoint_sha256"] == config["segmenter"]["checkpoint_sha256"]
        and done["input_batch_size"] == 16
        and done["split_inference_calls"] == 2,
        "Wrong segmentation scope",
    )
    records, associations = [], {}
    for row in fold["rows"]:
        sid = row["sample_id"]
        instances = read_instances(folder, sid)
        _, target, valid = segmentation.load_supervision(row, fold["manifest"], targets[sid])
        if row["future_split"] == "TRAIN":
            associations[sid] = training_association(row, instances, target, valid)
        else:
            records.append(segmentation.evaluate_instances(row, instances, target, valid))
    require(
        associations == read_json(folder / "training_associations.json"),
        "Training proposal association changed",
    )
    require(
        records == read_json(folder / "reference_predictions.json"),
        "Saved YOLO masks no longer reproduce records",
    )
    segmentation.validate_records(records, fold["val"])
    reference = read_json(OUT / "reference_metrics.json")
    current = segmentation.grouped_metrics(records, config)
    for key in (
        *GEOMETRY,
        "macro_f1",
        "weighted_f1",
        "balanced_accuracy",
        "combined_major_destroyed_recall",
        "confusion_matrix",
    ):
        a, b = reference["pooled"][key], current["pooled"][key]
        require(
            a == b if isinstance(a, (list, int)) else math.isclose(a, b, rel_tol=0, abs_tol=1e-8),
            f"YOLO inference does not reproduce the historical control: {key}. Stop for review.",
        )
    return associations


def segment(c, fold, targets, update):
    config = c
    model_screen.metrics.configure_torch(config)
    folder = OUT / "segmentation"
    require(not folder.exists(), "Segmentation partial/completed; do not overwrite")
    folder.mkdir()
    update("segment", "STARTED")
    started = time.perf_counter()
    rows_by_path = {(fold["manifest"].parent / row["image_path"]).resolve(): row for row in fold["rows"]}
    require(len(rows_by_path) == len(fold["rows"]), "Different buildings share a YOLO input path")
    require({r["future_split"] for r in fold["rows"]} == {"TRAIN", "VALIDATION"}, "Unexpected YOLO input split")
    # Same checkpoint/cache, each image once. Keep validation batch boundaries
    # identical to the historical validation-only file-list inference.
    source_lists = [
        write_yolo_source_list(
            folder / name, [p for p, r in rows_by_path.items() if r["future_split"] == split]
        )
        for split, name in (("TRAIN", "train_images.txt"), ("VALIDATION", "validation_images.txt"))
    ]
    model = load_segmenter(config)
    records, associations, seen = [], {}, set()
    representatives = read_json(OUT / "registration.json")["representatives"]
    prediction_stream = (
        result for source_list in source_lists for result in predict_yolo(model, source_list, config)
    )
    for path, instances in prediction_stream:
        require(path in rows_by_path and path not in seen, f"YOLO returned repeated/unknown image: {path}")
        seen.add(path)
        row = rows_by_path[path]
        sid = row["sample_id"]
        segmentation.save_instances(folder / "masks" / f"{sid}.npz", instances)
        # Annotations enter only AFTER independent prediction, for supervision/evaluation.
        _, target, valid = segmentation.load_supervision(row, fold["manifest"], targets[sid])
        if row["future_split"] == "TRAIN":
            associations[sid] = training_association(row, instances, target, valid)
        else:
            records.append(segmentation.evaluate_instances(row, instances, target, valid))
            if sid in representatives:
                segmentation.save_visual(
                    row, fold["manifest"], target, instances, folder / "visuals" / f"{sid}.png"
                )
                with Image.open(path) as image:
                    rgb = np.asarray(image).copy()
                # First confidence-ranked eligible proposal; do not use GT to choose the shown input.
                proposal = next((v for v in instances if v["confidence"] >= 0.5), None)
                if proposal is not None:
                    crop, _ = predicted_crop(rgb, valid, proposal["mask"])
                    Image.fromarray(crop).save(folder / "visuals" / f"{sid}_classifier_input.png")
        if len(seen) % 100 == 0:
            logger.info(f"YOLO: {len(seen)}/{len(rows_by_path)} crops", extra={"flush": True})
    require(seen == set(rows_by_path), "Incomplete YOLO inference")
    del model
    # The file loader sorts physical paths; persisted records follow the manifest
    # so independent reconstruction and classifier pairing remain deterministic.
    by_id = {r["sample_id"]: r for r in records}
    records = [by_id[r["sample_id"]] for r in fold["rows"] if r["future_split"] == "VALIDATION"]
    write_json(folder / "training_associations.json", associations)
    write_json(folder / "reference_predictions.json", records)
    totals, selected = Counter(), Counter()
    for row in fold["train"]:
        key = f"{row['event']}|{row['source_file']}|class{row['class_id']}"
        totals[key] += 1
        selected[key] += associations[row["sample_id"]] is not None
    require(
        {int(r["class_id"]) for r in fold["train"] if associations[r["sample_id"]] is not None}
        == set(range(4)),
        "Some damage class has no matched TRAIN proposal; review, do not change thresholds",
    )
    write_json(
        folder / "attrition.json",
        {
            "input_train": len(fold["train"]),
            "selected_train": sum(selected.values()),
            "by_event_source_class": {
                k: {"total": totals[k], "selected": selected[k], "excluded": totals[k] - selected[k]}
                for k in totals
            },
            "in_sample_train_proposals": True,
            "cross_fitted_train_proposals": False,
        },
    )
    write_json(
        folder / "runtime.json", {"seconds": time.perf_counter() - started, "inference_cases": len(seen)}
    )
    save_completion(
        folder,
        config,
        inference_cases=len(seen),
        new_yolo_trainings=0,
        checkpoint_sha256=config["segmenter"]["checkpoint_sha256"],
        input_batch_size=16,
        split_inference_calls=2,
    )
    verify_segmentation(config, fold, targets)
    update("segment", "COMPLETED")


def build_encoder(c, model_id, *, synthetic=False):
    config = c
    require(model_id in MODELS, "Unprepared model")
    model_screen.metrics.configure_torch(config)
    spec = config["models"][model_id]
    if model_id == "mobilenet":
        from torchvision.models import mobilenet_v3_small

        model = mobilenet_v3_small(weights=None)
        if not synthetic:
            model.load_state_dict(
                torch.load(ROOT / spec["local_weight"], map_location="cpu", weights_only=True), strict=True
            )
        encoder = nn.Sequential(model.features, model.avgpool, nn.Flatten(1))
    else:
        vendor_path(config)
        import timm

        encoder = timm.create_model(
            spec["timm_name"], pretrained=False, num_classes=0, global_pool="avg", img_size=160
        )
        if not synthetic:
            from safetensors.torch import load_file

            encoder.load_state_dict(load_file(str(ROOT / spec["local_weight"]), device="cpu"), strict=True)
    encoder.requires_grad_(False)
    encoder.eval()
    return encoder


def features(encoder, rgb):
    require(
        not encoder.training and not any(p.requires_grad for p in encoder.parameters()),
        "Encoder must be frozen/eval",
    )
    with torch.inference_mode():
        value = encoder(rgb)
    require(value.ndim == 2 and torch.isfinite(value).all().item(), "Invalid encoder features")
    return value.detach().clone()


def build_feature_cache(c, model_id, fold, associations, folder):
    config = c
    encoder = build_encoder(config, model_id)
    items, vectors, pending, pending_items = [], [], [], []
    started = time.perf_counter()

    def flush(encoder):
        """Encode the current batch before releasing the encoder after the final flush."""
        if pending:
            vector = features(encoder, torch.stack(pending)).numpy()
            require(vector.shape[1] == config["models"][model_id]["num_features"], "Feature dimension changed")
            vectors.append(vector)
            items.extend(pending_items)
            pending.clear()
            pending_items.clear()

    for row in fold["rows"]:
        sid = row["sample_id"]
        instances = read_instances(OUT / "segmentation", sid)
        indices = (
            ([associations[sid]] if associations[sid] is not None else [])
            if row["future_split"] == "TRAIN"
            else range(len(instances))
        )
        if not indices:
            continue
        with Image.open(fold["manifest"].parent / row["image_path"]) as image:
            rgb = np.asarray(image).copy()
        with Image.open(fold["manifest"].parent / row["validity_path"]) as image:
            valid = np.asarray(image) > 0
        for i in indices:
            crop, _ = predicted_crop(rgb, valid, instances[i]["mask"])
            pending.append(model_screen.metrics.normalize_rgb(crop, config))
            pending_items.append({"sample_id": sid, "proposal_index": i, "split": row["future_split"]})
            if len(pending) == config["training"]["batch_size"]:
                flush(encoder)
        if len(items) and len(items) % 500 < config["training"]["batch_size"]:
            logger.info(f"{model_id}: {len(items)} features extracted", extra={"flush": True})
    flush(encoder)
    require(vectors, "Empty feature population")
    array = np.concatenate(vectors).astype(np.float32)
    np.save(folder / "features.npy", array, allow_pickle=False)
    write_json(folder / "feature_items.json", items)
    write_json(
        folder / "extraction.json",
        {
            "seconds": time.perf_counter() - started,
            "items": len(items),
            "encoder_state_sha256": model_screen.metrics.state_hash(encoder),
            "weight_sha256": config["models"][model_id]["sha256"],
            "frozen_eval": True,
        },
    )
    del encoder
    return array, items


def fit_head(c, x_train, y_train, folder, *, validation=None):
    """Only training arrays control updates. Validation is logging-only."""
    config = c
    model_screen.metrics.configure_torch(config)
    require(len(x_train) == len(y_train) and len(y_train) > 0, "Empty/misaligned training data")
    model = nn.Linear(x_train.shape[1], 4)
    t = config["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["epochs"], eta_min=t["eta_min"])
    x, y = torch.from_numpy(np.array(x_train, copy=True)), torch.tensor(y_train, dtype=torch.long)
    history = []
    folder.mkdir(parents=True, exist_ok=True)
    for epoch in range(t["epochs"]):
        model.train()
        total = 0.0
        order = model_screen.metrics.epoch_order(len(y), t["seed"], epoch)
        for start in range(0, len(y), t["batch_size"]):
            ids = order[start : start + t["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[ids]), y[ids])
            require(torch.isfinite(loss).item(), "Nonfinite loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        model.eval()
        val_loss = None
        if validation is not None and len(validation[1]):
            vx, vy = validation
            with torch.no_grad():
                val_loss = nn.functional.cross_entropy(
                    model(torch.from_numpy(vx)), torch.tensor(vy, dtype=torch.long)
                ).item()
        history.append(
            {
                "epoch": epoch + 1,
                "training_loss": total / len(y),
                "validation_loss_on_detected": val_loss,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        torch.save(
            {"state_dict": model.state_dict(), "epoch": epoch + 1, "seed": t["seed"]},
            folder / f"epoch_{epoch + 1:02d}.pt",
        )
        scheduler.step()
        logger.info(
            f"Classifier: epoch {epoch + 1}/{t['epochs']}; loss TRAIN {total / len(y):.5f}", extra={"flush": True}
        )
    write_json(folder / "loss_history.json", history)
    return model.eval()


def records_from_probabilities(c, fold, targets, items, probabilities):
    require(
        probabilities.shape == (len(items), 4)
        and np.isfinite(probabilities).all()
        and np.all((probabilities >= 0) & (probabilities <= 1))
        and np.allclose(probabilities.sum(1), 1, rtol=0, atol=1e-6),
        "Invalid probabilities",
    )
    values = {(v["sample_id"], v["proposal_index"]): p for v, p in zip(items, probabilities, strict=True)}
    require(
        len(values) == len(items) and all(v["split"] == "VALIDATION" for v in items),
        "Unpaired validation features",
    )
    records, conditional, expected = [], [], set()
    for row in fold["val"]:
        sid = row["sample_id"]
        originals = read_instances(OUT / "segmentation", sid)
        instances = []
        for i, old in enumerate(originals):
            expected.add((sid, i))
            require((sid, i) in values, "Classifier omitted a proposal")
            p = values[sid, i]
            instances.append({**old, "class_id": int(p.argmax())})
        _, target, valid = segmentation.load_supervision(row, fold["manifest"], targets[sid])
        record = segmentation.evaluate_instances(row, instances, target, valid)
        for i, prediction in enumerate(record["predictions"]):
            p = values[sid, i]
            prediction.update(probabilities=p.tolist(), classifier_probability=float(p.max()), proposal_index=i)
        # No classifier-probability threshold: YOLO localization controls coverage.
        eligible = [(i, v) for i, v in enumerate(record["predictions"]) if v["confidence"] >= 0.5]
        eligible.sort(key=lambda pair: (-pair[1]["confidence"], pair[1]["class_id"]))
        match = next((i for i, v in eligible if v["mask_iou_ignore"] >= 0.5), None)
        if match is not None:
            conditional.append(
                {
                    "sample_id": sid,
                    "true_class_id": int(row["class_id"]),
                    "probabilities": values[sid, match].tolist(),
                    "source_file": row["source_file"],
                    "event": row["event"],
                    "modality": "UAS",
                }
            )
        records.append(record)
    require(expected == set(values), "Extra/misassigned classifier feature")
    segmentation.validate_records(records, fold["val"])
    return records, conditional


def score(c, records, conditional):
    config = c
    result = segmentation.grouped_metrics(records, config)
    reference = read_json(OUT / "reference_metrics.json")
    for key in GEOMETRY:
        require(math.isclose(result["pooled"][key], reference["pooled"][key], rel_tol=0, abs_tol=1e-8),
                f"Frozen YOLO geometry changed: {key}; inspect ties/association before proceeding")
    result["conditional_classifier"] = model_screen.metrics.grouped_metrics(conditional) if conditional else None
    result["conditional_classifier_denominator"] = len(conditional)
    result["conditional_classifier_excluded_misses"] = len(records)-len(conditional)
    return result


def verify_classifier(c, model_id, fold, targets):
    config = c
    folder = OUT / model_id
    done = verify_artifacts(folder)
    require(
        done["new_classifier_trainings"] == 1
        and done["epochs"] == 30
        and done["validation_cases"] == len(fold["val"]),
        "Classifier execution scope changed",
    )
    require(
        done["segmentation_receipt_sha256"] == sha256(OUT / "segmentation/complete.json"),
        "Unpaired segmentation",
    )
    associations = read_json(OUT / "segmentation/training_associations.json")
    expected_items = []
    for row in fold["rows"]:
        sid = row["sample_id"]
        if row["future_split"] == "TRAIN":
            indices = [associations[sid]] if associations[sid] is not None else []
        else:
            indices = range(len(read_instances(OUT / "segmentation", sid)))
        expected_items.extend(
            {"sample_id": sid, "proposal_index": i, "split": row["future_split"]} for i in indices
        )
    require(
        read_json(folder / "feature_items.json") == expected_items, "Classifier input population/order changed"
    )
    cache = np.load(folder / "features.npy", mmap_mode="r", allow_pickle=False)
    require(
        cache.shape == (len(expected_items), config["models"][model_id]["num_features"])
        and cache.dtype == np.float32
        and np.isfinite(cache).all(),
        "Invalid feature cache",
    )
    history = read_json(folder / "loss_history.json")
    require([v["epoch"] for v in history] == list(range(1, 31)), "Missing/reselected training epochs")
    require(all((folder / f"epoch_{i:02d}.pt").is_file() for i in range(1, 31)), "Missing head checkpoint")
    extraction = read_json(folder / "extraction.json")
    require(
        extraction["weight_sha256"] == config["models"][model_id]["sha256"] and extraction["frozen_eval"],
        "Encoder extraction provenance changed",
    )
    items = read_json(folder / "validation_items.json")
    require(
        items == [v for v in expected_items if v["split"] == "VALIDATION"],
        "Validation feature sequence changed",
    )
    probabilities = np.load(folder / "probabilities.npy", allow_pickle=False)
    records, conditional = records_from_probabilities(config, fold, targets, items, probabilities)
    require(records == read_json(folder / "predictions.json"), "Predictions cannot be reconstructed")
    result = score(config, records, conditional)
    require(result == read_json(folder / "metrics.json"), "Metrics cannot be reconstructed")
    return result


def plot_losses(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = read_json(folder / "loss_history.json")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        [v["epoch"] for v in history], [v["training_loss"] for v in history], label="TRAIN matched proposals"
    )
    ax.plot(
        [v["epoch"] for v in history],
        [v["validation_loss_on_detected"] for v in history],
        label="VALIDATION detected only",
    )
    ax.set(xlabel="Epoch", ylabel="Cross entropy", title="Frozen encoder + linear head; fixed epoch30")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "loss_curves.png")
    plt.close(fig)


def classifier(c, model_id, fold, targets, associations, update):
    config = c
    require(model_id in MODELS, "Unknown classifier")
    folder = OUT / model_id
    require(not folder.exists(), "Partial/completed classifier; do not overwrite")
    folder.mkdir()
    update(model_id, "STARTED")
    started = time.perf_counter()
    x, items = build_feature_cache(config, model_id, fold, associations, folder)
    rows = {r["sample_id"]: r for r in fold["rows"]}
    train_idx = [i for i, v in enumerate(items) if v["split"] == "TRAIN"]
    val_idx = [i for i, v in enumerate(items) if v["split"] == "VALIDATION"]
    # Diagnostic held-out loss on detected target buildings. No update/selection.
    val_records = read_json(OUT / "segmentation/reference_predictions.json")
    matched = {}
    for r in val_records:
        for i, p in enumerate(r["predictions"]):
            if p["confidence"] >= 0.5 and p["mask_iou_ignore"] >= 0.5:
                matched[r["sample_id"]] = i
                break
    diag = [i for i in val_idx if matched.get(items[i]["sample_id"]) == items[i]["proposal_index"]]
    train_started = time.perf_counter()
    model = fit_head(
        config,
        x[train_idx],
        [int(rows[items[i]["sample_id"]]["class_id"]) for i in train_idx],
        folder,
        validation=(x[diag], [int(rows[items[i]["sample_id"]]["class_id"]) for i in diag]),
    )
    training_seconds = time.perf_counter() - train_started
    inference_started = time.perf_counter()
    with torch.no_grad():
        probabilities = model(torch.from_numpy(x[val_idx])).softmax(1).numpy()
    classification_seconds = time.perf_counter() - inference_started
    val_items = [items[i] for i in val_idx]
    np.save(folder / "probabilities.npy", probabilities, allow_pickle=False)
    write_json(folder / "validation_items.json", val_items)
    records, conditional = records_from_probabilities(config, fold, targets, val_items, probabilities)
    write_json(folder / "predictions.json", records)
    write_json(folder / "metrics.json", score(config, records, conditional))
    reps = read_json(OUT / "registration.json")["representatives"]
    for row in fold["val"]:
        if row["sample_id"] in reps:
            sid = row["sample_id"]
            instances = read_instances(OUT / "segmentation", sid)
            mapping = {
                v["proposal_index"]: probabilities[i] for i, v in enumerate(val_items) if v["sample_id"] == sid
            }
            for i, instance in enumerate(instances):
                instance["class_id"] = int(mapping[i].argmax())
            _, target, _ = segmentation.load_supervision(row, fold["manifest"], targets[sid])
            segmentation.save_visual(
                row, fold["manifest"], target, instances, folder / "visuals" / f"{sid}.png"
            )
    plot_losses(folder)
    peak_rss = _platform.peak_rss_bytes()
    write_json(
        folder / "runtime.json",
        {
            "seconds": time.perf_counter() - started,
            "training_seconds_including_logging_and_checkpoints": training_seconds,
            "classification_softmax_seconds": classification_seconds,
            "process_peak_rss_bytes": peak_rss,
            "train_items": len(train_idx),
            "validation_proposals": len(val_idx),
            "validation_cases": len(fold["val"]),
            "new_classifier_trainings": 1,
        },
    )
    save_completion(
        folder,
        config,
        new_classifier_trainings=1,
        epochs=30,
        validation_cases=len(fold["val"]),
        segmentation_receipt_sha256=sha256(OUT / "segmentation/complete.json"),
    )
    verify_classifier(config, model_id, fold, targets)
    update(model_id, "COMPLETED")


def comparison(c, fold, targets):
    config = c
    summaries = {"yolov8n": read_json(OUT / "reference_metrics.json")}
    for model_id in MODELS:
        if (OUT / model_id / "complete.json").exists():
            summaries[model_id] = verify_classifier(config, model_id, fold, targets)
    guards = {
        k: segmentation.safeguards(summaries["yolov8n"], v, config) for k, v in summaries.items() if k != "yolov8n"
    }
    write_json(
        OUT / "comparison.json",
        {
            "models": summaries,
            "guardrails_vs_yolo": guards,
            "scientific_decision": "PENDING",
            "complete_classifiers": len(summaries) - 1,
            "claim_boundary": config["claim_boundary"],
        },
    )
    lines = [
        "# Comparación híbrida: Kennedy Green, semilla 17",
        "",
        "Mismos 988 edificios; las omisiones y falsas detecciones cuentan.",
        "",
        "| Sistema | Macro F1 | F1 ponderado | Recall grave | Graves omitidos | Falsas alertas graves | Cobertura |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, value in summaries.items():
        p = value["pooled"]
        name = "YOLOv8n-seg histórico" if k == "yolov8n" else f"YOLOv8 → {config['models'][k]['display_name']}"
        lines.append(
            f"| {name} | {p['macro_f1']:.4f} | {p['weighted_f1']:.4f} | "
            f"{p['combined_major_destroyed_recall']:.4f} | {p['dangerous_false_negative_count']} | "
            f"{p['severe_false_positive_alerts_total']} | {p['building_coverage']:.4f} |"
        )
    lines += [
        "",
        f"Clasificadores completos: {len(summaries) - 1}/2. Decisión científica: PENDING.",
        "Geometría YOLO congelada: los clasificadores solo pueden cambiar las categorías de daño.",
        "Los JSON incluyen clases minoritarias, matriz con omisiones, IoU/Dice/AP, evento/fuente/UAS y calibración.",
        "La calibración softmax del clasificador excluye edificios no detectados; se informa su denominador.",
        "Entrenamiento con propuestas YOLO dentro de TRAIN (sin cross-fitting): posible diferencia de "
        "calidad frente a VALIDATION.",
        "Una fuente y una semilla; recortes centrados por anotación. Sin conclusión sobre imágenes "
        "completas o eventos nuevos.",
        "Tiempo total y pérdida por época se guardan por clasificador; no se elige retrospectivamente otro checkpoint.",
        "No hay adopción automática, nuevas semillas ni acceso a Hurricane Laura.",
    ]
    (OUT / "resultado_es.md").write_text("\n".join(lines) + "\n")
    return OUT / "resultado_es.md"
