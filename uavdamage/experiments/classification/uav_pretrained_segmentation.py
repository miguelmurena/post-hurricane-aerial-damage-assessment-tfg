"""Same-target segmentation+damage comparison; no GT mask enters prediction."""
from __future__ import annotations

import csv
import gzip
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

from uavdamage._logging import get_logger
from uavdamage.experiments.classification import uav_pretrained_model_screen as model_screen
from uavdamage.reporting import yolov8_uav_phase9_metrics as evaluator

logger = get_logger(__name__)

shared = model_screen  # Historical module alias.

ROOT = model_screen.ROOT
CONFIG = ROOT / "configs/uav_pretrained_segmentation_seed17.json"
OUT = ROOT / "outputs/local_context/uav_pretrained_segmentation_seed17"
REGISTRATION = OUT / "registration.json"
STATE = model_screen.STATE
MODELS = model_screen.MODELS
read_json, write_json, sha256, require = (
    model_screen.read_json,
    model_screen.write_json,
    model_screen.sha256,
    model_screen.require,
)


def load_config():
    experiment_config = read_json(CONFIG)
    require(experiment_config["task"] == "building_instance_segmentation_and_damage", "Wrong task")
    require(
        experiment_config["training"]["seed"] == 17
        and experiment_config["training"]["epochs"] == experiment_config["training"]["checkpoint_epoch"] == 30,
        "Only seed17 fixed epoch30 prepared",
    )
    require(
        experiment_config["evaluation"]["confidence_threshold"]
        == experiment_config["evaluation"]["instance_match_mask_iou"]
        == 0.5,
        "Historical comparison thresholds changed",
    )
    require(
        not experiment_config["training"]["full_fine_tuning"]
        and experiment_config["training"]["device"] == "cpu",
        "Frozen CPU recipe required",
    )
    require(
        experiment_config["input"]["augmentation"] == "none" and experiment_config["input"]["size"] == 160,
        "Frozen input changed",
    )
    require(
        not experiment_config["segmentation"]["ground_truth_at_inference"]
        and not experiment_config["authorization"]["final_event"],
        "Forbidden GT/final-event access",
    )
    return experiment_config


def registration_check(c):
    model_screen.metrics.branch_check()
    r = read_json(REGISTRATION)
    require(r["status"] == "PREPARED" and r["config_sha256"] == sha256(CONFIG), "Segmentation preparation changed")
    for name, digest in r["sources"].items():
        require(sha256(ROOT / name) == digest, f"Prepared source changed: {name}")
    for name, digest in r["reference_artifacts"].items():
        require(sha256(ROOT / name) == digest, f"Historical reference changed: {name}")
    block = read_json(STATE).get("pretrained_segmentation_seed17", {})
    require(block.get("manual_models") == list(MODELS) and block.get("final_event_access_authorized") is False,
            "Segmentation manual gate missing")
    return r


def data_and_targets(c, *, assets=True):
    config = c
    folds, audit = model_screen.audit_data(config, assets=assets)
    prep = read_json(ROOT / config["reference_preparation"])
    by_id = {r["sample_id"]: r for r in folds[0]["rows"]}
    targets, target_hashes = {}, {}
    for fold in prep["folds"]:
        summary = fold["evaluation_target_summary"]
        require(summary["status"] == "PASS" and summary["pillow"] == "9.0.1"
                and summary["exact_manifest_pixel_counts"], "Exact historical rasterizer evidence required")
        allowed = (ROOT / fold["fold_root"] / "evaluation_targets").resolve()
        for record in summary["records"]:
            sid = record["sample_id"]
            require(sid not in targets and sid in by_id, "Duplicate/unexpected target")
            row = by_id[sid]
            require(int(row["class_id"]) == record["class_id"], "Target class changed")
            require(int(row["polygon_mask_pixel_count"]) == record["pixel_count"], "Target pixel count changed")
            p = (allowed / f"{sid}.png").resolve()
            require(p.is_relative_to(allowed), "Target escaped registered development directory")
            targets[sid] = p
            target_hashes[p.relative_to(ROOT).as_posix()] = record["mask_sha256"]
            if assets:
                require(sha256(p) == record["mask_sha256"], "Exact target mask hash changed")
                with Image.open(p) as image:
                    require(image.mode == "L" and image.size == (160, 160), "Invalid target mask")
                    mask = np.asarray(image) > 0
                require(int(mask.sum()) == record["pixel_count"], "Target raster pixels changed")
                load_supervision(row, folds[0]["manifest"], p)
    require(set(targets) == set(by_id), "All 3242 exact target masks required")
    audit.update(exact_historical_target_masks=len(targets), ground_truth_in_prediction=False,
                 rasterization="Reused exact Pillow9 masks; no Pillow12 re-rasterization")
    return folds, targets, audit, target_hashes


def load_supervision(row, manifest, target_path):
    with Image.open(target_path) as image:
        building = np.asarray(image) > 0
    with Image.open(manifest.parent / row["validity_path"]) as image:
        valid = np.asarray(image) > 0
    target = np.zeros(building.shape, dtype=np.uint8)
    target[building] = int(row["class_id"]) + 1
    target[~valid] = 255
    require(
        int((building & valid).sum()) == int(row["supervised_polygon_pixel_count"]),
        "Supervised alpha pixels changed",
    )
    return target, building, valid


def save_target_audit(c, folds, targets, audit):
    """Same representative IDs for all candidates; figures stay local/ignored."""
    rows = {r["sample_id"]: r for r in folds[0]["rows"]}
    manifest = folds[0]["manifest"]
    ids = audit["representative_sample_ids"]
    canvas = Image.new("RGB", (660, 200 * math.ceil(len(ids) / 2)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, sid in enumerate(ids):
        row = rows[sid]
        supervision, building, valid = load_supervision(row, manifest, targets[sid])
        with Image.open(manifest.parent / row["image_path"]) as image:
            rgb = np.asarray(image).copy()
        overlay = rgb.copy()
        overlay[building & valid] = (.5 * overlay[building & valid] + .5 * np.array([0, 230, 0])).astype(np.uint8)
        overlay[~valid] = np.array([230, 0, 230], dtype=np.uint8)
        x, y = (i % 2) * 330, (i // 2) * 200
        draw.text((x + 3, y + 2), f"{row['event']} / damage {row['class_id']} / {sid[:10]}", fill="black")
        draw.text((x + 3, y + 18), "RGB input         target green / ignore magenta", fill="black")
        canvas.paste(Image.fromarray(rgb), (x + 3, y + 37))
        canvas.paste(Image.fromarray(overlay), (x + 167, y + 37))
    OUT.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT / "target_audit.png")


def spatial_features(encoder, model_id, rgb):
    """Only RGB and frozen parameters. No polygon, box, label or building prompt."""
    require(
        not encoder.training and not any(p.requires_grad for p in encoder.parameters()),
        "Encoder must be frozen/eval",
    )
    with torch.inference_mode():
        x = encoder.forward_features(rgb)
        if model_id == "convnextv2":
            require(x.shape[1:] == (768, 5, 5), "Unexpected ConvNeXt spatial shape")
        else:
            prefix = encoder.num_prefix_tokens
            require(prefix == 5 and x.shape[1:] == (105, 384), "Unexpected ViT token layout")
            x = x[:, prefix:].transpose(1, 2).reshape(len(rgb), 384, 10, 10)
    require(torch.isfinite(x).all().item(), "Nonfinite spatial features")
    return x.detach()


class DamageSegmenter(nn.Module):
    """Five pixel classes, with a shared decoder recipe for all three encoders."""

    def __init__(self, channels):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(channels, 64, 1), nn.GroupNorm(8, 64), nn.GELU())
        self.refine = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(), nn.Conv2d(32, 5, 1)
        )

    def forward(self, features):
        x = self.project(features)
        x = F.interpolate(x, (40, 40), mode="bilinear", align_corners=False)
        return F.interpolate(self.refine(x), (160, 160), mode="bilinear", align_corners=False)


def segmentation_loss(logits, target):
    require(target.ndim == 3 and logits.shape[0] == target.shape[0] and logits.shape[1] == 5, "Bad segmentation batch")
    require(torch.any(target != 255).item(), "All pixels ignored")
    return F.cross_entropy(logits, target, ignore_index=255)


def connected_components(binary):
    """Deterministic 8-connected components; no GT-derived selection or minimum-area tuning."""
    binary = np.asarray(binary, dtype=bool)
    require(binary.ndim == 2, "Binary map must be 2-D")
    seen = np.zeros(binary.shape, dtype=bool)
    height, width = binary.shape
    result = []
    for y, x in zip(*np.nonzero(binary), strict=True):
        if seen[y, x]:
            continue
        q, positions = deque([(int(y), int(x))]), []
        seen[y, x] = True
        while q:
            yy, xx = q.popleft()
            positions.append((yy, xx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = yy + dy, xx + dx
                    if 0 <= ny < height and 0 <= nx < width and binary[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
        mask = np.zeros(binary.shape, dtype=bool)
        yy, xx = zip(*positions)
        mask[yy, xx] = True
        result.append(mask)
    return result


def predict_instances(probabilities, spec):
    # Signature deliberately accepts no target/validity/annotation.
    p = np.asarray(probabilities, dtype=np.float64)
    require(p.ndim == 3 and p.shape[0] == 5 and np.isfinite(p).all(), "Bad pixel probabilities")
    require(np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(0), 1, atol=1e-6, rtol=0), "Pixel probabilities invalid")
    masks = connected_components(1 - p[0] >= spec["foreground_probability_threshold"])
    instances = []
    for mask in masks:
        class_scores = p[1:, mask].mean(1)
        k = int(class_scores.argmax())
        confidence = float(class_scores[k])
        if confidence >= spec["prediction_confidence_floor"]:
            instances.append({"class_id": k, "confidence": confidence, "mask": mask})
    instances.sort(key=lambda r: (-r["confidence"], r["class_id"]))
    return instances[:spec["maximum_instances"]]


def mask_box(mask):
    yy, xx = np.nonzero(mask)
    require(len(xx) > 0, "Empty mask")
    return [float(xx.min()), float(yy.min()), float(xx.max() + 1), float(yy.max() + 1)]


def box_iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return float(intersection / union) if union else 0.


def mask_statistics(predicted, target, valid):
    # Exact pure geometry from the pinned historical YOLO evaluator.
    raw_union = int((predicted | target).sum())
    p, t = predicted & valid, target & valid
    union, intersection = int((p | t).sum()), int((p & t).sum())
    pb, tb = ~predicted & valid, ~target & valid
    bg_union, bg_intersection = int((pb | tb).sum()), int((pb & tb).sum())
    return {"mask_iou_raw": float((predicted & target).sum() / raw_union) if raw_union else 1.,
            "mask_iou_ignore": intersection / union if union else 1.,
            "background_iou_ignore": bg_intersection / bg_union if bg_union else 1.,
            "dice_ignore": 2 * intersection / int(p.sum() + t.sum()) if p.sum() + t.sum() else 1.}


def evaluate_instances(row, instances, target, valid):
    """GT is introduced AFTER image-only predictions have been produced."""
    predictions = []
    for i, item in enumerate(instances):
        predictions.append({"rank": i + 1, "class_id": item["class_id"], "confidence": item["confidence"],
                            "box_iou": box_iou(mask_box(item["mask"]), mask_box(target)),
                            **mask_statistics(item["mask"], target, valid)})
    return {"sample_id": row["sample_id"], "true_class_id": int(row["class_id"]), "true_label": row["label"],
            "source_file": row["source_file"], "event": row["event"], "imagery_modality": "UAS",
            "empty_background_iou_ignore": float((~target & valid).sum() / valid.sum()) if valid.sum() else 0.,
            "predictions": predictions}


def validate_records(records, rows):
    expected = {r["sample_id"]: r for r in rows}
    require(
        len(records) == len(expected) and {r["sample_id"] for r in records} == set(expected),
        "Unpaired OOF population",
    )
    for r in records:
        row = expected[r["sample_id"]]
        require(
            r["true_class_id"] == int(row["class_id"])
            and r["source_file"] == row["source_file"]
            and r["event"] == row["event"]
            and r["imagery_modality"] == "UAS",
            "Prediction metadata changed",
        )
        require(0 <= r["empty_background_iou_ignore"] <= 1, "Bad background score")
        require(
            [p["rank"] for p in r["predictions"]] == list(range(1, len(r["predictions"]) + 1)), "Rank changed"
        )
        for p in r["predictions"]:
            require(p["class_id"] in range(4), "Bad predicted class")
            for name in (
                "confidence",
                "box_iou",
                "mask_iou_raw",
                "mask_iou_ignore",
                "background_iou_ignore",
                "dice_ignore",
            ):
                require(math.isfinite(p[name]) and 0 <= p[name] <= 1, f"Bad {name}")


def severe_alerts(records, confidence=.5, match=.5):
    tp, fn, fp, unmatched_severe = 0, 0, 0, 0
    for row in records:
        eligible = evaluator._eligible_predictions(row, confidence)
        matched = evaluator._greedy_target_match(eligible, "mask_iou_ignore", match)
        is_severe = row["true_class_id"] >= 2
        detected = matched is not None and eligible[matched]["class_id"] >= 2
        tp += int(is_severe and detected)
        fn += int(is_severe and not detected)
        fp += int(not is_severe and detected)
        unmatched_severe += sum(p["class_id"] >= 2 for i, p in enumerate(eligible) if i != matched)
    return {"severe_true_positives": tp, "severe_false_negatives": fn,
            "severe_false_positive_matched_safe_buildings": fp, "severe_unmatched_alerts": unmatched_severe,
            "severe_false_positive_alerts_total": fp + unmatched_severe}


def detailed_metrics(records, c):
    config = c
    e = config["evaluation"]
    result = evaluator.threshold_metrics(records, e["confidence_threshold"], e["instance_match_mask_iou"])
    result.pop("dangerous_false_negatives")
    result.update(severe_alerts(records, e["confidence_threshold"], e["instance_match_mask_iou"]))
    result["mask_ap"] = evaluator.average_precision_metrics(records, "mask_iou_ignore", e["ap_iou_thresholds"])
    result["calibration"] = evaluator.detection_calibration(
        records, e["confidence_threshold"], match_iou=e["instance_match_mask_iou"]
    )
    return result


def grouped_metrics(records, c):
    config = c
    result = {"pooled": detailed_metrics(records, config)}
    for field in ("source_file", "event", "imagery_modality"):
        result[field] = {
            key: detailed_metrics([r for r in records if r[field] == key], config)
            for key in sorted({r[field] for r in records})
        }
    result["equal_source_macro_f1"] = float(np.mean([m["macro_f1"] for m in result["source_file"].values()]))
    result["diagnostic_thresholds"] = {
        str(t): {
            k: v
            for k, v in evaluator.threshold_metrics(records, t).items()
            if k not in ("dangerous_false_negatives",)
        }
        for t in config["evaluation"]["diagnostic_thresholds"]
    }
    return result


def historical_yolo(c, folds, *, verify_checkpoints=True):
    config = c
    records, pins = [], {}
    for fold in folds:
        fid = fold["info"]["fold_id"]
        root = ROOT / config["yolo_reference"]["root"] / "runs" / f"{fid}__control__seed17"
        summary_path = root / "fixed_evaluation_summary.json"
        summary = read_json(summary_path)
        require(
            summary["status"] == "PASS"
            and summary["condition"] == "control"
            and summary["checkpoint_epoch"] == 30
            and summary["confidence_threshold"] == 0.5
            and not summary["checkpoint_selected_on_validation"]
            and not summary["threshold_selected_on_validation"],
            "Historical YOLO endpoint differs",
        )
        require(
            summary["fold_id"] == fid
            and summary["held_out_source"] == fold["info"]["held_out_source"]
            and summary["validation_rows"] == len(fold["val"])
            and all(summary["checks"].values()),
            "Historical YOLO fold/isolation checks differ",
        )
        training = summary["training"]
        arguments = training["resolved_training_arguments"]
        require(
            training["status"] == "PASS"
            and training["epochs_completed"] == 30
            and training["zero_augmentation"]
            and arguments["seed"] == 17
            and arguments["imgsz"] == 160
            and arguments["epochs"] == 30
            and arguments["task"] == "segment",
            "Historical YOLO training recipe differs",
        )
        path = Path(summary["prediction_record"])
        require(path.resolve().is_relative_to(root.resolve()), "Reference predictions outside run")
        with gzip.open(path, "rt") as handle:
            current = [json.loads(line) for line in handle if line.strip()]
        validate_records(current, fold["val"])
        computed = evaluator.threshold_metrics(current, 0.5)
        reported = summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"]
        for key in (
            "macro_f1",
            "weighted_f1",
            "balanced_accuracy",
            "building_coverage",
            "combined_major_destroyed_recall",
            "ignore_aware_mean_iou",
            "ignore_aware_foreground_mean_iou",
            "ignore_aware_dice",
            "class_metrics",
            "confusion_matrix",
        ):
            require(computed[key] == reported[key], f"Historical YOLO recomputation differs: {fid}/{key}")
        for p in (summary_path, path):
            pins[p.relative_to(ROOT).as_posix()] = sha256(p)
        if verify_checkpoints:
            checkpoint = Path(summary["checkpoint_path"])
            require(checkpoint.resolve().is_relative_to(root.resolve()), "Checkpoint outside historical run")
            require(sha256(checkpoint) == summary["checkpoint_sha256"], "Historical checkpoint changed")
            pins[checkpoint.relative_to(ROOT).as_posix()] = summary["checkpoint_sha256"]
        records.extend(current)
    validate_records(records, folds[0]["rows"])
    for name in (config["yolo_reference"]["summary"], config["yolo_reference"]["validation"]):
        pins[name] = sha256(ROOT / name)
    require(
        read_json(ROOT / config["yolo_reference"]["validation"])["status"] == "PASS",
        "YOLO independent validation not passed",
    )
    return records, pins


def build_feature_cache(c, model_id, encoder, folds, folder, progress):
    config = c
    rows, manifest = folds[0]["rows"], folds[0]["manifest"]
    channels, side = config["models"][model_id]["num_features"], 5 if model_id == "convnextv2" else 10
    cache_path = folder / "spatial_features.npy"
    cache = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.float32, shape=(len(rows), channels, side, side))
    before, start = model_screen.metrics.state_hash(encoder), time.monotonic()
    size = config["training"]["extraction_batch_size"]
    for offset in range(0, len(rows), size):
        batch = []
        for row in rows[offset:offset+size]:
            with Image.open(manifest.parent / row["image_path"]) as image:
                batch.append(model_screen.metrics.normalize_rgb(np.asarray(image), config))
        x = spatial_features(encoder, model_id, torch.stack(batch)).cpu().numpy()
        cache[offset:offset+len(x)] = x
        if offset % (size * 10) == 0 or offset + size >= len(rows):
            progress("EXTRACTING", images=min(offset+size, len(rows)))
            logger.info(f"[{model_id}] spatial maps: {min(offset+size,len(rows))}/{len(rows)}", extra={"flush": True})
    cache.flush()
    require(model_screen.metrics.state_hash(encoder) == before, "Frozen encoder changed")
    info = {"shape": list(cache.shape), "sha256": sha256(cache_path), "encoder_sha256": before,
            "sample_order_sha256": model_screen.metrics.sequence_hash([r["sample_id"] for r in rows]),
            "seconds": time.monotonic()-start, "data_fitted_statistics": False}
    write_json(folder / "features.json", info)
    return cache, info


def feature_batches(cache, target_arrays, ids, size):
    for offset in range(0, len(ids), size):
        chosen = ids[offset:offset+size]
        x = torch.from_numpy(np.array(cache[chosen], copy=True))
        y = torch.from_numpy(np.stack([target_arrays[i] for i in chosen]).astype(np.int64))
        yield x, y, chosen


def loss_on_split(decoder, cache, targets, ids, size):
    total, count = 0., 0
    decoder.eval()
    with torch.inference_mode():
        for x, y, _ in feature_batches(cache, targets, ids, size):
            value = F.cross_entropy(decoder(x), y, ignore_index=255, reduction="sum").item()
            total += value
            count += int((y != 255).sum())
    require(count > 0 and math.isfinite(total), "Invalid split loss")
    return total / count


def fit_fold(c, cache, target_arrays, rows, fold, folder, progress):
    config = c
    folder.mkdir(parents=True, exist_ok=False)
    t, index = config["training"], {r["sample_id"]: i for i, r in enumerate(rows)}
    train, val = [index[r["sample_id"]] for r in fold["train"]], [index[r["sample_id"]] for r in fold["val"]]
    torch.manual_seed(t["seed"])
    decoder = DamageSegmenter(cache.shape[1])
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"],
                                betas=tuple(t["betas"]), eps=t["epsilon"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=t["eta_min"])
    history = []
    for epoch in range(t["epochs"]):
        decoder.train()
        order = [train[i] for i in model_screen.metrics.epoch_order(len(train), 17, epoch)]
        loss_sum, pixel_count = 0., 0
        for x, y, _ in feature_batches(cache, target_arrays, order, t["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(decoder(x), y)
            require(torch.isfinite(loss).item(), "Nonfinite segmentation training loss")
            loss.backward()
            optimizer.step()
            pixels = int((y != 255).sum())
            loss_sum += loss.item() * pixels
            pixel_count += pixels
        validation_loss = loss_on_split(decoder, cache, target_arrays, val, t["batch_size"])
        history.append({"epoch": epoch+1, "train_cross_entropy": loss_sum/pixel_count,
                        "validation_cross_entropy": validation_loss, "learning_rate": optimizer.param_groups[0]["lr"]})
        schedule.step()
        write_json(folder / "loss_history.json", history)
        progress("TRAINING", fold_id=fold["info"]["fold_id"], epoch=epoch+1)
        logger.info(
            f"[{fold['info']['fold_id']}] epoch {epoch + 1}/30 | train {loss_sum / pixel_count:.4f} | val "
            f"{validation_loss:.4f}",
            extra={"flush": True},
        )
    decoder.eval()
    torch.save({"decoder": decoder.state_dict(), "epoch":30,"seed":17}, folder / "decoder_epoch30.pt")
    return decoder


def evaluate_fold(c, decoder, cache, target_arrays, rows, fold, targets, folder, representatives):
    config = c
    index, records = {r["sample_id"]: i for i, r in enumerate(rows)}, []
    mask_pins = {}
    # Prediction uses only frozen feature maps and trained decoder parameters.
    decoder.eval()
    for row in fold["val"]:
        sid = row["sample_id"]
        x = torch.from_numpy(np.array(cache[index[sid] : index[sid] + 1], copy=True))
        with torch.inference_mode():
            probs = decoder(x).softmax(1)[0].cpu().numpy()
        instances = predict_instances(probs, config["segmentation"])
        mask_path = folder / "prediction_masks" / f"{sid}.npz"
        save_instances(mask_path, instances)
        mask_pins[sid] = sha256(mask_path)
        _, target, valid = load_supervision(row, fold["manifest"], targets[sid])
        records.append(evaluate_instances(row, instances, target, valid))
        if sid in representatives:
            save_visual(row, fold["manifest"], target, instances, folder / "examples" / f"{sid}.png")
    validate_records(records, fold["val"])
    write_json(folder / "predictions.json", records)
    write_json(folder / "prediction_masks_manifest.json", mask_pins)
    write_json(folder / "metrics.json", grouped_metrics(records, config))
    completion = {
        "fold_id": fold["info"]["fold_id"],
        "checkpoint_epoch": 30,
        "checkpoint_selected_on_validation": False,
        "train_sample_ids_sha256": model_screen.metrics.sequence_hash([r["sample_id"] for r in fold["train"]]),
        "artifacts": {
            name: sha256(folder / name)
            for name in (
                "decoder_epoch30.pt",
                "loss_history.json",
                "predictions.json",
                "metrics.json",
                "prediction_masks_manifest.json",
            )
        },
    }
    write_json(folder / "complete.json", completion)
    return records, completion


def save_instances(path, instances):
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = (
        np.stack([np.packbits(p["mask"].reshape(-1)) for p in instances])
        if instances
        else np.empty((0, 3200), dtype=np.uint8)
    )
    np.savez_compressed(
        path,
        packed_masks=packed,
        class_ids=np.array([p["class_id"] for p in instances], dtype=np.int64),
        confidences=np.array([p["confidence"] for p in instances], dtype=np.float64),
    )


def load_instances(path):
    with np.load(path, allow_pickle=False) as data:
        packed, classes, confidences = data["packed_masks"], data["class_ids"], data["confidences"]
    require(packed.dtype == np.uint8 and packed.shape == (len(classes), 3200)
            and confidences.shape == classes.shape == (len(classes),), "Invalid persisted mask archive")
    require(np.all((classes >= 0) & (classes < 4)) and np.all((confidences >= 0) & (confidences <= 1))
            and np.isfinite(confidences).all(), "Invalid persisted prediction classes/confidences")
    return [{"class_id": int(k), "confidence": float(p), "mask": np.unpackbits(mask).reshape(160, 160).astype(bool)}
            for mask, k, p in zip(packed, classes, confidences, strict=True)]


def plot_losses(folder, folds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, fold in zip(axes.flat, folds):
        fid = fold["info"]["fold_id"]
        history = read_json(folder / "folds" / fid / "loss_history.json")
        ax.plot(
            [r["epoch"] for r in history],
            [r["train_cross_entropy"] for r in history],
            label="Train optimization",
        )
        ax.plot(
            [r["epoch"] for r in history],
            [r["validation_cross_entropy"] for r in history],
            label="Held-out source",
        )
        ax.set(title=fid, xlabel="Epoch", ylabel="Pixel cross entropy")
        ax.legend()
    axes.flat[-1].axis("off")
    fig.suptitle("Frozen encoder / segmentation and damage decoder / fixed epoch 30")
    fig.tight_layout()
    fig.savefig(folder / "loss_curves.png", dpi=150)
    plt.close(fig)


def save_visual(row, manifest, target, instances, path):
    with Image.open(manifest.parent/row["image_path"]) as image:
        rgb = np.asarray(image).copy()
    gt, pred = rgb.copy(), rgb.copy()
    gt[target] = (.5 * gt[target] + .5 * np.array([0,200,0])).astype(np.uint8)
    accepted = [p for p in instances if p["confidence"] >= .5]
    colors = [np.array(v) for v in [(30,150,255),(250,220,20),(255,130,30),(230,30,40)]]
    for p in accepted:
        pred[p["mask"]] = (.5*pred[p["mask"]]+.5*colors[p["class_id"]]).astype(np.uint8)
    sheet = Image.new("RGB", (480,200), "white")
    draw=ImageDraw.Draw(sheet)
    draw.text((3,3),f"{row['event']} | GT damage {row['class_id']} | {row['sample_id'][:12]}",fill="black")
    for i,(name,value) in enumerate(zip(["RGB","Ground truth","Predicted / conf >= .5"],[rgb,gt,pred],strict=True)):
        draw.text((i*160+3,18),name,fill="black");sheet.paste(Image.fromarray(value),(i*160,40))
    path.parent.mkdir(parents=True, exist_ok=True);sheet.save(path)


def run_candidate(c, model_id, weight, progress):
    config = c
    require(model_id in MODELS, "Model outside manual scope")
    registration_check(config)
    model_screen.environment_check(config, vendor=True)
    model_screen.configure(config)
    folds, targets, audit, _ = data_and_targets(config, assets=True)
    folder = OUT / "models" / model_id
    if (folder / "complete.json").exists():
        return verify_candidate(config, model_id, folds)
    require(
        not folder.exists(),
        "This experiment is partial. Review and separate authorization are required before repeating or resuming.",
    )
    encoder = model_screen.build_encoder(config, model_id, weight)
    # Real-weight spatial check on zeros before consuming a scientific run.
    spatial_features(encoder, model_id, torch.zeros(2, 3, 160, 160))
    folder.mkdir(parents=True)
    started = {
        "model_id": model_id,
        "config_sha256": sha256(CONFIG),
        "weight_sha256": config["models"][model_id]["sha256"],
    }
    write_json(folder / "started.json", started)
    start = time.monotonic()
    try:
        progress("STARTED")
        cache, feature_info = build_feature_cache(config, model_id, encoder, folds, folder, progress)
        del encoder
        rows = folds[0]["rows"]
        target_arrays = [load_supervision(r, folds[0]["manifest"], targets[r["sample_id"]])[0] for r in rows]
        records, completed = [], []
        for fold in folds:
            sub = folder / "folds" / fold["info"]["fold_id"]
            decoder = fit_fold(config, cache, target_arrays, rows, fold, sub, progress)
            prediction, done = evaluate_fold(
                config,
                decoder,
                cache,
                target_arrays,
                rows,
                fold,
                targets,
                sub,
                set(audit["representative_sample_ids"]),
            )
            records.extend(prediction)
            completed.append(done)
            del decoder
        validate_records(records, rows)
        write_json(folder / "predictions.json", records)
        write_json(folder / "metrics.json", grouped_metrics(records, config))
        plot_losses(folder, folds)
        write_json(
            folder / "complete.json",
            {
                **started,
                "status": "COMPLETED",
                "scientific_decision": "PENDING",
                "folds": completed,
                "features": feature_info,
                "total_seconds": time.monotonic() - start,
                "audit": audit,
                "artifacts": {
                    name: sha256(folder / name)
                    for name in ("predictions.json", "metrics.json", "loss_curves.png", "features.json")
                },
            },
        )
        verified = verify_candidate(config, model_id, folds)
        progress("COMPLETED", folds=5, epochs=150)
    except BaseException as exc:
        write_json(
            folder / "interrupted.json", {"type": type(exc).__name__, "partial_retry_resume_authorized": False}
        )
        progress("STOPPED_PARTIAL")
        raise
    return verified


def verify_candidate(c, model_id, folds=None):
    config = c
    audited_folds, targets, _, _ = data_and_targets(config, assets=False)
    if folds is None:
        folds = audited_folds
    folder = OUT / "models" / model_id
    done = read_json(folder / "complete.json")
    require(
        done["status"] == "COMPLETED" and done["config_sha256"] == sha256(CONFIG),
        "Changed/incomplete segmentation run",
    )
    require(done["weight_sha256"] == config["models"][model_id]["sha256"], "Weight provenance changed")
    for name, digest in done["artifacts"].items():
        require(sha256(folder / name) == digest, f"Changed {name}")
    require(
        sha256(folder / "spatial_features.npy") == done["features"]["sha256"], "Spatial feature cache changed"
    )
    require(
        done["features"]["sample_order_sha256"]
        == model_screen.metrics.sequence_hash([r["sample_id"] for r in folds[0]["rows"]]),
        "Feature order changed",
    )
    require(len(done["folds"]) == 5, "Incomplete folds")
    assembled = []
    for fold in folds:
        fid = fold["info"]["fold_id"]
        sub = folder / "folds" / fid
        item = next(x for x in done["folds"] if x["fold_id"] == fid)
        require(
            item["checkpoint_epoch"] == 30 and not item["checkpoint_selected_on_validation"],
            "Changed checkpoint rule",
        )
        require(
            item["train_sample_ids_sha256"]
            == model_screen.metrics.sequence_hash([r["sample_id"] for r in fold["train"]]),
            "Changed training population",
        )
        for name, digest in item["artifacts"].items():
            require(sha256(sub / name) == digest, f"Changed fold artifact {name}")
        require(
            [r["epoch"] for r in read_json(sub / "loss_history.json")] == list(range(1, 31)),
            "Incomplete loss history",
        )
        records = read_json(sub / "predictions.json")
        validate_records(records, fold["val"])
        assembled.extend(records)
        mask_pins = read_json(sub / "prediction_masks_manifest.json")
        require(set(mask_pins) == {r["sample_id"] for r in fold["val"]}, "Unpaired persisted mask population")
        recomputed = []
        for row in fold["val"]:
            mask_path = sub / "prediction_masks" / f"{row['sample_id']}.npz"
            require(sha256(mask_path) == mask_pins[row["sample_id"]], "Persisted mask changed")
            instances = load_instances(mask_path)
            _, target, valid = load_supervision(row, fold["manifest"], targets[row["sample_id"]])
            recomputed.append(evaluate_instances(row, instances, target, valid))
        require(recomputed == records, "Saved mask geometry does not reproduce prediction scores")
    require(assembled == read_json(folder / "predictions.json"), "Unpaired pooled predictions")
    require(grouped_metrics(assembled, config) == read_json(folder / "metrics.json"), "Metric recomputation differs")
    return done


def safeguards(reference, candidate, c):
    config = c
    rule = config["evaluation"]["decision_rule"]
    a, b = reference["pooled"], candidate["pooled"]
    cells = []
    for source in reference["source_file"]:
        for name in ("major damage", "destroyed"):
            x, y = (
                reference["source_file"][source]["class_metrics"][name],
                candidate["source_file"][source]["class_metrics"][name],
            )
            require(x["support"] == y["support"], "Unpaired minority class population")
            if x["support"] >= rule["supported_cell_minimum"]:
                cells.append(
                    {
                        "source_file": source,
                        "class": name,
                        "support": x["support"],
                        "delta_recall": y["recall"] - x["recall"],
                    }
                )
    checks = {
        "severe_recall_improves": b["combined_major_destroyed_recall"] > a["combined_major_destroyed_recall"],
        "severe_FN_not_increased": b["dangerous_false_negative_count"] <= a["dangerous_false_negative_count"],
        "equal_source_macro_F1_floor": candidate["equal_source_macro_f1"] - reference["equal_source_macro_f1"]
        >= rule["equal_source_macro_f1_floor_delta"],
        "supported_major_destroyed_cells": all(
            x["delta_recall"] >= rule["major_destroyed_recall_floor_delta"] for x in cells
        ),
    }
    return {
        "checks": checks,
        "all_pass": all(checks.values()),
        "cells": cells,
        "scientific_decision": "PENDING",
    }


def comparison(c):
    config = c
    folds,_,_,_=data_and_targets(config,assets=False)
    yolo,_=historical_yolo(config,folds,verify_checkpoints=False)
    summaries={"yolov8n":grouped_metrics(yolo,config)}
    names = {
        "yolov8n": "YOLOv8n-seg control (reused)",
        **{k: config["models"][k]["display_name"] + " + decoder" for k in MODELS},
    }
    for model_id in MODELS:
        if (OUT/"models"/model_id/"complete.json").exists():
            verify_candidate(config,model_id,folds)
            summaries[model_id]=read_json(OUT/"models"/model_id/"metrics.json")
    decisions={k:safeguards(summaries["yolov8n"],v,config) for k,v in summaries.items() if k!="yolov8n"}
    rank = sorted(
        summaries,
        key=lambda k: (
            -summaries[k]["pooled"]["combined_major_destroyed_recall"],
            -summaries[k]["pooled"]["macro_f1"],
            k,
        ),
    )
    write_json(OUT/"comparison.json",{"models":summaries,"severe_recall_ranking":rank,"guardrails_against_yolo":decisions,
                                    "scientific_decision":"PENDING","claim_boundary":config["claim_boundary"]})
    lines=["# Segmentación + daño: comparación directa", "", (
        "Mismos recortes/folds, semilla17, época30, confianza0.5 e IoU0.5. Todos los edificios cuentan; "
        "una omisión es un error."
    ),"",
           "| Modelo | Macro F1 | Recall grave | Graves omitidos | Falsas alertas graves | Cobertura | "
           "IoU foreground | Dice |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    csv_rows=[]
    for k in rank:
        p=summaries[k]["pooled"]
        lines.append(
            f"| {names[k]} | {p['macro_f1']:.4f} | {p['combined_major_destroyed_recall']:.4f} | "
            f"{p['dangerous_false_negative_count']} | {p['severe_false_positive_alerts_total']} | "
            f"{p['building_coverage']:.4f} | {p['ignore_aware_foreground_mean_iou']:.4f} | "
            f"{p['ignore_aware_dice']:.4f} |"
        )
        csv_rows.append(
            {
                "model_id": k,
                **{
                    field: p[field]
                    for field in (
                        "macro_f1",
                        "weighted_f1",
                        "balanced_accuracy",
                        "combined_major_destroyed_recall",
                        "dangerous_false_negative_count",
                        "severe_false_positive_alerts_total",
                        "building_coverage",
                        "missed_building_rate",
                        "ignore_aware_mean_iou",
                        "ignore_aware_foreground_mean_iou",
                        "ignore_aware_dice",
                    )
                },
                "equal_source_macro_f1": summaries[k]["equal_source_macro_f1"],
            }
        )
    complete=len(summaries)==4
    eligible=[k for k in MODELS if k in decisions and decisions[k]["all_pass"]]
    preferred=next((k for k in rank if k in eligible),"yolov8n") if complete else None
    lines+=["",f"Comparación {'completa' if complete else 'parcial'}: {len(summaries)-1}/3 modelos nuevos."]
    if complete:
        lines += [f"Candidato para revisión antes de más semillas: **{names[preferred]}**.",
                  "Si ninguno pasa las salvaguardas frente a YOLO, se conserva YOLO como referencia. La "
                  "decisión científica sigue PENDING."]
    lines += ["", (
        "comparison.json incluye F1 ponderado, balanced accuracy, resultados por "
        "fuente/evento/modalidad, clases, matriz con columna missed, IoU por clase verdadera, AP de "
        "máscaras y calibración de detecciones."
    ),
              "Las falsas alertas graves incluyen edificios seguros emparejados y detecciones graves "
              "sobrantes; se presentan ambos componentes por separado.",
              "IoU/Dice usan exactamente el evaluador histórico de YOLO; las omisiones reciben "
              "foreground IoU/Dice 0. Las clases no cambian la definición geométrica.",
              "Cada modelo nuevo genera loss_curves.png y ejemplos RGB/máscara real/predicción en las mismas muestras.",
              "", (
                  "Límite: comparación directa dentro de recortes centrados con anotaciones. No "
                  "demuestra búsqueda autónoma en imágenes completas. Nuevos decodificadores con "
                  "encoders congelados frente al YOLO histórico entrenado completo: compara estos "
                  "sistemas y recetas, no el máximo potencial de cada arquitectura. Una semilla; Laura "
                  "aislado; MobileNet sin localización queda fuera de esta tabla."
              ), ""]
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"comparison_es.md").write_text("\n".join(lines))
    with (OUT/"comparison.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    return OUT/"comparison_es.md"
