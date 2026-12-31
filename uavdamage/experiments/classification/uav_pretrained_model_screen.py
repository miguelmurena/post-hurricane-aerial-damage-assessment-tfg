"""Pinned, local-only frozen-encoder comparison. Import performs no network/model work."""
from __future__ import annotations

import csv
import importlib.metadata
import math
import os
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.classification import uav_mobilenet_classifier as metrics
from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as split_qa

logger = get_logger(__name__)

CONFIG = ROOT / "configs/uav_pretrained_model_screen_seed17.json"
OUT = ROOT / "outputs/local_context/uav_pretrained_model_screen_seed17"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
REGISTRATION = OUT / "registration.json"
MODELS = ("dinov3", "convnextv2", "lingbot")
write_json, sha256, require = metrics.write_json, metrics.sha256, metrics.require
read_json = metrics.read_json


def load_config():
    experiment_config = read_json(CONFIG)
    require(tuple(experiment_config["models"]) == MODELS, "Changed candidate order")
    t = experiment_config["training"]
    require(
        t["seed"] == 17 and t["epochs"] == t["checkpoint_epoch"] == 30,
        "Only seed17 and fixed epoch30 are prepared",
    )
    require(t["device"] == "cpu" and not t["full_fine_tuning"] and not t["amp"], "Frozen CPU/fp32 required")
    require(
        experiment_config["input"]["size"] == 160
        and not experiment_config["input"]["resize"]
        and not experiment_config["input"]["center_crop"]
        and experiment_config["input"]["augmentation"] == "none",
        "Input protocol changed",
    )
    require(not experiment_config["authorization"]["final_event"], "Final event forbidden")
    return experiment_config


def configure(c):
    config = c
    metrics.configure_torch(config)
    os.environ["TIMM_USE_NAFLEX"] = "0"


def registration_check(c):
    config = c
    metrics.branch_check()
    r = read_json(REGISTRATION)
    require(r["status"] == "PREPARED" and r["config_sha256"] == sha256(CONFIG), "Preparation changed")
    for name, digest in r["sources"].items():
        require(sha256(ROOT / name) == digest, f"Prepared source changed: {name}")
    state = read_json(STATE)
    gate = state.get("pretrained_model_screen_seed17", {})
    require(gate.get("experiment_id") == config["experiment_id"] and gate.get("manual_models") == list(MODELS),
            "Manual model preparation gate missing")
    require(gate.get("final_event_access_authorized") is False, "Final-event gate changed")
    return r


def environment_check(c, *, vendor=False):
    config = c
    expected = config["environment"]
    require(platform.python_version() == expected["python"], "Python version changed")
    for name in ("torch", "torchvision", "numpy", "pillow"):
        require(importlib.metadata.version(name) == expected[name], f"Base dependency changed: {name}")
    if vendor:
        for name, version in expected["vendor"].items():
            require(importlib.metadata.version(name) == version, f"Vendor dependency changed: {name}")
        import timm
        import safetensors

        require(Path(timm.__file__).resolve().is_relative_to(OUT / "vendor"), "timm must use isolated vendor")
        require(
            Path(safetensors.__file__).resolve().is_relative_to(OUT / "vendor"),
            "safetensors must use isolated vendor",
        )
    return {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "numpy", "pillow")}


def validate_fold_rows(rows, held_out):
    require(len({r["sample_id"] for r in rows}) == len(rows), "Duplicate sample ID")
    require({r["future_split"] for r in rows} == {"TRAIN", "VALIDATION"}, "Unknown or absent split")
    train = [r for r in rows if r["future_split"] == "TRAIN"]
    val = [r for r in rows if r["future_split"] == "VALIDATION"]
    require({r["source_file"] for r in val} == {held_out}, "Validation source changed")
    require(held_out not in {r["source_file"] for r in train}, "Source leaked into TRAIN")
    for field in ("building_id", "building_group_id", "split_group_id"):
        require(all(r[field] for r in rows), f"Empty {field}")
        require(not ({r[field] for r in train} & {r[field] for r in val}), f"Overlapping {field}")
    require(all(r["augmentation_applied"] == "False" for r in rows), "This screen has no augmentation")
    require(all(r["event"] in {"Hurricane Ian", "Hurricane Ida", "Hurricane Idalia"} for r in rows),
            "Unexpected event; do not read any final-event asset")
    return train, val


def safe_asset(manifest, row, kind, allowed_root):
    # Check the resolved path BEFORE opening or hashing any image/label.
    p = (manifest.parent / row[f"{kind}_path"]).resolve()
    require(p.is_relative_to(allowed_root.resolve()), f"Asset outside frozen development root: {kind}")
    return p


def audit_data(c, *, assets=True):
    config = c
    ref_path, prep_path = ROOT / config["reference_config"], ROOT / config["reference_preparation"]
    require(sha256(ref_path) == config["reference_config_sha256"], "Reference config changed")
    require(sha256(prep_path) == config["reference_preparation_sha256"], "Reference preparation changed")
    ref, prep = read_json(ref_path), read_json(prep_path)
    base = ROOT / ref["base_r160_manifest"]
    require(sha256(base) == ref["expected_base_r160_manifest_sha256"], "Frozen R160 manifest changed")
    _, isolation = split_qa.validate_split(ref, prep)
    require(len(prep["folds"]) == 5, "Exactly five source folds required")
    folds, canonical = [], {}
    metadata = ("sample_id", "class_id", "label", "source_file", "event", "building_id",
                "building_group_id", "split_group_id", "image_file_sha256", "validity_sha256", "label_sha256")
    for f in prep["folds"]:
        manifest = ROOT / f["materialized_manifest"]
        rows = sorted(split_qa.read_csv(manifest), key=lambda r: r["sample_id"])
        train, val = validate_fold_rows(rows, f["held_out_source"])
        require(len(train) == f["train_rows"] and len(val) == f["validation_rows"], "Fold counts changed")
        current = {r["sample_id"]: tuple(r[k] for k in metadata) for r in rows}
        if canonical:
            require(current == canonical, "Cross-fold population or metadata differs")
        else:
            canonical = current
        for row in rows:
            for kind in ("image", "validity", "label"):
                safe_asset(manifest, row, kind, base.parent)
        folds.append({"info": f, "manifest": manifest, "rows": rows, "train": train, "val": val})
    rows, manifest = folds[0]["rows"], folds[0]["manifest"]
    require(len(rows) == 3242 and sum(int(r["class_id"]) >= 2 for r in rows) == 757, "Frozen population changed")
    representatives = {}
    for row in rows:
        k = int(row["class_id"])
        require(0 <= k < 4 and row["label"] == config["classes"][k], "Class mapping changed")
        require(0 <= float(row["native_polygon_alpha_invalid_fraction"]) <= .5, "Alpha rejection rule violated")
        for flag in ("dark_rgb_validity_used", "global_auto_contrast_applied", "median_3x3_applied"):
            require(row[flag] == "False", f"Rejected preprocessing present: {flag}")
        representatives.setdefault((row["source_file"], k), row["sample_id"])
        if assets:
            paths = {kind: safe_asset(manifest, row, kind, base.parent) for kind in ("image", "validity", "label")}
            for kind, p in paths.items():
                digest = row["image_file_sha256"] if kind == "image" else row[f"{kind}_sha256"]
                require(sha256(p) == digest, f"Changed {kind} for {row['sample_id']}")
            with Image.open(paths["image"]) as image:
                require(image.mode == "RGB" and image.size == (160, 160), "R160 RGB required")
                rgb = np.asarray(image).copy()
            with Image.open(paths["validity"]) as image:
                require(image.size == (160, 160), "Validity size changed")
                validity = np.asarray(image)
            require(validity.ndim == 2 and set(np.unique(validity)).issubset({0, 255}), "Invalid validity mask")
            require(not np.any(rgb[validity == 0]), "Invalid RGB must be black before normalization")
            label = paths["label"].read_text().strip().split()
            require(label and int(label[0]) == k, "Target class changed")
    audit = {**isolation, "assets_checked": assets, "class_counts": dict(Counter(r["class_id"] for r in rows)),
             "final_event_asset_reads": 0, "representative_sample_ids": list(representatives.values()),
             "claim_boundary": config["claim_boundary"]}
    return folds, audit


def make_visual_audit(c, folds, audit):
    """Display the exact input and its normalization round-trip; no new preprocessing."""
    config = c
    from PIL import ImageDraw
    manifest = folds[0]["manifest"]
    by_id = {r["sample_id"]: r for r in folds[0]["rows"]}
    ids = audit["representative_sample_ids"]
    canvas = Image.new("RGB", (710, 205 * math.ceil(len(ids) / 2)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, sid in enumerate(ids):
        row = by_id[sid]
        with Image.open(manifest.parent / row["image_path"]) as im:
            rgb = np.asarray(im).copy()
        tensor = metrics.normalize_rgb(rgb, config)
        restored = ((tensor * torch.tensor(config["input"]["std"])[:, None, None]
                     + torch.tensor(config["input"]["mean"])[:, None, None]) * 255).permute(1, 2, 0).numpy()
        require(np.array_equal(np.rint(restored).clip(0, 255).astype(np.uint8), rgb), "Normalization changed pixels")
        x, y = (i % 2) * 355, (i // 2) * 205
        draw.text((x + 5, y + 2), f"{row['event']} / class {row['class_id']} / {sid[:10]}", fill="black")
        draw.text((x + 5, y + 18), "RGB input             normalized -> RGB", fill="black")
        canvas.paste(Image.fromarray(rgb), (x + 5, y + 36))
        canvas.paste(Image.fromarray(np.rint(restored).clip(0, 255).astype(np.uint8)), (x + 180, y + 36))
    p = OUT / "input_audit.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(p)
    return p


def build_encoder(c, model_id, weight_path=None, *, synthetic=False):
    config = c
    import timm

    configure(config)
    spec = config["models"][model_id]
    kwargs = {"num_classes": spec["original_num_classes"], "global_pool": "avg"}
    if model_id != "convnextv2":
        kwargs["img_size"] = 160
    # Never let timm fetch weights or silently substitute a random initialization.
    encoder = timm.create_model(spec["timm_name"], pretrained=False, **kwargs)
    if synthetic:
        require(weight_path is None, "Synthetic architecture check cannot load scientific weights")
    else:
        require(weight_path is not None, "Verified pretrained weights are mandatory")
        path = Path(weight_path)
        require(
            path.stat().st_size == spec["size_bytes"] and sha256(path) == spec["sha256"],
            "Weight verification failed",
        )
        from safetensors.torch import load_file

        encoder.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    encoder.reset_classifier(0, global_pool="avg")
    encoder.requires_grad_(False)
    encoder.eval()
    require(encoder.num_features == spec["num_features"], "Feature dimension changed")
    with torch.inference_mode():
        test = encoder(torch.zeros(2, 3, 160, 160))
    require(
        test.shape == (2, spec["num_features"]) and torch.isfinite(test).all().item(),
        "R160 architecture check failed",
    )
    require(
        not encoder.training and not any(p.requires_grad for p in encoder.parameters()),
        "Encoder must stay frozen/eval",
    )
    return encoder


def extraction(c, model_id, folds, encoder, folder, progress):
    config = c
    rows, manifest = folds[0]["rows"], folds[0]["manifest"]
    size = config["training"]["extraction_batch_size"]
    before = metrics.state_hash(encoder)
    start, chunks = time.monotonic(), []
    for offset in range(0, len(rows), size):
        batch = []
        for row in rows[offset : offset + size]:
            with Image.open(manifest.parent / row["image_path"]) as image:
                batch.append(metrics.normalize_rgb(np.asarray(image), config))
        with torch.inference_mode():
            features = encoder(torch.stack(batch)).detach().cpu().numpy()
        require(
            features.shape == (len(batch), config["models"][model_id]["num_features"])
            and np.isfinite(features).all(),
            "Invalid extracted features",
        )
        chunks.append(features)
        if offset % (size * 10) == 0 or offset + size >= len(rows):
            progress("EXTRACTING", images=min(offset + size, len(rows)), total=len(rows))
            logger.info(f"[{model_id}] features: {min(offset + size, len(rows))}/{len(rows)}", extra={"flush": True})
    require(metrics.state_hash(encoder) == before, "Frozen encoder state changed during extraction")
    array = np.concatenate(chunks).astype(np.float32, copy=False)
    tmp = folder / "features.npy.tmp"
    with tmp.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    tmp.replace(folder / "features.npy")
    info = {
        "n": len(rows),
        "dimension": array.shape[1],
        "sample_order_sha256": metrics.sequence_hash([r["sample_id"] for r in rows]),
        "feature_file_sha256": sha256(folder / "features.npy"),
        "encoder_state_sha256": before,
        "weight_sha256": config["models"][model_id]["sha256"],
        "seconds": time.monotonic() - start,
        "encoder_frozen": True,
        "encoder_eval": True,
        "data_fitted_statistics": False,
    }
    write_json(folder / "features.json", info)
    return torch.from_numpy(array.copy()), info


def train_standardization(x_train):
    require(x_train.ndim == 2 and len(x_train) > 0 and torch.isfinite(x_train).all().item(), "Invalid TRAIN features")
    mean = x_train.mean(0)
    std = x_train.std(0, correction=0)
    return mean, torch.where(std < 1e-6, torch.ones_like(std), std)


def fit_head(features, rows, fold, c, folder, progress):
    config = c
    t = config["training"]
    index = {r["sample_id"]: i for i, r in enumerate(rows)}
    train_idx = [index[r["sample_id"]] for r in fold["train"]]
    val_idx = [index[r["sample_id"]] for r in fold["val"]]
    raw_train, raw_val = features[train_idx], features[val_idx]
    mean, std = train_standardization(raw_train)
    train_x, val_x = (raw_train - mean) / std, (raw_val - mean) / std
    train_y = torch.tensor([int(r["class_id"]) for r in fold["train"]])
    val_y = torch.tensor([int(r["class_id"]) for r in fold["val"]])
    torch.manual_seed(t["seed"])
    head = nn.Linear(features.shape[1], 4)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=t["learning_rate"],
        weight_decay=t["weight_decay"],
        betas=tuple(t["betas"]),
        eps=t["epsilon"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["epochs"], eta_min=t["eta_min"])
    fold_id, history, start = fold["info"]["fold_id"], [], time.monotonic()
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "started.json", {"fold_id": fold_id, "seed": t["seed"]})
    for epoch in range(t["epochs"]):
        head.train()
        order = metrics.epoch_order(len(train_x), t["seed"], epoch)
        lr = optimizer.param_groups[0]["lr"]
        for offset in range(0, len(order), t["batch_size"]):
            selected = order[offset : offset + t["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(head(train_x[selected]), train_y[selected])
            require(torch.isfinite(loss).item(), "Nonfinite head loss")
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            train_loss = nn.functional.cross_entropy(head(train_x), train_y).item()
            val_logits = head(val_x)
            val_loss = nn.functional.cross_entropy(val_logits, val_y).item()
        require(math.isfinite(train_loss) and math.isfinite(val_loss), "Nonfinite evaluation loss")
        history.append(
            {
                "epoch": epoch + 1,
                "train_cross_entropy": train_loss,
                "validation_cross_entropy": val_loss,
                "learning_rate": lr,
            }
        )
        scheduler.step()
        progress("TRAINING_HEAD", fold_id=fold_id, epoch=epoch + 1, epochs=t["epochs"])
        logger.info(
            f"[{fold_id}] epoch {epoch + 1}/30 | training loss {train_loss:.4f} | validation {val_loss:.4f}",
            extra={"flush": True},
        )
        write_json(folder / "loss_history.json", history)
    require(history[-1]["epoch"] == 30, "Final epoch missing")
    probabilities = val_logits.softmax(1).numpy().tolist()
    records = [
        {
            "sample_id": r["sample_id"],
            "true_class_id": int(r["class_id"]),
            "source_file": r["source_file"],
            "event": r["event"],
            "modality": "UAS",
            "fold_id": fold_id,
            "checkpoint_epoch": 30,
            "probabilities": p,
        }
        for r, p in zip(fold["val"], probabilities, strict=True)
    ]
    metrics.validate_records(records, fold["val"])
    checkpoint = folder / "head_epoch30.pt"
    torch.save(
        {
            "head": head.state_dict(),
            "feature_mean": mean,
            "feature_std": std,
            "epoch": 30,
            "seed": 17,
            "train_sample_order_sha256": metrics.sequence_hash([r["sample_id"] for r in fold["train"]]),
        },
        checkpoint,
    )
    write_json(folder / "predictions.json", records)
    result = {
        "fold_id": fold_id,
        "epoch": 30,
        "train_rows": len(train_idx),
        "validation_rows": len(val_idx),
        "head_sha256": sha256(checkpoint),
        "predictions_sha256": sha256(folder / "predictions.json"),
        "loss_history_sha256": sha256(folder / "loss_history.json"),
        "seconds": time.monotonic() - start,
        "trainable_parameters": sum(p.numel() for p in head.parameters()),
        "final_metrics": metrics.metric_summary(records),
        "validation_selected_checkpoint": False,
    }
    write_json(folder / "complete.json", result)
    return records, result


def plot_losses(folder, folds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, fold in zip(axes.flat, folds):
        fid = fold["info"]["fold_id"]
        h = read_json(folder / "folds" / fid / "loss_history.json")
        ax.plot([r["epoch"] for r in h], [r["train_cross_entropy"] for r in h], label="Train")
        ax.plot([r["epoch"] for r in h], [r["validation_cross_entropy"] for r in h], label="Held-out source")
        ax.set(title=fid, xlabel="Epoch", ylabel="Cross entropy")
        ax.legend()
    axes.flat[-1].axis("off")
    fig.suptitle("Frozen encoder / linear head / fixed epoch 30")
    fig.tight_layout()
    fig.savefig(folder / "loss_curves.png", dpi=150)
    plt.close(fig)


def run_candidate(c, model_id, weight_path, progress):
    config = c
    require(model_id in MODELS, "Model outside manual scope")
    registration_check(config)
    environment_check(config, vendor=True)
    configure(config)
    folds, audit = audit_data(config, assets=True)
    folder = OUT / "models" / model_id
    if (folder / "complete.json").exists():
        return verify_candidate(config, model_id, folds)
    require(
        not folder.exists(),
        "A partial experiment exists. Separate authorization is required to repeat it or delete files.",
    )
    encoder = build_encoder(config, model_id, weight_path)
    folder.mkdir(parents=True)
    started = {
        "model_id": model_id,
        "config_sha256": sha256(CONFIG),
        "weight_sha256": config["models"][model_id]["sha256"],
        "started_on": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scope": "one extraction + five fixed heads",
    }
    write_json(folder / "started.json", started)
    progress("STARTED")
    start = time.monotonic()
    try:
        features, extraction_info = extraction(config, model_id, folds, encoder, folder, progress)
        del encoder
        records, results = [], []
        for fold in folds:
            prediction, result = fit_head(
                features, folds[0]["rows"], fold, config, folder / "folds" / fold["info"]["fold_id"], progress
            )
            records.extend(prediction)
            results.append(result)
        metrics.validate_records(records, folds[0]["rows"])
        write_json(folder / "predictions.json", records)
        write_json(folder / "metrics.json", metrics.grouped_metrics(records))
        plot_losses(folder, folds)
        complete = {
            **started,
            "status": "COMPLETED",
            "scientific_decision": "PENDING",
            "heads": results,
            "total_seconds": time.monotonic() - start,
            "extraction": extraction_info,
            "audit": audit,
            "predictions_sha256": sha256(folder / "predictions.json"),
            "metrics_sha256": sha256(folder / "metrics.json"),
            "loss_curves_sha256": sha256(folder / "loss_curves.png"),
            "claim_boundary": config["claim_boundary"],
        }
        write_json(folder / "complete.json", complete)
        progress("COMPLETED", heads=5, epochs=150)
    except BaseException as exc:
        write_json(
            folder / "interrupted.json", {"type": type(exc).__name__, "partial_retry_resume_authorized": False}
        )
        progress("STOPPED_PARTIAL")
        raise
    return verify_candidate(config, model_id, folds)


def verify_candidate(c, model_id, folds=None):
    config = c
    if folds is None:
        folds, _ = audit_data(config, assets=False)
    folder = OUT / "models" / model_id
    done = read_json(folder / "complete.json")
    require(
        done["status"] == "COMPLETED" and done["config_sha256"] == sha256(CONFIG),
        "Incomplete/changed experiment",
    )
    require(done["weight_sha256"] == config["models"][model_id]["sha256"], "Changed pretrained weights")
    require(
        len(done["heads"]) == 5
        and {r["fold_id"] for r in done["heads"]} == {f["info"]["fold_id"] for f in folds},
        "Fold completion changed",
    )
    for name in ("predictions", "metrics", "loss_curves"):
        suffix = ".png" if name == "loss_curves" else ".json"
        require(sha256(folder / (name + suffix)) == done[name + "_sha256"], f"Changed {name}")
    require(
        sha256(folder / "features.npy") == done["extraction"]["feature_file_sha256"], "Feature cache changed"
    )
    require(
        done["extraction"]["sample_order_sha256"]
        == metrics.sequence_hash([r["sample_id"] for r in folds[0]["rows"]]),
        "Feature order changed",
    )
    assembled = []
    for f in folds:
        fid = f["info"]["fold_id"]
        item = next(r for r in done["heads"] if r["fold_id"] == fid)
        require(
            item["epoch"] == 30 and not item["validation_selected_checkpoint"], "Checkpoint selection changed"
        )
        sub = folder / "folds" / fid
        for name in ("head_epoch30.pt", "predictions.json", "loss_history.json"):
            key = {
                "head_epoch30.pt": "head_sha256",
                "predictions.json": "predictions_sha256",
                "loss_history.json": "loss_history_sha256",
            }[name]
            require(sha256(sub / name) == item[key], f"Changed fold artifact {fid}/{name}")
        h = read_json(sub / "loss_history.json")
        require([x["epoch"] for x in h] == list(range(1, 31)), "Loss history incomplete")
        records = read_json(sub / "predictions.json")
        metrics.validate_records(records, f["val"])
        require(
            all(r["fold_id"] == fid and r["checkpoint_epoch"] == 30 for r in records),
            "Unpaired prediction fold",
        )
        assembled.extend(records)
    records = read_json(folder / "predictions.json")
    require(records == assembled, "Pooled predictions differ from folds")
    metrics.validate_records(records, folds[0]["rows"])
    require(
        read_json(folder / "metrics.json") == metrics.grouped_metrics(records), "Metric recomputation differs"
    )
    return done


def screen_comparison(summaries, c):
    config = c
    ranked = sorted(summaries, key=lambda k: (-summaries[k]["pooled"]["macro_f1"], k))
    leader = ranked[0]
    reference = summaries[leader]
    checks = {}
    for model_id, summary in summaries.items():
        cells = []
        require(summary["source_file"].keys() == reference["source_file"].keys(), "Unpaired model sources")
        for source in reference["source_file"]:
            for k in (2, 3):
                a, b = (
                    reference["source_file"][source]["per_class"][k],
                    summary["source_file"][source]["per_class"][k],
                )
                require(a["support"] == b["support"], "Unpaired minority class support")
                if a["support"] >= config["evaluation"]["supported_class_minimum"]:
                    cells.append(
                        {
                            "source_file": source,
                            "class_id": k,
                            "support": a["support"],
                            "delta_recall": b["recall"] - a["recall"],
                        }
                    )
        checks[model_id] = {
            "equal_source_f1_within_0_01": summary["equal_source_macro_f1"]
            >= reference["equal_source_macro_f1"] - 0.01,
            "supported_major_destroyed_recall_within_0_05": all(x["delta_recall"] >= -0.05 for x in cells),
            "cells": cells,
        }
    eligible = [
        k
        for k in ranked
        if checks[k]["equal_source_f1_within_0_01"]
        and checks[k]["supported_major_destroyed_recall_within_0_05"]
    ]
    preferred = sorted(
        eligible,
        key=lambda k: (-summaries[k]["pooled"]["severe_recall"], -summaries[k]["pooled"]["macro_f1"], k),
    )[0]
    severe_leader = sorted(
        ranked, key=lambda k: (-summaries[k]["pooled"]["severe_recall"], -summaries[k]["pooled"]["macro_f1"], k)
    )[0]
    return {
        "macro_f1_ranking": ranked,
        "macro_f1_leader": leader,
        "severe_recall_leader": severe_leader,
        "candidate_for_multiseed_review": preferred,
        "safeguards": checks,
        "scientific_decision": "PENDING",
        "automatic_adoption": False,
        "claim_boundary": config["claim_boundary"],
    }


def comparison_report(c):
    config = c
    summaries, complete = {}, {}
    for model_id in MODELS:
        if (OUT / "models" / model_id / "complete.json").exists():
            complete[model_id] = verify_candidate(config, model_id)
            summaries[model_id] = read_json(OUT / "models" / model_id / "metrics.json")
    lines = [
        "# Comparación de modelos preentrenados",
        "",
        "Resultado fijo: época 30, semilla 17, encoder congelado.",
        "",
        "| Modelo | Macro F1 | F1 ponderado | Precisión equilibrada | Recall grave | Graves omitidos | "
        "Falsas alarmas graves |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    csv_rows = []
    for model_id in sorted(summaries, key=lambda k: (-summaries[k]["pooled"]["macro_f1"], k)):
        s, p = summaries[model_id], summaries[model_id]["pooled"]
        lines.append(
            f"| {config['models'][model_id]['display_name']} | {p['macro_f1']:.4f} | {p['weighted_f1']:.4f} | "
            f"{p['balanced_accuracy']:.4f} | {p['severe_recall']:.4f} | {p['severe_false_negatives']} | "
            f"{p['severe_false_positives']} |"
        )
        csv_rows.append(
            {
                "model_id": model_id,
                **{
                    k: p[k]
                    for k in (
                        "macro_f1",
                        "weighted_f1",
                        "balanced_accuracy",
                        "severe_recall",
                        "severe_false_negatives",
                        "severe_false_positives",
                    )
                },
                "equal_source_macro_f1": s["equal_source_macro_f1"],
                "total_seconds": complete[model_id]["total_seconds"],
            }
        )
    if len(summaries) == 3:
        decision = screen_comparison(summaries, config)
        write_json(OUT / "comparison.json", {"decision": decision, "models": summaries})
        lines += [
            "",
            f"Mejor macro F1: **{config['models'][decision['macro_f1_leader']]['display_name']}**.",
            f"Mejor recall grave: **{config['models'][decision['severe_recall_leader']]['display_name']}**.",
            f"Candidato para revisar y confirmar con más semillas: "
            f"**{config['models'][decision['candidate_for_multiseed_review']]['display_name']}**.",
            "Las salvaguardas por fuente y clases minoritarias están en comparison.json. Decisión científica: PENDING.",
        ]
    else:
        lines += ["", f"Comparación parcial: {len(summaries)}/3 modelos completos. Aún no se elige candidato."]
    for model_id, s in summaries.items():
        lines += [
            "",
            f"## {config['models'][model_id]['display_name']}",
            "",
            "| Evento | n | Macro F1 | Recall grave |",
            "|---|---:|---:|---:|",
        ]
        for event, p in s["event"].items():
            recall = "sin casos" if p["severe_recall"] is None else f"{p['severe_recall']:.4f}"
            lines.append(f"| {event} | {p['n']} | {p['macro_f1']:.4f} | {recall} |")
        lines += [
            "",
            "metrics.json contiene resultados por fuente y modalidad UAV, precisión/recall/F1 de cada "
            "clase, matriz de confusión y calibración (ECE15, Brier y NLL).",
            "loss_curves.png contiene las cinco curvas de train y validación. Ninguna curva cambia la época evaluada.",
        ]
    lines += [
        "",
        "Límites: una semilla; cinco fuentes de tres eventos de desarrollo; clasificación sobre recortes "
        "conocidos. No mide localización ni el máximo ajuste completo. R160 es inferior a las "
        "resoluciones nominales de estos pesos, especialmente LingBot (512). No demuestra superioridad "
        "sobre YOLO/MobileNet con otros protocolos. Laura permanece aislado. El posible solapamiento del "
        "corpus de preentrenamiento no puede certificarse.",
        "",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "comparison_es.md").write_text("\n".join(lines))
    if csv_rows:
        with (OUT / "comparison.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
    return OUT / "comparison_es.md"
