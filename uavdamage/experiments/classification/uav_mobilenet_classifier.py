"""Frozen four-class R160 MobileNet screen. All model outputs stay local/ignored."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torchvision
from torch import nn
from torchvision.models import mobilenet_v3_small

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as split_qa

logger = get_logger(__name__)

CONFIG = ROOT / "configs/uav_mobilenet_v3_small_seed17.json"
OUT = ROOT / "outputs/local_context/uav_mobilenet_v3_small_seed17"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
EXPERIMENT = "UAV-MNV3S-R160-FLIPS-S17"
CLASSES = ("no damage", "minor damage", "major damage", "destroyed")
read_json, sha256, require = split_qa.read_json, split_qa.sha256_file, split_qa.require


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def sequence_hash(values):
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def branch_check():
    require(subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
            == "miguel/uav-preprocessing", "The active branch must be miguel/uav-preprocessing.")


def configure_torch(config):
    torch.set_num_threads(config["training"]["threads"])
    torch.use_deterministic_algorithms(True)
    seed = config["training"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def flip_parameters(profile, sample_id, epoch):
    # Same frozen namespace and RNG as yolov8_uav_advisor_augmentations.
    # Kept independent of Ultralytics imports, settings and automatic downloads.
    payload = (f"{profile['protocol_version']}|{profile['variant_id']}|"
               f"{profile['seed']}|{epoch}|{sample_id}|parameters")
    seed = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:16], "big")
    rng = np.random.default_rng(seed)
    return bool(rng.random() < .5), bool(rng.random() < .5)


def reflect(array, horizontal, vertical):
    if horizontal:
        array = array[:, ::-1]
    if vertical:
        array = array[::-1]
    return np.ascontiguousarray(array)


def normalize_rgb(rgb, config):
    value = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).float().div_(255)
    mean = torch.tensor(config["input"]["mean"])[:, None, None]
    std = torch.tensor(config["input"]["std"])[:, None, None]
    return (value - mean) / std


class CropDataset:
    """Cache uint8 RGB only; preserve all pixels and never augment validation."""
    def __init__(self, manifest, split, arm, config):
        require(split in ("TRAIN", "VALIDATION"), "Unknown split")
        require(arm in ("plain", "flips_hv"), "Unknown arm")
        self.rows = sorted((r for r in split_qa.read_csv(manifest) if r["future_split"] == split),
                           key=lambda r: r["sample_id"])
        self.images = []
        for row in self.rows:
            with Image.open(manifest.parent / row["image_path"]) as image:
                require(image.mode == "RGB" and image.size == (160, 160), "R160 RGB required")
                self.images.append(np.asarray(image).copy())
        self.split, self.arm, self.config, self.epoch = split, arm, config, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row, rgb = self.rows[index], self.images[index]
        if self.split == "TRAIN" and self.arm == "flips_hv":
            rgb = reflect(rgb, *flip_parameters(self.config["profile"], row["sample_id"], self.epoch))
        return normalize_rgb(rgb, self.config), int(row["class_id"])


def batches(dataset, indices, size):
    for start in range(0, len(indices), size):
        ids = indices[start:start + size]
        values = [dataset[i] for i in ids]
        yield torch.stack([v[0] for v in values]), torch.tensor([v[1] for v in values]), ids


def epoch_order(count, seed, epoch):
    return torch.randperm(count, generator=torch.Generator().manual_seed(seed + epoch)).tolist()


def state_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def build_model(config, weight_path=None, *, synthetic=False):
    configure_torch(config)
    model = mobilenet_v3_small(weights=None, dropout=config["training"]["dropout"])
    if synthetic:
        require(weight_path is None, "Synthetic check cannot load scientific weights")
    else:
        require(weight_path is not None and Path(weight_path).is_file(), "Pretrained weights required")
        require(sha256(weight_path).startswith(config["weights"]["sha256_prefix"]), "Weight hash mismatch")
        model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True), strict=True)
    # Reset head RNG separately: both arms have exactly the same four-class head.
    torch.manual_seed(config["training"]["seed"])
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 4)
    return model


def metric_summary(records):
    require(bool(records), "Empty evaluation")
    require(len({r['sample_id'] for r in records}) == len(records), "Duplicate predictions")
    y = np.array([r["true_class_id"] for r in records], dtype=np.int64)
    p = np.array([r["probabilities"] for r in records], dtype=np.float64)
    require(p.shape == (len(y), 4) and np.isfinite(p).all(), "Invalid probability vector")
    require(np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(1), 1, atol=1e-6, rtol=0), "Invalid probabilities")
    require(np.all((y >= 0) & (y < 4)), "Invalid target")
    pred = p.argmax(1)
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    support, predicted, tp = cm.sum(1), cm.sum(0), cm.diagonal()
    divide = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)
    precision, recall = divide(tp, predicted), divide(tp, support)
    f1 = divide(2 * precision * recall, precision + recall)
    severe, alerted = y >= 2, pred >= 2
    stp, sfn, sfp = int((severe & alerted).sum()), int((severe & ~alerted).sum()), int((~severe & alerted).sum())
    confidence, correct = p.max(1), pred == y
    bins, ece = [], 0.
    for i in range(15):
        selected = (confidence >= i / 15) & ((confidence < (i + 1) / 15) if i < 14 else (confidence <= 1))
        n = int(selected.sum())
        acc = float(correct[selected].mean()) if n else None
        conf = float(confidence[selected].mean()) if n else None
        if n:
            ece += n / len(y) * abs(acc - conf)
        bins.append({"lower": i / 15, "upper": (i + 1) / 15, "n": n, "accuracy": acc, "confidence": conf})
    return {"n": len(y), "macro_f1": float(f1.mean()), "weighted_f1": float(np.dot(f1, support) / len(y)),
            "balanced_accuracy": float(recall[support > 0].mean()), "accuracy": float(correct.mean()),
            "confusion_matrix": cm.tolist(), "per_class": [
                {"class_id": i, "class_name": name, "support": int(support[i]), "precision": float(precision[i]),
                 "recall": float(recall[i]), "f1": float(f1[i])} for i, name in enumerate(CLASSES)],
            "severe_recall": stp / (stp + sfn) if stp + sfn else None,
            "severe_precision": stp / (stp + sfp) if stp + sfp else None,
            "severe_false_negatives": sfn, "severe_false_positives": sfp,
            "calibration": {"ece_15": ece, "bins": bins,
                "brier_multiclass_sum": float(((p - np.eye(4)[y]) ** 2).sum(1).mean()),
                "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())}}


def grouped_metrics(records):
    result = {"pooled": metric_summary(records)}
    for field in ("source_file", "event", "modality"):
        result[field] = {key: metric_summary([r for r in records if r[field] == key])
                         for key in sorted({r[field] for r in records})}
    result["equal_source_macro_f1"] = float(np.mean([m["macro_f1"] for m in result["source_file"].values()]))
    return result


def compare_arms(plain, flips):
    require(plain["source_file"].keys() == flips["source_file"].keys(), "Unpaired source population")
    a, b = plain["pooled"], flips["pooled"]
    cells = []
    for source in plain["source_file"]:
        for k in (2, 3):
            old, new = (
                plain["source_file"][source]["per_class"][k],
                flips["source_file"][source]["per_class"][k],
            )
            require(old["support"] == new["support"], "Unpaired class support")
            if old["support"] >= 20:
                cells.append(
                    {
                        "source": source,
                        "class_id": k,
                        "support": old["support"],
                        "delta_recall": new["recall"] - old["recall"],
                    }
                )
    checks = {
        "severe_recall_improves": b["severe_recall"] > a["severe_recall"],
        "severe_misses_do_not_increase": b["severe_false_negatives"] <= a["severe_false_negatives"],
        "equal_source_macro_f1_floor": flips["equal_source_macro_f1"] - plain["equal_source_macro_f1"] >= -0.01,
        "supported_major_destroyed_cells": all(c["delta_recall"] >= -0.05 for c in cells),
    }
    return {
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "supported_cells": cells,
        "scientific_decision": "PENDING",
        "single_seed_only": True,
        "recommendation": "REVIEW_FOR_MULTISEED_CONFIRMATION"
        if all(checks.values())
        else "DO_NOT_ADOPT_FROM_THIS_SCREEN",
    }


def execution_revision_completions(config, registration):
    """Accept only pinned completed runs from the owner-approved timing change.

    Preserve original completion records. A changed training/data/metric setting
    or an unregistered prior completion is never covered by this exception.
    """
    revision = registration.get("execution_revision")
    if revision is None:
        return {}
    paths = {}
    for name in ("prior_config", "prior_registration"):
        path = ROOT / revision[name]
        require(path.resolve().is_relative_to(OUT.resolve()), "Historical provenance outside local output")
        require(sha256(path) == revision[name + "_sha256"], "Historical provenance archive changed")
        paths[name] = path
    old_config, old_registration = read_json(paths["prior_config"]), read_json(paths["prior_registration"])
    require(old_registration["config_sha256"] == revision["prior_config_sha256"], "Historical config binding differs")
    require({k: v for k, v in config.items() if k != "block_budget"}
            == {k: v for k, v in old_config.items() if k != "block_budget"},
            "Only the elapsed-time policy may change for prior-run reuse")
    require(old_config["block_budget"]["maximum_wall_seconds"] == 18000
            and config["block_budget"] == {"maximum_wall_seconds": None, "termination_grace_seconds": 10},
            "Unexpected execution policy revision")
    accepted = revision["accepted_prior_completions"]
    require(set(accepted) <= {r["run_id"] for r in config["runs"]}, "Unknown archived run")
    for item in accepted.values():
        require(item["config_sha256"] == revision["prior_config_sha256"]
                and item["registration_sha256"] == revision["prior_registration_sha256"],
                "Archived completion provenance differs")
    return accepted


def verify_training_provenance(config, run, output, completion):
    registration_path = OUT / "runtime_registration.json"
    if (completion["config_sha256"] == sha256(CONFIG)
            and completion["registration_sha256"] == sha256(registration_path)):
        return
    accepted = execution_revision_completions(config, read_json(registration_path)).get(run["run_id"])
    require(accepted is not None and accepted["config_sha256"] == completion["config_sha256"]
            and accepted["registration_sha256"] == completion["registration_sha256"]
            and accepted["training_complete_sha256"] == sha256(output / "training_complete.json"),
            "Training provenance changed; not an approved completed prior run")


def preflight(config, guard=lambda: None):
    branch_check()
    registration = read_json(OUT / "runtime_registration.json")
    require(sha256(CONFIG) == registration["config_sha256"], "Frozen execution config changed")
    execution_revision_completions(config, registration)
    require(config["experiment_id"] == EXPERIMENT and len(config["runs"]) == 10, "Wrong block")
    for path, digest in registration["source_hashes"].items():
        guard()
        require(sha256(ROOT / path) == digest, f"Frozen source changed: {path}")
    visual_path = OUT / "input_audit.json"
    require(sha256(visual_path) == registration["input_audit_sha256"], "Input audit changed")
    visual = read_json(visual_path)
    require(
        visual["status"] == "PASS"
        and visual["assistant_visual_review"] == "PASS"
        and visual["reflections_checked"] == 12968
        and visual["frozen_flip_decisions_checked"] == 97260,
        "Input/visual audit is incomplete",
    )
    for sheet in visual["visual_contact_sheets"]:
        require(sha256(ROOT / sheet["path"]) == sheet["sha256"], "Representative visual evidence changed")
    current = read_json(STATE)["current_review_gate"]
    require(
        current["candidate"] == EXPERIMENT
        and current["training_authorized"]
        and current["new_inference_authorized"],
        "Current authorization gate does not allow this block",
    )
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pillow": Image.__version__,
    }
    require(env == config["environment"], "Local dependency versions changed; no automatic install")
    weight_path = ROOT / config["weights"]["local_path"]
    if weight_path.exists():
        require(
            sha256(weight_path) == read_json(OUT / "weight_registration.json")["sha256"],
            "Pinned pretrained initialization changed",
        )
    for key in ("reference_config", "reference_preparation"):
        require(sha256(ROOT / config[key]) == config[key + "_sha256"], "Frozen data reference changed")
    old, prep = read_json(ROOT / config["reference_config"]), read_json(ROOT / config["reference_preparation"])
    _, isolation = split_qa.validate_split(old, prep)
    allowed = (ROOT / old["base_r160_manifest"]).parent.resolve()
    assets, checked_images, samples = {}, set(), {}
    for fold in prep["folds"]:
        logger.info(f"Checking classification and split isolation: {fold['fold_id']}", extra={"flush": True})
        manifest = ROOT / fold["materialized_manifest"]
        for row in split_qa.read_csv(manifest):
            guard()
            require("laura" not in (row["event"] + row["source_file"]).lower(), "Final event referenced")
            require(row["label"] == CLASSES[int(row["class_id"])], "Class mapping changed")
            require(float(row["native_polygon_alpha_invalid_fraction"]) <= 0.5, "Alpha exclusion changed")
            for field, key in (
                ("image_path", "image_file_sha256"),
                ("validity_path", "validity_sha256"),
                ("label_path", "label_sha256"),
            ):
                path = (manifest.parent / row[field]).resolve()
                require(path.is_relative_to(allowed), "Input outside approved R160 root")
                if path not in assets:
                    assets[path] = sha256(path)
                require(assets[path] == row[key], f"Input changed: {row['sample_id']}")
            ip = (manifest.parent / row["image_path"]).resolve()
            if ip not in checked_images:
                with Image.open(ip) as image, Image.open(manifest.parent / row["validity_path"]) as mask:
                    require(
                        image.mode == "RGB" and image.size == (160, 160) and mask.size == (160, 160),
                        "Input geometry changed",
                    )
                    rgb, valid = np.array(image), np.array(mask) > 0
                    require(not np.any(rgb[~valid]), "Invalid RGB is not black")
                checked_images.add(ip)
            metadata = tuple(
                row[k] for k in ("class_id", "event", "source_file", "image_file_sha256", "validity_sha256")
            )
            require(samples.setdefault(row["sample_id"], metadata) == metadata, "Cross-fold identity differs")
    require(len(samples) == 3242 and sum(int(v[0]) >= 2 for v in samples.values()) == 757, "Population changed")
    require(shutil.disk_usage(OUT).free >= 3 * 1024**3, "At least 3 GB of free space required")
    result = {
        "status": "PASS",
        "config_sha256": sha256(CONFIG),
        "isolation": isolation,
        "environment": env,
        "unique_files_checked": len(assets),
        "rgb_images_checked": len(checked_images),
        "classes": list(CLASSES),
        "final_event_reads": 0,
        "scientific_runs_started": 0,
    }
    write_json(OUT / "execution_preflight.json", result)
    return prep, result


def validate_records(records, rows):
    expected = {r["sample_id"]: r for r in rows}
    require(
        len(records) == len(expected) and {r["sample_id"] for r in records} == set(expected),
        "Prediction population differs",
    )
    for r in records:
        e = expected[r["sample_id"]]
        require(
            r["true_class_id"] == int(e["class_id"])
            and r["event"] == e["event"]
            and r["source_file"] == e["source_file"]
            and r["modality"] == "UAS",
            "Prediction metadata differs",
        )
    metric_summary(records)


def evaluate(model, dataset, config, guard=lambda: None, *, save_predictions=False):
    model.eval()
    loss_sum, records = 0., []
    with torch.inference_mode():
        for x, y, indices in batches(dataset, list(range(len(dataset))), config["training"]["batch_size"]):
            guard()
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y, reduction="sum")
            require(torch.isfinite(loss).item(), "Nonfinite validation loss")
            loss_sum += loss.item()
            if save_predictions:
                for index, probs in zip(indices, logits.softmax(1).tolist(), strict=True):
                    row = dataset.rows[index]
                    records.append({"sample_id": row["sample_id"], "true_class_id": int(row["class_id"]),
                                    "source_file": row["source_file"], "event": row["event"],
                                    "modality": "UAS", "probabilities": probs})
    return loss_sum / len(dataset), records


def train(config, run, fold, guard):
    start = time.monotonic()
    output = OUT / "runs" / run["run_id"]
    output.mkdir(parents=True, exist_ok=False)
    manifest = ROOT / fold["materialized_manifest"]
    training = CropDataset(manifest, "TRAIN", run["arm"], config)
    validation = CropDataset(manifest, "VALIDATION", run["arm"], config)
    model = build_model(config, ROOT / config["weights"]["local_path"])
    initial_hash = state_hash(model)
    recipe = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=recipe["learning_rate"],
        betas=tuple(recipe["betas"]),
        eps=recipe["epsilon"],
        weight_decay=recipe["weight_decay"],
        foreach=False,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=recipe["epochs"], eta_min=recipe["eta_min"]
    )
    history, checkpoint_hashes = [], {}
    for epoch in range(recipe["epochs"]):
        guard()
        ep_start = time.monotonic()
        model.train()
        training.epoch = epoch
        order = epoch_order(len(training), recipe["seed"], epoch)
        total_loss, steps = 0.0, 0
        lr = optimizer.param_groups[0]["lr"]
        for x, y, indices in batches(training, order, recipe["batch_size"]):
            guard()
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x), y)
            require(torch.isfinite(loss).item(), "Nonfinite training loss")
            loss.backward()
            require(
                all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()),
                "Nonfinite gradient",
            )
            optimizer.step()
            total_loss += loss.item() * len(indices)
            steps += 1
        val_loss, _ = evaluate(model, validation, config, guard)
        scheduler.step()
        name = f"epoch_{epoch + 1:02d}.pt"
        temporary = output / (name + ".tmp")
        torch.save(model.state_dict(), temporary)
        temporary.replace(output / name)
        checkpoint_hashes[name] = sha256(output / name)
        history.append(
            {
                "epoch": epoch + 1,
                "training_loss": total_loss / len(training),
                "validation_loss": val_loss,
                "learning_rate": lr,
                "optimizer_steps": steps,
                "presentations": len(order),
                "sample_order_sha256": sequence_hash(training.rows[i]["sample_id"] for i in order),
                "wall_seconds": time.monotonic() - ep_start,
            }
        )
        write_json(output / "learning_curves.json", history)
        logger.info(
            f"{run['run_id']} | epoch {epoch + 1}/30 | training loss {history[-1]['training_loss']:.4f}"
            f" | validation {val_loss:.4f}",
            extra={"flush": True},
        )
    completion = {
        "status": "PASS",
        "run": run,
        "config_sha256": sha256(CONFIG),
        "registration_sha256": sha256(OUT / "runtime_registration.json"),
        "pretrained_sha256": sha256(ROOT / config["weights"]["local_path"]),
        "initial_state_sha256": initial_hash,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "checkpoint_hashes": checkpoint_hashes,
        "curves_sha256": sha256(output / "learning_curves.json"),
        "epochs_completed": len(history),
        "total_optimizer_steps": sum(r["optimizer_steps"] for r in history),
        "total_presentations": sum(r["presentations"] for r in history),
        "wall_seconds": time.monotonic() - start,
        "process_peak_rss_bytes": _platform.peak_rss_bytes(),
    }
    write_json(output / "training_complete.json", completion)
    return completion


def verify_training(config, run, fold):
    output = OUT / "runs" / run["run_id"]
    done = read_json(output / "training_complete.json")
    require(
        done["status"] == "PASS" and done["run"] == run and done["epochs_completed"] == 30,
        "Training incomplete",
    )
    verify_training_provenance(config, run, output, done)
    require(
        done["pretrained_sha256"] == sha256(ROOT / config["weights"]["local_path"]),
        "Initialization file changed",
    )
    require(done["curves_sha256"] == sha256(output / "learning_curves.json"), "Loss trace changed")
    require(
        set(done["checkpoint_hashes"]) == {f"epoch_{i:02d}.pt" for i in range(1, 31)},
        "Missing epoch checkpoint",
    )
    for name, digest in done["checkpoint_hashes"].items():
        require(sha256(output / name) == digest, "Checkpoint changed")
    rows = sorted(
        (r for r in split_qa.read_csv(ROOT / fold["materialized_manifest"]) if r["future_split"] == "TRAIN"),
        key=lambda r: r["sample_id"],
    )
    curves = read_json(output / "learning_curves.json")
    require(len(curves) == 30, "Loss trace incomplete")
    for epoch, curve in enumerate(curves):
        require(
            curve["epoch"] == epoch + 1
            and curve["presentations"] == len(rows)
            and curve["optimizer_steps"] == math.ceil(len(rows) / 16),
            "Training workload changed",
        )
        require(
            curve["sample_order_sha256"]
            == sequence_hash(rows[i]["sample_id"] for i in epoch_order(len(rows), 17, epoch)),
            "Sample order differs",
        )
        require(
            all(math.isfinite(curve[k]) and curve[k] >= 0 for k in ("training_loss", "validation_loss")),
            "Invalid loss trace",
        )
    return done


def fixed_evaluation(config, run, fold, guard):
    output = OUT / "runs" / run["run_id"]
    completion = verify_training(config, run, fold)
    rows = [r for r in split_qa.read_csv(ROOT / fold["materialized_manifest"]) if r["future_split"] == "VALIDATION"]
    done_path = output / "evaluation_complete.json"
    if done_path.exists():
        done = read_json(done_path)
        require(done["training_sha256"] == sha256(output / "training_complete.json"), "Evaluation training changed")
        require(done["predictions_sha256"] == sha256(output / "predictions.json"), "Predictions changed")
        records = read_json(output / "predictions.json")
        validate_records(records, rows)
        require(done["metrics"] == grouped_metrics(records), "Stored evaluation metrics differ")
        return done
    dataset = CropDataset(ROOT / fold["materialized_manifest"], "VALIDATION", run["arm"], config)
    model = build_model(config, ROOT / config["weights"]["local_path"])
    require(state_hash(model) == completion["initial_state_sha256"], "Recreated initialization differs")
    model.load_state_dict(torch.load(output / "epoch_30.pt", map_location="cpu", weights_only=True))
    start = time.monotonic()
    loss, records = evaluate(model, dataset, config, guard, save_predictions=True)
    elapsed = time.monotonic() - start
    validate_records(records, rows)
    write_json(output / "predictions.json", records)
    done = {"status": "PASS", "training_sha256": sha256(output / "training_complete.json"),
            "predictions_sha256": sha256(output / "predictions.json"), "metrics": grouped_metrics(records),
            "validation_loss": loss, "evaluation_seconds": elapsed,
            "batch16_pipeline_ms_per_crop": 1000 * elapsed / len(records),
            "latency_scope": "CPU batch16 including tensor normalization and probabilities; not single-image latency"}
    write_json(done_path, done)
    return done


def update_progress(status, progress, error=None):
    value = {
        "experiment_id": EXPERIMENT,
        "status": status,
        "runs": progress,
        "error": error,
        "scientific_decision": "PENDING",
        "automatic_next_candidate": False,
        "completed_trainings": sum(r.get("trained", False) for r in progress.values()),
        "completed_evaluations": sum(r.get("evaluated", False) for r in progress.values()),
    }
    write_json(OUT / "block_status.json", value)
    # Update local handoff only when this remains the active candidate.
    state = read_json(STATE)
    if state.get("current_candidate", {}).get("candidate_id") == EXPERIMENT:
        state["status"] = "MOBILENET_CLASSIFICATION_FIRST_BLOCK_" + status
        state["mobilenet_v3_small_seed17_execution"] = value
        state["current_candidate"]["status"] = status
        state["current_candidate"]["authorization_consumed"] = status == "COMPLETED"
        state["current_review_gate"]["status"] = status
        state["current_review_gate"]["required_action"] = (
            "REVIEW_FIRST_CLASSIFICATION_BLOCK; SEPARATE_AUTHORIZATION_FOR_ANOTHER_MODEL_OR_SEED"
            if status == "COMPLETED"
            else "MANUAL_EXECUTION_WITHIN_FIXED_TEN_RUN_BLOCK; NEVER_RETRY_PARTIAL_TRAINING"
        )
        write_json(STATE, state)
        note = (
            "<!-- MNV3S-LIVE-START -->\n"
            f"Current MobileNet classification block: **{status}**. "
            f"Completed training/evaluation: {value['completed_trainings']}/10 and "
            f"{value['completed_evaluations']}/10. "
            "See `uav_mobilenet_v3_small_seed17/block_status.json` and `estado_es.md`. "
            "Only the fixed ten-run seed17 block is authorized; no automatic next model/seed.\n"
            "<!-- MNV3S-LIVE-END -->"
        )
        for filename in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
            path = STATE.parent / filename
            if path.exists():
                text = path.read_text()
                start, end = text.find("<!-- MNV3S-LIVE-START -->"), text.find("<!-- MNV3S-LIVE-END -->")
                if 0 <= start < end:
                    text = text[:start] + note + text[end + len("<!-- MNV3S-LIVE-END -->") :]
                    path.write_text(text)
    lines = [
        "# Estado del bloque MobileNetV3 Small",
        "",
        f"Estado: {status}.",
        f"Entrenamientos terminados: {value['completed_trainings']}/10.",
        f"Evaluaciones terminadas: {value['completed_evaluations']}/10.",
        "",
        "No se inicia otro modelo ni otra semilla.",
    ]
    if error:
        lines += ["", str(error)]
    (OUT / "estado_es.md").write_text("\n".join(lines) + "\n")


def report(config, prep, guard=lambda: None):
    records_by_arm, metrics, provenance = {"plain": [], "flips_hv": []}, {}, []
    folds = {f["fold_id"]: f for f in prep["folds"]}
    initial_by_fold = {}
    for run in config["runs"]:
        guard()
        done = fixed_evaluation(config, run, folds[run["fold_id"]], guard)
        training = read_json(OUT / "runs" / run["run_id"] / "training_complete.json")
        key = run["fold_id"]
        require(
            initial_by_fold.setdefault(key, training["initial_state_sha256"])
            == training["initial_state_sha256"],
            "Paired initialization differs",
        )
        records_by_arm[run["arm"]].extend(read_json(OUT / "runs" / run["run_id"] / "predictions.json"))
        provenance.append(
            {
                "run_id": run["run_id"],
                "training_seconds": training["wall_seconds"],
                "process_peak_rss_bytes": training["process_peak_rss_bytes"],
                "batch16_pipeline_ms_per_crop": done["batch16_pipeline_ms_per_crop"],
            }
        )
    for arm, records in records_by_arm.items():
        require(len(records) == 3242, "Incomplete out-of-fold population")
        metrics[arm] = grouped_metrics(records)
    plain_ids = {
        r["sample_id"]: (r["true_class_id"], r["source_file"], r["event"]) for r in records_by_arm["plain"]
    }
    require(
        plain_ids
        == {
            r["sample_id"]: (r["true_class_id"], r["source_file"], r["event"])
            for r in records_by_arm["flips_hv"]
        },
        "Unpaired arms",
    )
    comparison = compare_arms(metrics["plain"], metrics["flips_hv"])
    result = {
        "status": "PASS",
        "task": config["task"],
        "metrics": metrics,
        "comparison": comparison,
        "compute": provenance,
        "scientific_decision": "PENDING",
        "final_event_reads": 0,
    }
    write_json(OUT / "summary.json", result)
    os.environ.setdefault("MPLCONFIGDIR", str(OUT / "matplotlib_cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, 2, figsize=(11, 15), sharex=True)
    for run, ax in zip(config["runs"], axes.flat, strict=True):
        curves = read_json(OUT / "runs" / run["run_id"] / "learning_curves.json")
        ax.plot(range(1, 31), [r["training_loss"] for r in curves], label="TRAIN")
        ax.plot(range(1, 31), [r["validation_loss"] for r in curves], label="VALIDATION")
        ax.set_title(run["run_id"], fontsize=8)
        ax.set_ylabel("Cross entropy")
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "loss_curves.png", dpi=130)
    plt.close(fig)
    lines = [
        "# MobileNetV3 Small: clasificación de daño por edificio",
        "",
        "COMPLETADO: diez entrenamientos y diez evaluaciones; 30 épocas, seed17.",
        "",
        "| Variante | Macro F1 | F1 ponderado | Balanced accuracy | Recall grave | Graves omitidos | "
        "Falsas alertas graves | F1 por fuente |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("plain", "flips_hv"):
        m = metrics[arm]["pooled"]
        lines.append(
            f"| {arm} | {m['macro_f1']:.5f} | {m['weighted_f1']:.5f} | {m['balanced_accuracy']:.5f} | "
            f"{m['severe_recall']:.5f} | {m['severe_false_negatives']} | {m['severe_false_positives']} | "
            f"{metrics[arm]['equal_source_macro_f1']:.5f} |"
        )
    lines += [
        "",
        f"Criterios preventivos superados: {sum(comparison['checks'].values())}/4.",
        "Decisión: PENDING. Una semilla no confirma una mejora general.",
        "",
        "Las métricas por categoría, matriz de confusión, calibración y resultados por fuente/evento/UAS "
        "están en summary.json.",
        "Las curvas de pérdida están en loss_curves.png; se usa la época 30 aunque otra época parezca mejor.",
        "No se exige que la pérdida de validación llegue a cero. Revisar sobreajuste y clases minoritarias.",
        "",
        "Esto evalúa categorías en recortes de edificios ya disponibles; no mide detección ni contornos.",
        "Las cinco fuentes son de desarrollo; tres proceden de Ian. Laura permanece aislado.",
        "Los resultados YOLO anteriores tienen otra evaluación y no forman una clasificación común con este modelo.",
        "",
        "No se iniciarán otros modelos, augmentaciones ni semillas.",
    ]
    (OUT / "resultado_es.md").write_text("\n".join(lines) + "\n")
    return result
