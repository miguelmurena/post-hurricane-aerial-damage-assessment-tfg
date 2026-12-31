"""Full image-level classifier fine-tuning on shared, frozen YOLO proposals."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import math
import shutil
import time

import numpy as np
from PIL import Image
import torch
from torch import nn

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.hybrid import uav_hybrid_single as hybrid
from uavdamage.experiments.classification import uav_mobilenet_classifier as classifier

logger = get_logger(__name__)

ROOT = hybrid.ROOT
CONFIG = ROOT / "configs/uav_hybrid_finetune_seed17.json"
OUT = ROOT / "outputs/local_context/uav_hybrid_finetune_seed17"
STATE = hybrid.STATE
EXPERIMENT = "UAV-HYBRID-FINETUNE-R160-S17"
MODELS = ("mobilenet", "dinov3")
read_json, write_json, require, sha256 = hybrid.read_json, hybrid.write_json, hybrid.require, hybrid.sha256


def load_config():
    experiment_config = read_json(CONFIG)
    t = experiment_config["training"]
    require(
        experiment_config["experiment_id"] == EXPERIMENT and tuple(experiment_config["models"]) == MODELS,
        "Wrong fine-tuning experiment",
    )
    require(t["full_fine_tuning"] and not t["frozen_encoders"], "All classifier layers must be trainable")
    require(t["seed"] == 17 and t["epochs"] == t["checkpoint_epoch"] == 30, "Fixed seed17/epoch30 required")
    require(t["learning_rate"] == .0003 and t["eta_min"] == .000003 and t["batch_size"] == 16,
            "Historical full-training budget changed")
    require(
        experiment_config["input"]["size"] == 160 and experiment_config["input"]["augmentation"] == "none",
        "Registered plain R160 required",
    )
    require(
        experiment_config["evaluation"]["confidence_threshold"]
        == experiment_config["evaluation"]["instance_match_mask_iou"]
        == 0.5,
        "Fixed localization thresholds required",
    )
    require(
        not experiment_config["authorization"]["assistant_scientific_execution"]
        and not experiment_config["authorization"]["final_event"],
        "Manual/local-only scope required",
    )
    require(
        sha256(ROOT / experiment_config["frozen_reference_config"])
        == experiment_config["frozen_reference_config_sha256"],
        "Frozen reference changed",
    )
    require(
        sha256(ROOT / experiment_config["historical_full_training_config"])
        == experiment_config["historical_full_training_config_sha256"],
        "Historical full-training recipe changed",
    )
    historical = read_json(ROOT / experiment_config["historical_full_training_config"])["training"]
    for key in ("seed", "epochs", "checkpoint_epoch", "batch_size", "device", "threads", "optimizer",
                "learning_rate", "weight_decay", "betas", "epsilon", "eta_min", "label_smoothing",
                "class_weights", "drop_last", "amp"):
        require(t[key] == historical[key], f"Historical full-training setting changed: {key}")
    base = hybrid.load_config()
    for k in ("reference_config", "reference_config_sha256", "reference_preparation", "reference_preparation_sha256",
              "classes", "yolo_reference"):
        experiment_config[k] = base[k]
    return experiment_config


def data(c, *, assets=True):
    config = c
    folds, targets, audit, pins = hybrid.common.data_and_targets(config, assets=assets)
    names = [f["fold_id"] for f in config["folds"]]
    selected = [f for f in folds if f["info"]["fold_id"] in names]
    require([f["info"]["fold_id"] for f in selected] == names, "Unknown/reordered source folds")
    require(len(names) in (1, 5) and len(set(names)) == len(names), "Only the prepared source scope allowed")
    for f, spec in zip(selected, config["folds"], strict=True):
        require(
            len(f["train"]) == spec["train_crops"] and len(f["val"]) == spec["validation_crops"],
            "Population changed",
        )
        require(f["info"]["held_out_source"] == spec["held_out_source"], "Source holdout changed")
    return selected, targets, audit, pins


def fold_config(c, fold):
    config = c
    result = deepcopy(config)
    spec = next(v for v in config["folds"] if v["fold_id"] == fold["info"]["fold_id"])
    result["segmenter"] = {**result["segmenter"], "checkpoint": spec["checkpoint"],
                            "checkpoint_sha256": spec["checkpoint_sha256"]}
    return result


def cache_root(c, fold):
    config = c
    spec = next(v for v in config["folds"] if v["fold_id"] == fold["info"]["fold_id"])
    return ROOT / spec["reuse_cache"] if spec.get("reuse_cache") else OUT / "folds" / spec["fold_id"]


@contextmanager
def cache_context(c, fold):
    """Reuse tested mask/crop/metric code without editing historical modules."""
    config = c
    old = hybrid.OUT, hybrid.CONFIG
    spec = next(v for v in config["folds"] if v["fold_id"] == fold["info"]["fold_id"])
    hybrid.OUT = cache_root(config, fold)
    hybrid.CONFIG = ROOT / config["frozen_reference_config"] if spec.get("reuse_cache") else CONFIG
    try:
        yield fold_config(config, fold)
    finally:
        hybrid.OUT, hybrid.CONFIG = old


def verify_cache(c, fold, targets):
    config = c
    with cache_context(config, fold) as fc:
        return hybrid.verify_segmentation(fc, fold, targets)


def space_check(c, model_id=None, runs=1):
    # One final complete model per fold, not thirty complete encoder copies.
    config = c
    bytes_needed = config["storage"]["reserve_bytes"]
    if model_id:
        bytes_needed += runs * 2 * config["models"][model_id]["size_bytes"]
    require(shutil.disk_usage(ROOT).free >= bytes_needed,
            f"Insufficient space. At least {bytes_needed / 2**30:.2f} GB free required. Keep the results.")


def prepare(c):
    config = c
    classifier.branch_check()
    require(not (OUT / "registration.json").exists(), "Preparation already exists; do not replace it")
    base = hybrid.load_config()
    old = hybrid.registration_check(base)
    folds, targets, audit, pins = data(config)
    all_folds, _, _, _ = hybrid.common.data_and_targets(config, assets=False)
    historical, reference_pins = hybrid.common.historical_yolo(base, all_folds, verify_checkpoints=True)
    sources = dict(old["sources"])
    for name in (
        CONFIG.relative_to(ROOT).as_posix(),
        "uavdamage/experiments/hybrid/uav_hybrid_finetune.py",
        "uavdamage/experiments/hybrid/run_uav_hybrid_finetune.py",
        "scripts/run_uav_hybrid_finetune.sh",
        "uavdamage/experiments/classification/uav_mobilenet_classifier.py",
        "tests/test_uav_hybrid_finetune.py",
        config["historical_full_training_config"],
    ):
        sources[name] = sha256(ROOT / name)
    pins.update(old["input_reference_pins"])
    pins.update(reference_pins)
    OUT.mkdir(parents=True, exist_ok=True)
    population = []
    for f in folds:
        fid = f["info"]["fold_id"]
        spec = next(v for v in config["folds"] if v["fold_id"] == fid)
        require(
            sha256(ROOT / spec["checkpoint"]) == spec["checkpoint_sha256"], "Historical fold checkpoint changed"
        )
        sources[spec["checkpoint"]] = spec["checkpoint_sha256"]
        folder = OUT / "folds" / fid
        records = [v for v in historical if v["source_file"] == spec["held_out_source"]]
        hybrid.common.validate_records(records, f["val"])
        write_json(folder / "reference_predictions.json", records)
        write_json(folder / "reference_metrics.json", hybrid.common.grouped_metrics(records, config))
        reps = [
            next(v["sample_id"] for v in f["val"] if int(v["class_id"]) == k)
            for k in range(4)
            if any(int(v["class_id"]) == k for v in f["val"])
        ]
        write_json(folder / "registration.json", {"representatives": reps})
        for p in [
            f["manifest"],
            folder / "reference_predictions.json",
            folder / "reference_metrics.json",
            folder / "registration.json",
        ]:
            pins[p.relative_to(ROOT).as_posix()] = sha256(p)
        for row in f["rows"]:
            for kind in ("image", "validity", "label"):
                p = f["manifest"].parent / row[f"{kind}_path"]
                pins[p.relative_to(ROOT).as_posix()] = sha256(p)
        if spec.get("reuse_cache"):
            verify_cache(config, f, targets)
            p = cache_root(config, f) / "segmentation/complete.json"
            pins[p.relative_to(ROOT).as_posix()] = sha256(p)
        population.append(
            {
                "fold_id": fid,
                "train": len(f["train"]),
                "validation": len(f["val"]),
                "reused_cache": bool(spec.get("reuse_cache")),
            }
        )
    audit.update(
        population=population,
        full_classifier_fine_tuning=True,
        scientific_trainings=0,
        scientific_model_forwards=0,
        new_yolo_trainings=0,
        final_event_asset_reads=0,
        classifier_trainings=2 * len(folds),
        epochs=60 * len(folds),
        checkpoint_retention="Full final epoch30 only; all epoch losses/orders/gradient/state hashes retained",
        disk_free_bytes=shutil.disk_usage(ROOT).free,
    )
    write_json(OUT / "preparation_audit.json", audit)
    write_json(
        OUT / "registration.json",
        {
            "status": "PREPARED",
            "config_sha256": sha256(CONFIG),
            "sources": sources,
            "input_reference_pins": pins,
            "folds": population,
        },
    )
    logger.info(
        f"READY: {len(folds)} sources, {2 * len(folds)} full 30-epoch training runs. No training or inference "
        f"during setup."
    )
    return audit


def registration_check(c):
    config = c
    classifier.branch_check()
    hybrid.environment_check(config)
    r = read_json(OUT / "registration.json")
    require(r["status"] == "PREPARED" and r["config_sha256"] == sha256(CONFIG), "Preparation changed")
    for name, digest in {**r["sources"], **r["input_reference_pins"]}.items():
        require(sha256(ROOT / name) == digest, f"Prepared file changed: {name}")
    return r


def segment(c, folds, targets, update):
    config = c
    for f in folds:
        fid = f["info"]["fold_id"]
        if (cache_root(config, f) / "segmentation/complete.json").exists():
            verify_cache(config, f, targets)
            logger.info(f"{fid}: completed masks verified. YOLO will not repeat.", extra={"flush": True})
            continue
        with cache_context(config, f) as fc:
            hybrid.segment(
                fc, f, targets, lambda action, status: update("segment", "RUNNING", fold=fid, substatus=status)
            )
    write_json(
        OUT / "segmentation_complete.json",
        {
            "config_sha256": sha256(CONFIG),
            "folds": {
                f["info"]["fold_id"]: sha256(cache_root(config, f) / "segmentation/complete.json") for f in folds
            },
        },
    )


def verify_all_caches(c, folds, targets):
    config = c
    receipt = read_json(OUT / "segmentation_complete.json")
    require(receipt["config_sha256"] == sha256(CONFIG), "Shared segmentation receipt config changed")
    expected = {f["info"]["fold_id"]:sha256(cache_root(config,f) / "segmentation/complete.json") for f in folds}
    require(receipt["folds"] == expected, "Shared segmentation receipt/fold coverage changed")
    for fold in folds:
        verify_cache(config, fold, targets)


def build_model(c, model_id, *, synthetic=False):
    config = c
    hybrid.shared.metrics.configure_torch(config)
    if model_id == "mobilenet":
        mc = {
            "training": {**config["training"], "dropout": 0.2},
            "weights": {"sha256_prefix": config["models"][model_id]["sha256"][:8]},
        }
        model = classifier.build_model(
            mc, None if synthetic else ROOT / config["models"][model_id]["local_weight"], synthetic=synthetic
        )
    else:
        hybrid.vendor_path(config)
        import timm

        spec = config["models"][model_id]
        encoder = timm.create_model(
            spec["timm_name"], pretrained=False, num_classes=0, global_pool="avg", img_size=160
        )
        if not synthetic:
            from safetensors.torch import load_file

            encoder.load_state_dict(load_file(str(ROOT / spec["local_weight"]), device="cpu"), strict=True)
        torch.manual_seed(config["training"]["seed"])
        model = nn.Sequential(encoder, nn.Linear(spec["num_features"], 4))
    model.requires_grad_(True)
    return model.train()


def backbone(model, model_id):
    return model.features if model_id == "mobilenet" else model[0]


class ProposalDataset:
    """Image pixels are recomputed each visit; there is no feature cache."""

    def __init__(self, c, fold, split, associations):
        config = c
        self.c, self.fold, self.split = config, fold, split
        self.folder = cache_root(config, fold) / "segmentation"
        self.rows = {v["sample_id"]: v for v in fold["rows"]}
        self.items = []
        for row in fold["rows"]:
            if row["future_split"] != split:
                continue
            sid = row["sample_id"]
            indices = (
                ([associations[sid]] if associations[sid] is not None else [])
                if split == "TRAIN"
                else range(len(hybrid.read_instances(self.folder, sid)))
            )
            self.items.extend({"sample_id": sid, "proposal_index": i, "split": split} for i in indices)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        row = self.rows[item["sample_id"]]
        instances = hybrid.read_instances(self.folder, item["sample_id"])
        with Image.open(self.fold["manifest"].parent / row["image_path"]) as image:
            rgb = np.asarray(image).copy()
        with Image.open(self.fold["manifest"].parent / row["validity_path"]) as image:
            valid = np.asarray(image) > 0
        crop, _ = hybrid.predicted_crop(rgb, valid, instances[item["proposal_index"]]["mask"])
        return hybrid.shared.metrics.normalize_rgb(crop, self.c), int(row["class_id"])


def batches(dataset, order, size):
    for start in range(0, len(order), size):
        ids = order[start:start + size]
        values = [dataset[i] for i in ids]
        yield torch.stack([v[0] for v in values]), torch.tensor([v[1] for v in values], dtype=torch.long), ids


def predict(model, dataset, c):
    config = c
    model.eval()
    values = []
    with torch.inference_mode():
        for x, _, _ in batches(dataset, list(range(len(dataset))), config["training"]["batch_size"]):
            values.append(model(x).softmax(1).numpy())
    return np.concatenate(values).astype(np.float32) if values else np.zeros((0, 4), np.float32)


def train_epochs(c, model, model_id, train, validation, folder, evaluate, guard):
    config = c
    t = config["training"]
    require(all(p.requires_grad for p in model.parameters()), "Classifier contains frozen parameters")
    initial_backbone = classifier.state_hash(backbone(model, model_id))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t["learning_rate"],
        weight_decay=t["weight_decay"],
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["epochs"], eta_min=t["eta_min"])
    history, first_gradient = [], None
    for epoch in range(t["epochs"]):
        guard()
        started = time.perf_counter()
        model.train()
        order = classifier.epoch_order(len(train), t["seed"], epoch)
        total, steps = 0.0, 0
        for x, y, ids in batches(train, order, t["batch_size"]):
            guard()
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x), y)
            require(torch.isfinite(loss).item(), "Nonfinite training loss")
            loss.backward()
            require(
                all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()),
                "Nonfinite gradient",
            )
            if first_gradient is None:
                first_gradient = sum(
                    p.grad is not None and bool(p.grad.detach().abs().max().item() > 0)
                    for p in backbone(model, model_id).parameters()
                )
                require(first_gradient > 0, "Backbone received no gradients; this is not full fine-tuning")
            optimizer.step()
            total += loss.item() * len(ids)
            steps += 1
        probabilities = predict(model, validation, config)
        val_loss = evaluate(probabilities)
        state_digest = classifier.state_hash(model)
        history.append(
            {
                "epoch": epoch + 1,
                "training_loss": total / len(train),
                "validation_loss_on_detected": val_loss,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "optimizer_steps": steps,
                "presentations": len(order),
                "sample_order_sha256": classifier.sequence_hash(train.items[i]["sample_id"] for i in order),
                "model_state_sha256": state_digest,
                "wall_seconds": time.perf_counter() - started,
            }
        )
        write_json(folder / "loss_history.json", history)
        scheduler.step()
        logger.info(
            f"{model_id}: epoch {epoch + 1}/{t['epochs']}, full network, TRAIN {total / len(train):.5f}; "
            f"VALIDATION {val_loss}",
            extra={"flush": True},
        )
    final_backbone = classifier.state_hash(backbone(model, model_id))
    require(final_backbone != initial_backbone, "Backbone did not change")
    space_check(config, model_id)
    temp = folder / "epoch30.pt.tmp"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "epoch": t["epochs"],
            "seed": t["seed"],
            "config_sha256": sha256(CONFIG),
        },
        temp,
    )
    temp.replace(folder / "epoch30.pt")
    return probabilities, {
        "initial_backbone_state_sha256": initial_backbone,
        "final_backbone_state_sha256": final_backbone,
        "backbone_changed": True,
        "backbone_parameters_with_nonzero_first_gradient": first_gradient,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "total_optimizer_steps": sum(v["optimizer_steps"] for v in history),
        "total_presentations": sum(v["presentations"] for v in history),
    }


def run_fold(c, model_id, fold, targets, guard):
    config = c
    fid = fold["info"]["fold_id"]
    folder = OUT / "models" / model_id / fid
    require(not folder.exists(), "Partial/completed fold; do not overwrite or resume")
    associations = verify_cache(config, fold, targets)
    train, validation = (ProposalDataset(config, fold, split, associations) for split in ("TRAIN", "VALIDATION"))
    require(
        len(train) > 0 and {int(train.rows[v["sample_id"]]["class_id"]) for v in train.items} == {0, 1, 2, 3},
        "TRAIN lost a class",
    )
    folder.mkdir(parents=True)
    write_json(folder / "training_items.json", train.items)
    write_json(folder / "validation_items.json", validation.items)
    started = time.perf_counter()
    model = build_model(config, model_id)

    def evaluate(values):
        with cache_context(config, fold) as fc:
            _, conditional = hybrid.records_from_probabilities(fc, fold, targets, validation.items, values)
        return (
            float(np.mean([-math.log(max(v["probabilities"][v["true_class_id"]], 1e-30)) for v in conditional]))
            if conditional
            else None
        )

    probabilities, evidence = train_epochs(config, model, model_id, train, validation, folder, evaluate, guard)
    np.save(folder / "probabilities.npy", probabilities, allow_pickle=False)
    with cache_context(config, fold) as fc:
        records, conditional = hybrid.records_from_probabilities(
            fc, fold, targets, validation.items, probabilities
        )
        metrics = hybrid.score(fc, records, conditional)
    write_json(folder / "predictions.json", records)
    write_json(folder / "metrics.json", metrics)
    write_json(folder / "training_evidence.json", evidence)
    reps = read_json(OUT / "folds" / fid / "registration.json")["representatives"]
    values = {
        (v["sample_id"], v["proposal_index"]): p for v, p in zip(validation.items, probabilities, strict=True)
    }
    for row in fold["val"]:
        sid = row["sample_id"]
        if sid in reps:
            instances = hybrid.read_instances(cache_root(config, fold) / "segmentation", sid)
            predicted = [{**v, "class_id": int(values[sid, i].argmax())} for i, v in enumerate(instances)]
            _, target, _ = hybrid.common.load_supervision(row, fold["manifest"], targets[sid])
            hybrid.common.save_visual(
                row, fold["manifest"], target, predicted, folder / "visuals" / f"{sid}.png"
            )
    plot_losses(folder)
    write_json(
        folder / "runtime.json",
        {
            "seconds": time.perf_counter() - started,
            "new_full_classifier_trainings": 1,
            "epochs": 30,
            "train_items": len(train),
            "validation_cases": len(fold["val"]),
            "validation_proposals": len(validation),
            "process_peak_rss_bytes": _platform.peak_rss_bytes(),
        },
    )
    write_json(
        folder / "complete.json",
        {
            "config_sha256": sha256(CONFIG),
            "artifacts": hybrid.artifacts(folder),
            "fold_id": fid,
            "epochs": 30,
            "seed": 17,
            "full_fine_tuning": True,
            "segmentation_receipt_sha256": sha256(cache_root(config, fold) / "segmentation/complete.json"),
        },
    )
    del model
    verify_fold(config, model_id, fold, targets)


def verify_fold(c, model_id, fold, targets):
    config = c
    folder = OUT / "models" / model_id / fold["info"]["fold_id"]
    done = read_json(folder / "complete.json")
    require(
        done["config_sha256"] == sha256(CONFIG) and done["artifacts"] == hybrid.artifacts(folder),
        "Completed classifier altered",
    )
    require(done["full_fine_tuning"] and done["epochs"] == 30 and done["seed"] == 17, "Wrong classifier budget")
    require(
        done["segmentation_receipt_sha256"] == sha256(cache_root(config, fold) / "segmentation/complete.json"),
        "Unpaired segmentation",
    )
    associations = read_json(cache_root(config, fold) / "segmentation/training_associations.json")
    train, validation = (ProposalDataset(config, fold, split, associations) for split in ("TRAIN", "VALIDATION"))
    require(
        read_json(folder / "training_items.json") == train.items
        and read_json(folder / "validation_items.json") == validation.items,
        "Classifier population changed",
    )
    history = read_json(folder / "loss_history.json")
    expected_steps = math.ceil(len(train) / config["training"]["batch_size"])
    require([v["epoch"] for v in history] == list(range(1, 31)), "Missing/reselected epochs")
    for i, v in enumerate(history):
        require(
            v["presentations"] == len(train) and v["optimizer_steps"] == expected_steps,
            "Training budget changed",
        )
        order = classifier.epoch_order(len(train), 17, i)
        require(
            v["sample_order_sha256"] == classifier.sequence_hash(train.items[j]["sample_id"] for j in order),
            "TRAIN order changed",
        )
    evidence = read_json(folder / "training_evidence.json")
    require(
        evidence["backbone_changed"]
        and evidence["initial_backbone_state_sha256"] != evidence["final_backbone_state_sha256"]
        and evidence["backbone_parameters_with_nonzero_first_gradient"] > 0,
        "Full fine-tuning not evidenced",
    )
    require(
        evidence["total_optimizer_steps"] == 30 * expected_steps
        and evidence["total_presentations"] == 30 * len(train),
        "Incomplete training",
    )
    checkpoint = torch.load(folder / "epoch30.pt", map_location="cpu", weights_only=True)
    require(
        checkpoint["epoch"] == 30
        and checkpoint["seed"] == 17
        and checkpoint["config_sha256"] == sha256(CONFIG),
        "Wrong final checkpoint",
    )
    digest = classifier.hashlib.sha256()
    for name, value in checkpoint["state_dict"].items():
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    require(digest.hexdigest() == history[-1]["model_state_sha256"], "Final model not epoch30")
    with cache_context(config, fold) as fc:
        records, conditional = hybrid.records_from_probabilities(
            fc, fold, targets, validation.items, np.load(folder / "probabilities.npy", allow_pickle=False)
        )
        require(records == read_json(folder / "predictions.json"), "Predictions cannot be reconstructed")
        result = hybrid.score(fc, records, conditional)
    require(result == read_json(folder / "metrics.json"), "Metrics cannot be reconstructed")
    return records, conditional


def train_model(c, model_id, folds, targets, guard, update):
    config = c
    space_check(config, model_id, len(folds))
    for fold in folds:
        fid = fold["info"]["fold_id"]
        update(model_id, "RUNNING", fold=fid)
        run_fold(config, model_id, fold, targets, guard)
        update(model_id, "RUNNING", fold=fid, completed_fold=True)


def plot_losses(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = read_json(folder / "loss_history.json")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([v["epoch"] for v in history], [v["training_loss"] for v in history], label="TRAIN full classifier")
    ax.plot(
        [v["epoch"] for v in history],
        [v["validation_loss_on_detected"] for v in history],
        label="VALIDATION detected only",
    )
    ax.set(xlabel="Epoch", ylabel="Cross entropy", title="All classifier layers trained; fixed epoch30")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "loss_curves.png")
    plt.close(fig)


def comparison(c, folds, targets):
    config = c
    reference = []
    for f in folds:
        reference.extend(read_json(OUT / "folds" / f["info"]["fold_id"] / "reference_predictions.json"))
    summaries = {"yolov8n": hybrid.common.grouped_metrics(reference, config)}
    complete_folds = {}
    for model_id in MODELS:
        records, conditional, completed = [], [], []
        for f in folds:
            folder = OUT / "models" / model_id / f["info"]["fold_id"]
            if (folder / "complete.json").exists():
                r, q = verify_fold(config, model_id, f, targets)
                records.extend(r)
                conditional.extend(q)
                completed.append(f["info"]["fold_id"])
        complete_folds[model_id] = completed
        if len(completed) == len(folds):
            result = hybrid.common.grouped_metrics(records, config)
            result["conditional_classifier"] = (
                hybrid.shared.metrics.grouped_metrics(conditional) if conditional else None
            )
            result["conditional_classifier_denominator"] = len(conditional)
            result["conditional_classifier_excluded_misses"] = len(records) - len(conditional)
            summaries[model_id] = result
    guards = {
        model: hybrid.common.safeguards(summaries["yolov8n"], value, config)
        for model, value in summaries.items()
        if model != "yolov8n"
    }
    write_json(
        OUT / "comparison.json",
        {
            "models": summaries,
            "completed_folds": complete_folds,
            "guardrails_vs_yolo": guards,
            "scientific_decision": "PENDING",
            "claim_boundary": config["claim_boundary"],
        },
    )
    lines = [
        "# Híbridos con entrenamiento completo",
        "",
        f"{len(folds)} fuentes; semilla17; época30. Todas las capas del clasificador se ajustan.",
        "Máscaras YOLO compartidas y congeladas; omisiones y detecciones sobrantes cuentan.",
        "",
        "| Sistema | Macro F1 | F1 ponderado | Recall grave | Graves omitidos | Falsas alertas graves |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in summaries.items():
        p = result["pooled"]
        lines.append(
            f"| {name} | {p['macro_f1']:.4f} | {p['weighted_f1']:.4f} | "
            f"{p['combined_major_destroyed_recall']:.4f} | {p['severe_false_negatives']} | "
            f"{p['severe_false_positive_alerts_total']} |"
        )
    lines += [
        "",
        f"Fuentes terminadas: {complete_folds}. Comparación conjunta solo para modelos con todas las fuentes.",
        "Decisión PENDING. Una semilla; no evaluación final de otro desastre. Laura permanece aislado.",
        "Los resultados anteriores con clasificadores congelados se conservan como un experimento diferente.",
        "Se guarda el modelo completo de época30 y registros de las30 épocas; no se elige otra época "
        "retrospectivamente.",
    ]
    (OUT / "resultado_es.md").write_text("\n".join(lines) + "\n")
    return OUT / "resultado_es.md"
