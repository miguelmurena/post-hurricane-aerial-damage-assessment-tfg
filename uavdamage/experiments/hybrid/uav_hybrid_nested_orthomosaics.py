"""Five source holdouts with independent, source-grouped checkpoint selection.

Preparation/verification never constructs a model or executes UAV inference.
Each stage uses fresh pretrained weights. OUTER assets enter prediction only
after all three selected checkpoints in that fold have been frozen.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import math
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image
import torch
from torch import nn

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.hybrid import uav_hybrid_finetune as fine_tuning
from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer

logger = get_logger(__name__)

ft = fine_tuning  # Historical module alias.

hybrid, common = fine_tuning.hybrid, fine_tuning.hybrid.common
ROOT = fine_tuning.ROOT
CONFIG = ROOT / "configs/uav_hybrid_nested_orthomosaics_seed17.json"
OUT = ROOT / "outputs/local_context/uav_hybrid_nested_orthomosaics_seed17"
STATE = fine_tuning.STATE
EXPERIMENT = "UAV-HYBRID-NESTED-ORTHO-R160-S17"
MODELS = ("yolov8n", "mobilenet", "dinov3")
read_json, write_json, require, sha256 = (
    fine_tuning.read_json,
    fine_tuning.write_json,
    fine_tuning.require,
    fine_tuning.sha256,
)


def load_config():
    experiment_config = read_json(CONFIG)
    require(
        experiment_config["experiment_id"] == EXPERIMENT
        and experiment_config["local_output_root"] == OUT.relative_to(ROOT).as_posix(),
        "Wrong experiment/root",
    )
    require(
        experiment_config["training"]["seed"] == 17 and experiment_config["training"]["epochs"] == 30,
        "Only seed17/max30 prepared",
    )
    require(
        experiment_config["training"]["device"] == "cpu" and not experiment_config["training"]["amp"],
        "Registered CPU/fp32 recipe changed",
    )
    require(
        experiment_config["split"]["selection_patience"] == 5 and experiment_config["split"]["minimum_delta"] == 0,
        "Selection rule changed",
    )
    require(
        not experiment_config["split"]["refit_on_core_plus_inner"]
        and not experiment_config["split"]["inner_uses_outer_labels_or_metrics"],
        "Unprepared refit/selection",
    )
    require(
        experiment_config["input"]["size"] == 160 and experiment_config["input"]["augmentation"] == "none",
        "Registered R160 input changed",
    )
    require(
        tuple(experiment_config["models"]) == fine_tuning.MODELS and len(experiment_config["folds"]) == 5,
        "Exactly five folds/two hybrids required",
    )
    require(
        experiment_config["evaluation"]["confidence_threshold"]
        == experiment_config["evaluation"]["instance_match_mask_iou"]
        == 0.5,
        "Threshold changed",
    )
    a = experiment_config["authorization"]
    require(
        a["manual_terminal_only"]
        and not any(
            a[k]
            for k in (
                "assistant_scientific_execution",
                "downloads",
                "installations",
                "external_service",
                "final_event",
                "partial_retry_resume",
                "extra_seeds",
            )
        ),
        "Execution scope changed",
    )
    require(
        sha256(ROOT / experiment_config["parent_config"]) == experiment_config["parent_config_sha256"],
        "Parent configuration changed",
    )
    return experiment_config


def nested_fold(fold, c):
    """Choose INNER from original TRAIN metadata only; OUTER labels never rank it."""
    config = c
    counts = {}
    for row in fold["train"]:
        support = counts.setdefault(row["source_file"], [0, 0, 0, 0])
        support[int(row["class_id"])] += 1
    require(len(counts) == 4, "Original outer TRAIN must contain four sources")
    inner_source = min(counts, key=lambda s: (-min(counts[s]), s))
    core = [r for r in fold["train"] if r["source_file"] != inner_source]
    inner = [r for r in fold["train"] if r["source_file"] == inner_source]
    outer = fold["val"]
    roles = {"CORE_TRAIN": core, "INNER": inner, "OUTER": outer}
    require(
        all(roles.values()) and {int(r["class_id"]) for r in core} == set(range(4)), "Empty role/core class"
    )
    require({int(r["class_id"]) for r in inner} == set(range(4)), "INNER must support all four classes")
    require(
        set(r["sample_id"] for values in roles.values() for r in values)
        == set(r["sample_id"] for r in fold["rows"]),
        "Nested population changed",
    )
    require(sum(map(len, roles.values())) == len(fold["rows"]), "Repeated sample across roles")
    for field in config["split"]["isolation_fields"]:
        sets = [{r[field] for r in values} for values in roles.values()]
        require(all("" not in values for values in sets), f"Missing isolation field: {field}")
        require(
            not any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)), f"Nested leakage: {field}"
        )
    return {
        **fold,
        "core": core,
        "inner": inner,
        "outer": outer,
        "inner_source": inner_source,
        "inner_selection_train_source_counts": counts,
    }


def data(c, *, assets=False):
    config = c
    folds, targets, audit, pins = common.data_and_targets(config, assets=assets)
    require([f["info"]["fold_id"] for f in folds] == [s["fold_id"] for s in config["folds"]], "Fold order changed")
    nested = []
    for f, spec in zip(folds, config["folds"], strict=True):
        require(
            len(f["train"]) == spec["train_crops"] and len(f["val"]) == spec["validation_crops"],
            "Original counts changed",
        )
        require(f["info"]["held_out_source"] == spec["held_out_source"], "Outer source changed")
        nested.append(nested_fold(f, config))
    require(
        len({r["sample_id"] for f in nested for r in f["outer"]}) == 3242
        and sum(len(f["outer"]) for f in nested) == 3242,
        "Each building must be OUTER exactly once",
    )
    audit.update(
        nested_role_overlap=0,
        inner_selection="TRAIN metadata only",
        core_sources_per_fold=3,
        new_scientific_runs=0,
        outer_used_for_checkpoint_selection=False,
    )
    return nested, targets, audit, pins


def population(f):
    return {
        "fold_id": f["info"]["fold_id"],
        "outer_source": f["info"]["held_out_source"],
        "inner_source": f["inner_source"],
        "inner_selection_train_source_counts": f["inner_selection_train_source_counts"],
        "roles": {
            role: {
                "sample_ids": [r["sample_id"] for r in f[key]],
                "count": len(f[key]),
                "sources": sorted({r["source_file"] for r in f[key]}),
                "class_counts": [sum(int(r["class_id"]) == k for r in f[key]) for k in range(4)],
            }
            for role, key in (("CORE_TRAIN", "core"), ("INNER", "inner"), ("OUTER", "outer"))
        },
    }


def environment_check(c):
    config = c
    hybrid.environment_check(config)
    w = config["detector"]["weights"]
    path = ROOT / w["local_path"]
    require(
        path.is_file() and path.stat().st_size == w["size_bytes"] and sha256(path) == w["sha256"],
        "Existing local YOLO weight missing/changed; no download",
    )


def source_pins(c):
    config = c
    pins = hybrid.source_pins(config)
    names = [
        CONFIG.relative_to(ROOT).as_posix(),
        "uavdamage/experiments/hybrid/uav_hybrid_nested_orthomosaics.py",
        "uavdamage/experiments/hybrid/run_uav_hybrid_nested_orthomosaics.py",
        "scripts/run_uav_hybrid_nested_orthomosaics.sh",
        "tests/test_uav_hybrid_nested_orthomosaics.py",
        "docs/preprocessing/uav_hybrid_nested_orthomosaics_seed17.md",
        "uavdamage/experiments/hybrid/uav_hybrid_finetune.py",
        "uavdamage/experiments/hybrid/run_uav_hybrid_single.py",
        "uavdamage/experiments/classification/run_uav_pretrained_model_screen.py",
        "uavdamage/experiments/yolo/run_yolov8_uav_phase9_baseline.py",
        "configs/yolov8_uav_final_event_seal.json",
        config["detector"]["weights"]["local_path"],
    ]
    pins.update({name: sha256(ROOT / name) for name in names})
    return pins


def space_check(c):
    # Final selected weights, plus temporary replacement and masks/logs allowance.
    config = c
    model_bytes = sum(m["size_bytes"] for m in config["models"].values()) + config["detector"]["weights"]["size_bytes"]
    minimum = config["storage"]["reserve_bytes"] + 6 * model_bytes + 1024**3
    require(
        shutil.disk_usage(ROOT).free >= minimum,
        f"Insufficient space. At least {minimum / 2**30:.2f} GiB free required. Keep previous results.",
    )


def prepare(c):
    config = c
    fine_tuning.classifier.branch_check()
    require(not (OUT / "registration.json").exists(), "Already prepared; use verify, do not replace")
    environment_check(config)
    folds, _, audit, pins = data(config, assets=True)
    for f in folds:
        pins[f["manifest"].relative_to(ROOT).as_posix()] = sha256(f["manifest"])
        for row in f["rows"]:
            for kind in ("image", "validity", "label"):
                p = (f["manifest"].parent / row[f"{kind}_path"]).resolve()
                pins[p.relative_to(ROOT).as_posix()] = row[
                    "image_file_sha256" if kind == "image" else f"{kind}_sha256"
                ]
        write_json(OUT / "folds" / f["info"]["fold_id"] / "population.json", population(f))
    for k in ("reference_config", "reference_preparation"):
        pins[config[k]] = config[k + "_sha256"]
    write_json(
        OUT / "preparation_audit.json",
        {
            **audit,
            "folds": [population(f) for f in folds],
            "budget": config["planned_budget"],
            "scientific_decision": "PENDING",
            "model_execution": 0,
        },
    )
    write_json(
        OUT / "registration.json",
        {
            "status": "PREPARED_NO_MODEL_EXECUTION",
            "config_sha256": sha256(CONFIG),
            "sources": source_pins(config),
            "input_pins": pins,
            "preparation_audit_sha256": sha256(OUT / "preparation_audit.json"),
            "populations": {
                f["info"]["fold_id"]: sha256(OUT / "folds" / f["info"]["fold_id"] / "population.json")
                for f in folds
            },
        },
    )
    return folds


def registration_check(c):
    config = c
    fine_tuning.classifier.branch_check()
    r = read_json(OUT / "registration.json")
    require(
        r["config_sha256"] == sha256(CONFIG) and r["sources"] == source_pins(config),
        "Prepared protocol/code changed",
    )
    for name, digest in r["input_pins"].items():
        require(sha256(ROOT / name) == digest, f"Input changed: {name}")
    require(sha256(OUT / "preparation_audit.json") == r["preparation_audit_sha256"], "Audit changed")
    folds, targets, _, _ = data(config)
    for f in folds:
        p = OUT / "folds" / f["info"]["fold_id"] / "population.json"
        require(
            sha256(p) == r["populations"][f["info"]["fold_id"]] and read_json(p) == population(f),
            "Nested population changed",
        )
    return folds, targets


class LossSelection:
    """Strict improvement, earliest tie, finite losses, contiguous epochs."""

    def __init__(self, patience=5):
        self.patience, self.best_loss, self.best_epoch, self.last_epoch = patience, math.inf, 0, 0

    def observe(self, epoch, loss):
        require(
            epoch == self.last_epoch + 1 and math.isfinite(loss) and loss >= 0,
            "Invalid/nonfinite selection loss or epoch",
        )
        self.last_epoch = epoch
        improved = loss < self.best_loss
        if improved:
            self.best_loss, self.best_epoch = loss, epoch
        return improved, epoch - self.best_epoch >= self.patience


class InnerLossTrainer(ValiditySegmentationTrainer):
    """Replace AP checkpoint selection with the preregistered INNER loss sum."""
    def validate(self):
        metrics = self.validator(self)
        require(metrics is not None, "Missing INNER validation")
        metrics.pop("fitness", None)
        keys = [f"val/{name}" for name in ("box_loss", "seg_loss", "cls_loss", "dfl_loss")]
        require(all(k in metrics for k in keys), "INNER native loss component missing")
        loss = sum(float(metrics[k]) for k in keys)
        if not hasattr(self, "inner_selection"):
            self.inner_selection = LossSelection(5)
            self.inner_history = []
        improved, stop = self.inner_selection.observe(self.epoch + 1, loss)
        self.stop |= stop
        fitness = 1 / (1 + loss)  # positive monotonic transform for native bookkeeping
        self.best_fitness = 1 / (1 + self.inner_selection.best_loss)
        self.inner_history.append({"epoch": self.epoch + 1, "inner_loss": loss,
                                  "inner_components": {k: float(metrics[k]) for k in keys},
                                  "training_components": self.label_loss_items(self.tloss),
                                  "improved": improved, "selected_epoch": self.inner_selection.best_epoch})
        write_json(self.save_dir / "loss_history.json", self.inner_history)
        return metrics, fitness

    def save_model(self):
        # Never keep AP-selected/last checkpoints or silently clamp nonfinite weights.
        if self.inner_selection.best_epoch != self.epoch + 1:
            return False
        model = deepcopy(self.ema.ema).float()
        require(all(torch.isfinite(v).all().item() for v in model.state_dict().values()), "Nonfinite EMA weights")
        if hasattr(model, "criterion"):
            model.criterion = None
        self.wdir.mkdir(parents=True, exist_ok=True)
        temporary = self.best.with_suffix(".pt.tmp")
        torch.save({"model": None, "ema": model, "epoch": self.epoch,
                    "train_args": vars(self.args), "selected_by": "INNER native loss sum",
                    "inner_loss": self.inner_selection.best_loss, "config_sha256": sha256(CONFIG)}, temporary)
        temporary.replace(self.best)
        return True

    def final_eval(self):
        # Suppress native revalidation/optimizer stripping that would alter selection metadata.
        return None

    def _handle_nan_recovery(self, epoch):
        require(self.loss is None or bool(torch.isfinite(self.loss).all()), "Nonfinite YOLO training loss; no retry")
        require(self.fitness is not None and math.isfinite(self.fitness), "Nonfinite INNER fitness; no retry")
        return False


def make_detector_dataset(f, folder, c):
    """Only core and INNER symlinks; no OUTER image, label or target in YAML."""
    config = c
    root = folder / "dataset"
    require(not root.exists(), "Detector dataset already exists; no overwrite")
    for role, rows in (("train", f["core"]), ("val", f["inner"])):
        for kind in ("images", "labels", "validity"):
            (root / kind / role).mkdir(parents=True)
        for row in rows:
            sid = row["sample_id"]
            require(Path(sid).name == sid and sid not in (".", ".."), "Unsafe sample ID")
            for kind, directory, suffix in (
                ("image", "images", ".png"),
                ("label", "labels", ".txt"),
                ("validity", "validity", ".valid.png"),
            ):
                _platform.link_asset(
                    root / directory / role / (sid + suffix),
                    (f["manifest"].parent / row[f"{kind}_path"]).resolve()
                )
    yaml = root / "data.yaml"
    yaml.write_text(
        __import__("json").dumps(
            {"path": str(root.resolve()), "train": "images/train", "val": "images/val", "names": config["classes"]},
            indent=2,
        )
        + "\n"
    )
    return yaml


def fit_detector(c, f, folder, guard):
    config = c
    from ultralytics import YOLO
    from uavdamage.experiments.yolo.run_yolov8_uav_phase9_baseline import training_arguments

    torch.set_num_threads(config["training"]["threads"])
    yaml = make_detector_dataset(f, folder, config)
    fixed = {**config["detector"]["training"], "run_name": "yolov8n"}
    args = training_arguments(
        {"training": fixed, "dataset_yaml": str(yaml), "environment": config["detector"]["environment"]}, folder
    )
    model = YOLO(str(ROOT / config["detector"]["weights"]["local_path"]), task="segment")

    def epoch_guard(trainer):
        guard()
        trainer._oom_retries = 3  # disable automatic first-epoch batch reduction/retry
        require(trainer.batch_size == 16, "YOLO batch size changed")
        require(
            {Path(p).stem for p in trainer.train_loader.dataset.im_files}
            == {r["sample_id"] for r in f["core"]},
            "Detector TRAIN scope changed",
        )
        require(
            {Path(p).stem for p in trainer.test_loader.dataset.im_files}
            == {r["sample_id"] for r in f["inner"]},
            "Detector INNER scope changed",
        )

    model.add_callback("on_train_epoch_start", epoch_guard)
    started = time.perf_counter()
    model.train(trainer=InnerLossTrainer, **args)
    trainer = model.trainer
    history = read_json(trainer.save_dir / "loss_history.json")
    require(
        1 <= len(history) <= 30
        and trainer.inner_selection.best_epoch == min(history, key=lambda r: r["inner_loss"])["epoch"],
        "Detector selection mismatch",
    )
    checkpoint = trainer.best
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    require(
        saved["epoch"] + 1 == trainer.inner_selection.best_epoch and saved["config_sha256"] == sha256(CONFIG),
        "Wrong selected detector epoch",
    )
    write_json(
        folder / "training_summary.json",
        {
            "epochs_completed": len(history),
            "selected_epoch": saved["epoch"] + 1,
            "inner_loss": trainer.inner_selection.best_loss,
            "seconds": time.perf_counter() - started,
            "checkpoint": checkpoint.relative_to(folder).as_posix(),
            "checkpoint_sha256": sha256(checkpoint),
            "starting_weight_sha256": config["detector"]["weights"]["sha256"],
            "resolved_arguments": vars(trainer.args),
            "core_count": len(f["core"]),
            "inner_count": len(f["inner"]),
            "outer_evaluations_during_fit": 0,
        },
    )
    del model, saved
    return checkpoint


def segment_rows(c, f, checkpoint, rows, folder):
    """Predict RGB independently; open supervision only after saving proposals."""
    config = c
    require(not folder.exists(), "Masks already exist; no repeat inference")
    folder.mkdir(parents=True)
    paths = {(f["manifest"].parent / r["image_path"]).resolve(): r for r in rows}
    require(len(paths) == len(rows), "Repeated inference path")
    source = hybrid.write_yolo_source_list(folder / "images.txt", list(paths))
    fc = {
        **config,
        "segmenter": {
            **config["segmenter"],
            "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": sha256(checkpoint),
        },
    }
    model = hybrid.load_segmenter(fc)
    for path, instances in hybrid.predict_yolo(model, source, fc):
        row = paths[path]
        common.save_instances(folder / "masks" / f"{row['sample_id']}.npz", instances)
    del model
    require(len(list((folder / "masks").glob("*.npz"))) == len(rows), "Incomplete masks")


class ProposalDataset:
    """Training/selection get one GT-matched proposal; OUTER gets every proposal."""

    def __init__(self, c, f, rows, masks, targets, *, matched):
        config = c
        self.c, self.f, self.masks = config, f, masks
        self.rows = {r["sample_id"]: r for r in rows}
        self.items, self.attrition = [], {}
        counts, selected = Counter(), Counter()
        for row in rows:
            sid = row["sample_id"]
            instances = hybrid.read_instances(masks, sid)
            if matched:
                _, target, valid = common.load_supervision(row, f["manifest"], targets[sid])
                # This association is supervision, never localization/crop construction.
                i = hybrid.training_association({**row, "future_split": "TRAIN"}, instances, target, valid)
                indices = [] if i is None else [i]
            else:
                indices = range(len(instances))
            self.items.extend(
                {"sample_id": sid, "proposal_index": i, "split": "VALIDATION" if not matched else "SUPERVISION"}
                for i in indices
            )
            key = f"{row['event']}|{row['source_file']}|class{row['class_id']}"
            counts[key] += 1
            selected[key] += bool(indices)
        self.attrition = {
            k: {"total": counts[k], "selected": selected[k], "excluded": counts[k] - selected[k]}
            for k in counts
        }

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        row = self.rows[item["sample_id"]]
        instances = hybrid.read_instances(self.masks, item["sample_id"])
        with Image.open(self.f["manifest"].parent / row["image_path"]) as image:
            rgb = np.asarray(image).copy()
        with Image.open(self.f["manifest"].parent / row["validity_path"]) as image:
            valid = np.asarray(image) > 0
        crop, _ = hybrid.predicted_crop(rgb, valid, instances[item["proposal_index"]]["mask"])
        return hybrid.shared.metrics.normalize_rgb(crop, self.c), int(row["class_id"])


def train_classifier(c, model, train, inner, folder, guard):
    """OUTER dataset/callback is deliberately absent from this interface."""
    config = c
    t = config["training"]
    require(all(p.requires_grad for p in model.parameters()), "Frozen classifier parameter")
    require(len(train) > 0 and len(inner) > 0, "No detected training/INNER buildings")
    require(
        not ({v["sample_id"] for v in train.items} & {v["sample_id"] for v in inner.items}),
        "Classifier INNER leakage",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t["learning_rate"],
        weight_decay=t["weight_decay"],
        betas=tuple(t["betas"]),
        eps=t["epsilon"],
        foreach=False,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["epochs"], eta_min=t["eta_min"])
    selection, history = LossSelection(config["split"]["selection_patience"]), []
    initial = fine_tuning.classifier.state_hash(model)
    for epoch in range(1, t["epochs"] + 1):
        guard()
        model.train()
        total, steps = 0.0, 0
        order = fine_tuning.classifier.epoch_order(len(train), t["seed"], epoch - 1)
        for x, y, ids in fine_tuning.batches(train, order, t["batch_size"]):
            guard()
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x), y)
            require(bool(torch.isfinite(loss)), "Nonfinite training loss")
            loss.backward()
            require(
                all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
                "Nonfinite gradient",
            )
            optimizer.step()
            total += loss.item() * len(ids)
            steps += 1
        model.eval()
        inner_total = 0.0
        with torch.inference_mode():
            for x, y, ids in fine_tuning.batches(inner, list(range(len(inner))), t["batch_size"]):
                inner_total += nn.functional.cross_entropy(model(x), y, reduction="sum").item()
        inner_loss = inner_total / len(inner)
        improved, stop = selection.observe(epoch, inner_loss)
        digest = fine_tuning.classifier.state_hash(model)
        history.append(
            {
                "epoch": epoch,
                "training_loss": total / len(train),
                "inner_loss": inner_loss,
                "improved": improved,
                "selected_epoch": selection.best_epoch,
                "model_state_sha256": digest,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "optimizer_steps": steps,
                "presentations": len(order),
                "sample_order_sha256": fine_tuning.classifier.sequence_hash(
                    train.items[i]["sample_id"] for i in order
                ),
            }
        )
        write_json(folder / "loss_history.json", history)
        if improved:
            temporary = folder / "selected.pt.tmp"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "inner_loss": inner_loss,
                    "seed": t["seed"],
                    "config_sha256": sha256(CONFIG),
                    "state_sha256": digest,
                },
                temporary,
            )
            temporary.replace(folder / "selected.pt")
        logger.info(
            f"Epoch {epoch}/30: TRAIN {total / len(train):.5f}; INNER {inner_loss:.5f}, selected epoch "
            f"{selection.best_epoch}",
            extra={"flush": True},
        )
        scheduler.step()
        if stop:
            break
    selected = torch.load(folder / "selected.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(selected["state_dict"], strict=True)
    require(
        fine_tuning.classifier.state_hash(model) == selected["state_sha256"]
        and initial != selected["state_sha256"],
        "Selected classifier not restored/updated",
    )
    result = {
        "epochs_completed": len(history),
        "selected_epoch": selection.best_epoch,
        "inner_loss": selection.best_loss,
        "checkpoint_sha256": sha256(folder / "selected.pt"),
        "initial_state_sha256": initial,
        "selected_state_sha256": selected["state_sha256"],
        "outer_evaluations_during_fit": 0,
        "train_items": len(train),
        "inner_detected_items": len(inner),
    }
    write_json(folder / "training_summary.json", result)
    return model.eval()


@contextmanager
def outer_cache(folder):
    previous = hybrid.OUT
    hybrid.OUT = folder / "outer"
    try:
        yield
    finally:
        hybrid.OUT = previous


def baseline_records(f, targets, masks):
    records = []
    for row in f["outer"]:
        instances = hybrid.read_instances(masks, row["sample_id"])
        _, target, valid = common.load_supervision(row, f["manifest"], targets[row["sample_id"]])
        records.append(common.evaluate_instances(row, instances, target, valid))
    common.validate_records(records, f["outer"])
    return records


def save_visuals(f, targets, masks, folder, probabilities=None, items=None):
    # Same first sample per class for all models; no model-dependent sample selection.
    representatives = {}
    values = (
        {}
        if items is None
        else {(v["sample_id"], v["proposal_index"]): p for v, p in zip(items, probabilities, strict=True)}
    )
    for row in f["outer"]:
        representatives.setdefault(int(row["class_id"]), row)
    for row in representatives.values():
        sid = row["sample_id"]
        instances = hybrid.read_instances(masks, sid)
        if items is not None:
            instances = [{**v, "class_id": int(values[sid, i].argmax())} for i, v in enumerate(instances)]
        _, target, _ = common.load_supervision(row, f["manifest"], targets[sid])
        common.save_visual(row, f["manifest"], target, instances, folder / "visuals" / f"{sid}.png")


def plot_losses(folder, history, detector=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    xs = [r["epoch"] for r in history]
    ys = [
        sum(
            float(v)
            for k, v in r["training_components"].items()
            if k in {"train/box_loss", "train/seg_loss", "train/cls_loss", "train/dfl_loss"}
        )
        if detector
        else r["training_loss"]
        for r in history
    ]
    ax.plot(xs, ys, label="CORE TRAIN")
    ax.plot(xs, [r["inner_loss"] for r in history], label="INNER selection loss")
    ax.axvline(
        min(history, key=lambda r: r["inner_loss"])["epoch"],
        color="black",
        linestyle="--",
        label="Selected checkpoint",
    )
    ax.set(
        xlabel="Epoch",
        ylabel="Native loss sum" if detector else "Cross entropy",
        title="Source-grouped selection; OUTER never used",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "loss_curves.png")
    plt.close(fig)


def run_fold(c, f, targets, guard, update):
    config = c
    fid = f["info"]["fold_id"]
    folder = OUT / "folds" / fid
    require(
        set(p.name for p in folder.iterdir()) == {"population.json"},
        "Existing partial/completed fold; no overwrite/resume",
    )
    detector_folder = folder / "models/yolov8n"
    detector_folder.mkdir(parents=True)
    update(fid, "yolov8n", "TRAINING")
    checkpoint = fit_detector(config, f, detector_folder, guard)
    history = read_json(detector_folder / "training/yolov8n/loss_history.json")
    plot_losses(detector_folder, history, detector=True)
    development_masks = folder / "development/segmentation"
    segment_rows(config, f, checkpoint, f["core"] + f["inner"], development_masks)
    train = ProposalDataset(config, f, f["core"], development_masks, targets, matched=True)
    inner = ProposalDataset(config, f, f["inner"], development_masks, targets, matched=True)
    write_json(
        folder / "development/attrition.json",
        {
            "core": train.attrition,
            "inner": inner.attrition,
            "core_items": len(train),
            "inner_detected_items": len(inner),
            "inner_population": len(f["inner"]),
            "inner_missed_or_unmatched": len(f["inner"]) - len(inner),
            "in_sample_core_proposals": True,
        },
    )
    for dataset, name in ((train, "core"), (inner, "inner")):
        require(
            {int(dataset.rows[v["sample_id"]]["class_id"]) for v in dataset.items} == set(range(4)),
            f"{name} lost a detected class; review without changing split/threshold",
        )
    write_json(folder / "development/core_items.json", train.items)
    write_json(folder / "development/inner_items.json", inner.items)
    for model_id in fine_tuning.MODELS:
        guard()
        update(fid, model_id, "TRAINING")
        destination = folder / "models" / model_id
        destination.mkdir()
        started = time.perf_counter()
        model = fine_tuning.build_model(config, model_id)
        initial_backbone = fine_tuning.classifier.state_hash(fine_tuning.backbone(model, model_id))
        model = train_classifier(config, model, train, inner, destination, guard)
        selected_backbone = fine_tuning.classifier.state_hash(fine_tuning.backbone(model, model_id))
        require(initial_backbone != selected_backbone, "Selected encoder did not change")
        write_json(
            destination / "backbone_evidence.json",
            {
                "initial": initial_backbone,
                "selected": selected_backbone,
                "full_fine_tuning": True,
                "seconds": time.perf_counter() - started,
            },
        )
        plot_losses(destination, read_json(destination / "loss_history.json"))
        del model
    # Prospective selection is over for ALL systems before OUTER inference starts.
    frozen = {
        m: read_json(folder / "models" / m / "training_summary.json")["checkpoint_sha256"] for m in MODELS
    }
    write_json(
        folder / "selection_frozen.json",
        {"checkpoints": frozen, "outer_model_evaluations_so_far": 0, "config_sha256": sha256(CONFIG)},
    )
    guard()
    update(fid, "all", "OUTER_EVALUATION")
    outer_masks = folder / "outer/segmentation"
    segment_rows(config, f, checkpoint, f["outer"], outer_masks)
    records = baseline_records(f, targets, outer_masks)
    metrics = common.grouped_metrics(records, config)
    write_json(folder / "outer/reference_metrics.json", metrics)
    write_json(detector_folder / "predictions.json", records)
    write_json(detector_folder / "metrics.json", metrics)
    save_visuals(f, targets, outer_masks, detector_folder)
    outer = ProposalDataset(config, f, f["outer"], outer_masks, targets, matched=False)
    write_json(folder / "outer/proposal_items.json", outer.items)
    for model_id in fine_tuning.MODELS:
        guard()
        destination = folder / "models" / model_id
        model = fine_tuning.build_model(config, model_id)
        saved = torch.load(destination / "selected.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["state_dict"], strict=True)
        require(
            fine_tuning.classifier.state_hash(model) == saved["state_sha256"],
            "OUTER classifier differs from selected model",
        )
        probabilities = fine_tuning.predict(model, outer, config)
        np.save(destination / "probabilities.npy", probabilities, allow_pickle=False)
        with outer_cache(folder):
            records, conditional = hybrid.records_from_probabilities(config, f, targets, outer.items, probabilities)
            metrics = hybrid.score(config, records, conditional)
        write_json(destination / "predictions.json", records)
        write_json(destination / "conditional_predictions.json", conditional)
        write_json(destination / "metrics.json", metrics)
        save_visuals(f, targets, outer_masks, destination, probabilities, outer.items)
        del model, saved
    write_json(
        folder / "complete.json",
        {
            "config_sha256": sha256(CONFIG),
            "artifacts": hybrid.artifacts(folder),
            "fold_id": fid,
            "seed": 17,
            "scientific_decision": "PENDING",
            "outer_population": len(f["outer"]),
            "new_trainings": 3,
            "selection_before_outer": True,
        },
    )
    verify_fold(config, f, targets)
    update(fid, "all", "COMPLETED")


def verify_selection(folder, c, detector=False):
    config = c
    history = read_json(folder / ("training/yolov8n/loss_history.json" if detector else "loss_history.json"))
    summary = read_json(folder / "training_summary.json")
    require(
        1 <= len(history) <= config["training"]["epochs"] and summary["epochs_completed"] == len(history),
        "Epoch budget changed",
    )
    selector = LossSelection(config["split"]["selection_patience"])
    for i, row in enumerate(history):
        improved, stop = selector.observe(row["epoch"], row["inner_loss"])
        require(
            row["improved"] == improved and row["selected_epoch"] == selector.best_epoch,
            "Checkpoint selection changed",
        )
        require(not stop or i == len(history) - 1, "Training continued after stopping criterion")
    require(len(history) == config["training"]["epochs"] or stop, "Training ended without early-stop condition")
    require(
        summary["selected_epoch"] == selector.best_epoch and summary["inner_loss"] == selector.best_loss,
        "Wrong best-loss summary",
    )
    checkpoint = folder / (summary["checkpoint"] if detector else "selected.pt")
    require(sha256(checkpoint) == summary["checkpoint_sha256"], "Selected checkpoint changed")
    if not detector:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require(
            saved["epoch"] == selector.best_epoch
            and saved["config_sha256"] == sha256(CONFIG)
            and saved["inner_loss"] == selector.best_loss,
            "Selected classifier metadata changed",
        )
        digest = fine_tuning.classifier.hashlib.sha256()
        for name, value in saved["state_dict"].items():
            digest.update(name.encode())
            digest.update(value.numpy().tobytes())
        require(
            digest.hexdigest()
            == saved["state_sha256"]
            == history[selector.best_epoch - 1]["model_state_sha256"],
            "Saved classifier not selected epoch",
        )
    return summary


def verify_fold(c, f, targets):
    config = c
    folder = OUT / "folds" / f["info"]["fold_id"]
    done = read_json(folder / "complete.json")
    require(
        done["config_sha256"] == sha256(CONFIG) and done["artifacts"] == hybrid.artifacts(folder),
        "Completed fold artifacts changed",
    )
    require(
        done["new_trainings"] == 3
        and done["outer_population"] == len(f["outer"])
        and done["selection_before_outer"],
        "Fold scope changed",
    )
    frozen = read_json(folder / "selection_frozen.json")
    records = baseline_records(f, targets, folder / "outer/segmentation")
    require(
        records == read_json(folder / "models/yolov8n/predictions.json"),
        "Baseline cannot be reconstructed from masks",
    )
    require(
        common.grouped_metrics(records, config) == read_json(folder / "models/yolov8n/metrics.json"),
        "Baseline metrics changed",
    )
    for model_id in MODELS:
        destination = folder / "models" / model_id
        summary = verify_selection(destination, config, detector=model_id == "yolov8n")
        require(summary["checkpoint_sha256"] == frozen["checkpoints"][model_id], "Model changed after freeze")
    items = read_json(folder / "outer/proposal_items.json")
    for model_id in fine_tuning.MODELS:
        destination = folder / "models" / model_id
        with outer_cache(folder):
            current, conditional = hybrid.records_from_probabilities(
                config, f, targets, items, np.load(destination / "probabilities.npy", allow_pickle=False)
            )
            require(
                current == read_json(destination / "predictions.json")
                and conditional == read_json(destination / "conditional_predictions.json"),
                "Classifier predictions changed",
            )
            require(
                hybrid.score(config, current, conditional) == read_json(destination / "metrics.json"),
                "Classifier metrics changed",
            )


def comparison(c, folds, targets):
    config = c
    require(
        all((OUT / "folds" / f["info"]["fold_id"] / "complete.json").exists() for f in folds),
        "All five folds required; no partial aggregate",
    )
    for f in folds:
        verify_fold(config, f, targets)
    results, epochs = {}, {}
    for model_id in MODELS:
        records, conditional = [], []
        epochs[model_id] = {}
        for f in folds:
            destination = OUT / "folds" / f["info"]["fold_id"] / "models" / model_id
            records.extend(read_json(destination / "predictions.json"))
            if model_id != "yolov8n":
                conditional.extend(read_json(destination / "conditional_predictions.json"))
            epochs[model_id][f["info"]["fold_id"]] = read_json(destination / "training_summary.json")
        common.validate_records(records, folds[0]["rows"])
        results[model_id] = common.grouped_metrics(records, config)
        if model_id != "yolov8n":
            results[model_id]["conditional_classifier"] = (
                hybrid.shared.metrics.grouped_metrics(conditional) if conditional else None
            )
            results[model_id]["conditional_classifier_denominator"] = len(conditional)
            results[model_id]["conditional_classifier_excluded_misses"] = len(records) - len(conditional)
        write_json(OUT / "results" / model_id / "predictions.json", records)
        write_json(OUT / "results" / model_id / "metrics.json", results[model_id])
    report = {
        "models": results,
        "training": epochs,
        "scientific_decision": "PENDING",
        "automatic_winner": None,
        "population": 3242,
        "outer_folds": 5,
        "guardrails": {m: common.safeguards(results["yolov8n"], results[m], config) for m in fine_tuning.MODELS},
        "claim_boundary": config["claim_boundary"],
        "historical_results_are_context_only": True,
    }
    write_json(OUT / "comparison.json", report)
    lines = [
        "# Comparación nueva: los cinco ortomosaicos",
        "",
        "3.242 edificios evaluados una vez por sistema; semilla17. Época elegida exclusivamente en otro ortomosaico.",
        "",
        "| Sistema | Macro F1 | F1 ponderado | Recall grave | Graves omitidos | Falsas alertas graves | Cobertura |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id in MODELS:
        p = results[model_id]["pooled"]
        lines.append(
            f"| {model_id} | {p['macro_f1']:.4f} | {p['weighted_f1']:.4f} | "
            f"{p['combined_major_destroyed_recall']:.4f} | {p['dangerous_false_negative_count']} | "
            f"{p['severe_false_positive_alerts_total']} | {p['building_coverage']:.4f} |"
        )
    lines += [
        "",
        "comparison.json contiene métricas por ortomosaico, evento, clase y modalidad, matriz de "
        "confusión, calibración, IoU, Dice, épocas y salvaguardas.",
        "Una semilla; decisión PENDING. La geometría de los tres sistemas procede del mismo YOLO. Laura "
        "sigue reservado.",
        "Los resultados antiguos entrenaban con cuatro fuentes y época30 fija: sirven de contexto, pero "
        "no permiten atribuir un cambio solo a la parada anticipada.",
        "Se usan recortes existentes centrados en anotaciones; no es inferencia de los rásteres completos.",
        "",
    ]
    report_path = OUT / "resultado_es.md"
    report_path.write_text("\n".join(lines))
    return report_path
