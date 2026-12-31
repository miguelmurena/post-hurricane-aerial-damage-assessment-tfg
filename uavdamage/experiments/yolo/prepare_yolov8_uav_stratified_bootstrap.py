#!/usr/bin/env python3
"""Prepare reproducible bootstrap bags and audit loaders; never train or infer."""
from __future__ import annotations

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
import gc
import gzip
import html
import json
import os
import subprocess
from collections import Counter
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

logger = get_logger(__name__)

OUT = ROOT / "outputs/local_context/yolov8_uav_stratified_bootstrap"
CONFIG = ROOT / "configs/yolov8_uav_stratified_bootstrap.json"


def configure_offline():
    (OUT / "runtime_settings").mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(OUT / "runtime_settings")
    os.environ["MPLCONFIGDIR"] = str(OUT / "matplotlib_cache")


from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as qa
from uavdamage.experiments.yolo.yolov8_uav_stratified_bootstrap import (
    MEMBER_SEEDS, VERSION, build_index_loader, build_schedule, preparation_gate,
    require, sequence_hash as sequence_hash, summarize,
)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def validate_config(config):
    preparation_gate(config)
    for key in ("reference_config", "reference_preparation"):
        require(qa.sha256_file(ROOT / config[key]) == config[key + "_sha256"], "Frozen reference changed")
    old = qa.read_json(ROOT / config["reference_config"])
    for key in ("training", "evaluation", "environment", "weights"):
        require(config[key] == old[key], f"Frozen {key} differs from ordinary control")
    require(config["local_output_root"] == OUT.relative_to(ROOT).as_posix(), "Unexpected output root")
    return old


class IdentityDataset:
    """Deliberately reverse the dataset index to exercise ID-based remapping."""
    def __init__(self, sample_ids):
        self.ids = tuple(reversed(sample_ids))
        self.im_files = [f"{sid}.png" for sid in self.ids]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self.ids[index]

    @staticmethod
    def collate_fn(batch):
        return batch


def audit_index_loader(schedule):
    loader = build_index_loader(schedule, IdentityDataset(schedule.sample_ids))
    n = len(schedule.sample_ids)
    sizes = [16] * (n // 16) + ([n % 16] if n % 16 else [])
    batches = 0
    try:
        for expected in schedule.epochs:
            actual = list(loader)
            require([len(b) for b in actual] == sizes, "Partial-batch budget changed")
            require(tuple(chain.from_iterable(actual)) == expected, "Frozen bootstrap stream changed")
            batches += len(actual)
        require(loader.sampler.next_epoch == len(schedule.epochs), "Epoch budget changed")
    finally:
        loader.close()
    return {"status": "PASS", "epochs": len(schedule.epochs), "batches": batches,
            "presentations": n * len(schedule.epochs), "bit_exact_replay": True,
            "real_loader": "Ultralytics InfiniteDataLoader", "image_reads": 0,
            "models_loaded": 0, "optimizer_steps_executed": 0}


def audit_image_loader(config, fold, reference, schedule):
    """Use the real TRAIN/VAL pipeline, without constructing a model/optimizer."""
    import torch
    import yaml
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.torch_utils import init_seeds
    from uavdamage.experiments.yolo.orthomosaic import run_yolov8_uav_orthomosaic_resampling_seed17 as legacy
    from uavdamage.experiments.yolo.yolov8_uav_bootstrap_trainer import trainer_class
    from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import assert_control_arguments
    from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer

    resolved = legacy.run_config(config, fold, "control")
    resolved["training"]["seed"] = schedule.member_seed
    resolved["training"]["run_name"] = f"{fold['fold_id']}__bootstrap__seed{schedule.member_seed}"
    args_dict = legacy.shared.training_arguments(resolved, OUT / "unexecuted" / resolved["training"]["run_name"])
    args_dict.update(task="segment", mode="train", model=str(ROOT / config["weights"]["local_path"]))
    args = get_cfg(overrides=args_dict)
    # This is an explicit proposal for a same-seed ordinary control, not evidence
    # that seed29/43 controls exist. Optimizer-auto resolves this field to zero.
    expected = dict(reference["training"]["resolved_training_arguments"], seed=schedule.member_seed)
    assert_control_arguments(dict(vars(args), warmup_bias_lr=0.), expected)
    cls = trainer_class(schedule, expected)
    require(cls.get_model is ValiditySegmentationTrainer.get_model, "Model/loss construction overridden")
    data = yaml.safe_load((ROOT / fold["dataset_yaml"]).read_text())
    data.update(nc=4, channels=3)

    def load(trainer_type, mode):
        init_seeds(schedule.member_seed, deterministic=True)
        trainer = object.__new__(trainer_type)
        trainer.args, trainer.data = args, data
        trainer.model = SimpleNamespace(stride=torch.tensor([32]))
        trainer.device, trainer.epoch = torch.device("cpu"), 0
        loader = trainer.get_dataloader(str(Path(data["path"]) / data[mode]), 16, -1, mode)
        try:
            population = tuple(Path(p).stem for p in loader.dataset.im_files)
            raw_batch = next(iter(loader))
            raw_image = raw_batch["img"].clone()
            # During scientific validation the framework uses its validator,
            # not this trainer's TRAIN trace hook. Compare the unchanged dataset
            # batch with common RGB normalization here, without claiming a
            # model/validator forward pass has been exercised.
            batch = (trainer.preprocess_batch(raw_batch) if mode == "train"
                     else ValiditySegmentationTrainer.preprocess_batch(trainer, raw_batch))
            require(torch.equal(batch["img"], raw_image.float()/255), "RGB normalization changed")
            require("validity_masks" in batch, "Alpha validity missing")
            if mode == "train":
                require(set(population) == set(schedule.sample_ids), "TRAIN population differs")
                require(tuple(Path(p).stem for p in batch["im_file"]) == schedule.epochs[0][:16],
                        "Actual first training batch changed")
                require(trainer.bootstrap_trace.batch_count == 1, "Runtime trace dispatch missing")
            else:
                require(tuple(loader.sampler) == tuple(range(len(population))), "Validation sampler changed")
            return batch, population
        finally:
            loader.close()

    load(cls, "train")
    control_val, control_population = load(ValiditySegmentationTrainer, "val")
    bootstrap_val, bootstrap_population = load(cls, "val")
    require(control_population == bootstrap_population, "Validation population/order changed")
    require(control_val.keys() == bootstrap_val.keys(), "Validation fields changed")
    for key in control_val:
        a, b = control_val[key], bootstrap_val[key]
        require(torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b, f"Validation batch differs: {key}")
    return {"status": "PASS", "member_seed": schedule.member_seed,
            "paired_control_arguments_match_except_explicit_seed_and_output_paths": True,
            "paired_control_exists": schedule.member_seed == 17,
            "train_first_batch_matches_fixed_bag": True, "RGB_div_255_exact": True,
            "alpha_masks_preserved": True, "validation_first_batch_bit_exact": True,
            "validation_population": len(control_population), "validation_sampler_exact": True,
            "original_model_factory_unchanged": True, "models_loaded": 0,
            "scientific_epochs_started": 0, "optimizer_steps_executed": 0,
            "limitation": (
                "First image batch only; full image stream and optimizer hook must be observed during "
                "authorized training."
            )}


def write_visual_report(base_path, schedules):
    selection_path = ROOT / "outputs/local_context/yolov8_uav_severe_positive_seed17/control_visual_selection.json"
    selection = qa.read_json(selection_path)
    require(len(selection["rows"]) == 50 and selection["anchor_count"] == 45, "Representative sample set changed")
    base = {r["sample_id"]: r for r in qa.read_csv(base_path)}
    panels, records = [], []
    counts = {(fid, seed): Counter(s.bag) for (fid, seed), s in schedules.items()}
    for sample in selection["rows"]:
        sid = sample["sample_id"]
        row = base[sid]
        image = (base_path.parent / row["image_path"]).resolve()
        require(image.is_relative_to(base_path.parent.resolve()), "Representative image outside approved root")
        require(qa.sha256_file(image) == row["image_file_sha256"], "Representative image changed")
        membership = []
        cells = []
        for fid in sorted({key[0] for key in schedules}):
            held_out = sid not in schedules[fid, 17].sample_ids
            values = [counts[fid, seed][sid] for seed in MEMBER_SEEDS]
            require(not held_out or values == [0, 0, 0], "Held-out image leaked into a bootstrap")
            membership.append({"fold": fid, "role": "VALIDATION" if held_out else "TRAIN", "draws": values})
            cells.append(
                f"<tr><td>{html.escape(fid)}</td><td>"
                f"{'Evaluación: excluido' if held_out else ' / '.join(map(str, values))}</td></tr>"
            )
        records.append({"sample_id": sid, "image_sha256": row["image_file_sha256"], "memberships": membership})
        panels.append(
            f'<article><img src="{html.escape(image.as_uri(), quote=True)}" width="160" height="160" '
            f'alt="Recorte R160 original"><div><b>{html.escape(row["label"])}</b><table><tr><th>Partición</th>'
            f'<th>Repeticiones: 17 / 29 / 43</th></tr>{"".join(cells)}</table></div></article>'
        )
    page = (
        '<!doctype html><html lang="es"><meta charset="utf-8"><title>Bootstrap: muestras de '
        'entrenamiento</title><style>body{font:16px system-ui;max-width:1000px;margin:32px '
        'auto;background:#fafafa;color:#17212b}article{display:flex;gap:24px;padding:20px;margin:16px '
        '0;background:white;border:1px solid '
        '#ccd4da;break-inside:avoid}img{image-rendering:auto}td,th{padding:4px '
        '12px;text-align:left}p{line-height:1.6}</style><h1>Bootstrap: las mismas 50 imágenes</h1><p>Se '
        'conservan los recortes, las etiquetas y el tratamiento de alfa. Los números indican cuántas '
        'veces entra cada edificio en la muestra fija de cada modelo. Las cantidades se mantienen '
        'durante sus 30 épocas. Cero significa que no se seleccionó; los edificios de evaluación quedan '
        'excluidos. No hay predicciones nuevas ni resultados de entrenamiento.</p>'
    ) + ''.join(panels) + '</html>'
    (OUT / "muestras_bootstrap.html").write_text(page)
    evidence = {"selection_sha256": qa.sha256_file(selection_path), "same_representative_samples": 50,
                "image_hashes_unchanged": True, "new_predictions": False, "records": records}
    write_json(OUT / "visual_membership_audit.json", evidence)
    return {k: v for k, v in evidence.items() if k != "records"}


def _preparation_sources():
    """Return the implementation and test paths covered by the preparation hashes."""
    sources = [
        CONFIG,
        Path(__file__),
        ROOT / "uavdamage/experiments/yolo/yolov8_uav_stratified_bootstrap.py",
        ROOT / "uavdamage/experiments/yolo/yolov8_uav_bootstrap_trainer.py",
        ROOT / "tests/test_yolov8_uav_stratified_bootstrap.py",
        ROOT / "uavdamage/experiments/yolo/yolov8_uav_repeat_factor_sampling.py",
        ROOT / "uavdamage/experiments/yolo/yolov8_uav_repeat_factor_trainer.py",
        ROOT / "uavdamage/validity/yolov8_uav_validity.py",
        ROOT / "uavdamage/experiments/yolo/prepare_yolov8_uav_repeat_factor_seed17.py",
    ]
    return sources


def _log_preparation(report):
    """Display verification counts, estimated costs and readiness without starting training."""
    logger.info(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "status",
                    "unique_input_files_verified",
                    "original_target_masks_verified",
                    "cost_estimate_training_hours",
                    "execution_ready",
                )
            },
            indent=2,
        )
    )


def main():
    require(subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
            == "miguel/uav-preprocessing", "Unexpected branch; no automatic switch")
    config = qa.read_json(CONFIG)
    old = validate_config(config)
    configure_offline()
    from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
    from uavdamage.experiments.yolo.prepare_yolov8_uav_repeat_factor_seed17 import check_budget_against_numpy
    yolo_baseline.validate_environment(config, yolo_baseline.environment_record(config))
    require(
        qa.sha256_file(ROOT / old["environment"]["lock_file"]) == old["environment"]["lock_file_sha256"],
        "Lock changed",
    )
    require(
        qa.sha256_file(ROOT / old["weights"]["local_path"]) == old["weights"]["sha256"],
        "Pretrained checkpoint changed",
    )
    prep = qa.read_json(ROOT / config["reference_preparation"])
    _, isolation = qa.validate_split(old, prep)
    require(len(prep["folds"]) == 5, "Five strict folds required")
    registration = qa.read_json(
        ROOT / "outputs/local_context/yolov8_uav_repeat_factor_seed17/runtime_registration.json"
    )
    for path, digest in registration["source_hashes"].items():
        require(qa.sha256_file(ROOT / path) == digest, f"Historical RFS evidence changed: {path}")
    prior_audit = qa.read_json(ROOT / "outputs/local_context/yolov8_uav_repeat_factor_seed17/proposal_audit.json")
    for path, digest in prior_audit["source_hashes"].items():
        require(qa.sha256_file(ROOT / path) == digest, f"Historical preparation dependency changed: {path}")
    base_path = ROOT / old["base_r160_manifest"]
    require(qa.sha256_file(base_path) == old["expected_base_r160_manifest_sha256"], "Base manifest changed")
    base_root = base_path.parent.resolve()
    validation = qa.read_json(qa.VALIDATION_PATH)
    require(validation["status"] == "PASS", "Reference validation failed")
    prediction_hashes = {r["run_id"]: r["sha256"] for r in validation["prediction_records"]}
    assets, folds, schedules = {}, [], {}
    target_count = 0
    for fold in prep["folds"]:
        fid = fold["fold_id"]
        logger.info(f"Preparing samples and checking loading without training: {fid}", extra={"flush": True})
        manifest = ROOT / fold["materialized_manifest"]
        all_rows = qa.read_csv(manifest)
        for row in all_rows:
            require("laura" not in (row["event"] + row["source_file"]).lower(), "Final event referenced")
            for field, digest_key in (
                ("image_path", "image_file_sha256"),
                ("label_path", "label_sha256"),
                ("validity_path", "validity_sha256"),
            ):
                path = (manifest.parent / row[field]).resolve()
                require(path.is_relative_to(base_root), "Asset outside approved R160 inputs")
                if path not in assets:
                    assets[path] = qa.sha256_file(path)
                require(assets[path] == row[digest_key], "Input asset changed")
        require(qa.sha256_file(ROOT / fold["dataset_yaml"]) == fold["dataset_yaml_sha256"], "Dataset YAML changed")
        target_root = ROOT / fold["fold_root"] / "evaluation_targets"
        require(
            qa.read_json(target_root / "summary.json") == fold["evaluation_target_summary"], "Targets summary changed"
        )
        for target in fold["evaluation_target_summary"]["records"]:
            require(
                qa.sha256_file(target_root / f"{target['sample_id']}.png") == target["mask_sha256"],
                "Original target changed",
            )
            target_count += 1
        rid = f"{fid}__control__seed17"
        refpath = ROOT / old["local_output_root"] / "runs" / rid / "fixed_evaluation_summary.json"
        reference = qa.read_json(refpath)
        require(
            qa.sha256_file(Path(reference["prediction_record"])) == prediction_hashes[rid],
            "Control predictions changed",
        )
        require(
            qa.sha256_file(Path(reference["checkpoint_path"])) == reference["checkpoint_sha256"],
            "Control checkpoint changed",
        )
        require(
            reference["checkpoint_epoch"] == 30 and reference["confidence_threshold"] == 0.5,
            "Control evaluation differs",
        )
        training = reference["training"]
        require(training["status"] == "PASS" and training["epochs_completed"] == 30
                and len(training["timing"]["train_epoch_seconds"]) == 30, "Incomplete/replayed control")
        require(qa.sha256_file(Path(training["results_csv"])) == training["results_csv_sha256"], "Control log changed")
        rows = [r for r in all_rows if r["future_split"] == "TRAIN"]
        members = []
        for seed in MEMBER_SEEDS:
            schedule = build_schedule(rows, fold["held_out_source"], seed=seed)
            schedules[fid, seed] = schedule
            summary = summarize(schedule, rows)
            budget = check_budget_against_numpy(len(rows), training["resolved_training_arguments"])
            require(summary["budget"] == budget, "Optimizer budget differs")
            index_audit = audit_index_loader(schedule)
            require(index_audit["batches"] == budget["total_batches"], "Actual index batch count differs")
            image_audit = audit_image_loader(config, fold, reference, schedule)
            indices = {sid: i for i, sid in enumerate(schedule.sample_ids)}
            payload = {"protocol_version": VERSION, "member_seed": seed,
                       "sample_ids": schedule.sample_ids, "bag_indices": [indices[s] for s in schedule.bag],
                       "epoch_indices": [[indices[s] for s in e] for e in schedule.epochs],
                       "bag_sha256": summary["bag_sha256"], "stream_sha256": summary["stream_sha256"]}
            folder = OUT / "samples" / fid / f"seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            schedule_path = folder / "schedule.json.gz"
            packed = gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0)
            if schedule_path.exists():
                require(schedule_path.read_bytes() == packed, "Existing prepared schedule differs; do not overwrite")
            else:
                schedule_path.write_bytes(packed)
            member = {"seed": seed, "schedule": summary, "index_loader_audit": index_audit,
                      "image_loader_audit": image_audit, "schedule_path": schedule_path.relative_to(ROOT).as_posix(),
                      "schedule_file_sha256": qa.sha256_file(schedule_path), "training_authorized": False}
            write_json(folder / "profile.json", member)
            members.append(member)
            gc.collect()
        union = set().union(*(set(schedules[fid, seed].bag) for seed in MEMBER_SEEDS))
        folds.append({"fold_id": fid, "held_out_source": fold["held_out_source"],
                      "train_rows": len(rows), "validation_rows": fold["validation_rows"],
                      "manifest_sha256": qa.sha256_file(manifest), "members": members,
                      "three_bag_union_unique": len(union), "three_bag_union_fraction": len(union)/len(rows),
                      "control_summary_sha256": qa.sha256_file(refpath),
                      "control_checkpoint_sha256": reference["checkpoint_sha256"],
                      "historical_control_minutes": training["timing"]["total_wall_minutes"]})
    visual = write_visual_report(base_path, schedules)
    five_minutes = sum(f["historical_control_minutes"] for f in folds)
    sources = _preparation_sources()
    report = {"status": "PASS_PREPARATION_ONLY", "scientific_decision": "PENDING", "execution_ready": False,
              "source_hashes": {p.relative_to(ROOT).as_posix(): qa.sha256_file(p) for p in sources},
              "unique_input_files_verified": len(assets), "original_target_masks_verified": target_count,
              "historical_source_hashes_verified": len(registration["source_hashes"]),
              "historical_preparation_hashes_verified": len(prior_audit["source_hashes"]),
              "folds": folds, "isolation": isolation, "visual_evidence": visual,
              "cost_estimate_training_hours": {"five_run_pilot": five_minutes/60,
                                               "fifteen_bootstrap_runs": five_minutes*3/60,
                                               "matched_ensembles_twenty_five_new_runs": five_minutes*5/60},
              "cost_limitation": (
                  "Historical ordinary training wall time only; evaluation, bootstrap overhead and "
                  "ensemble overhead not measured."
              ),
              "models_loaded": 0, "scientific_epochs_started": 0, "new_inference_calls": 0,
              "external_accesses": 0, "final_event_source_reads": 0,
              "next_gate": config["required_before_execution"]}
    write_json(OUT / "preparation_audit.json", report)
    _log_preparation(report)


if __name__ == "__main__":
    main()
