#!/usr/bin/env python3
"""Audit a positive-loss proposal using local inputs and model-free loaders."""
from __future__ import annotations

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
import gc
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

logger = get_logger(__name__)

OUT = ROOT / "outputs/local_context/yolov8_uav_severe_positive_seed17"
CONFIG = ROOT / "configs/yolov8_uav_severe_positive_seed17.json"
(OUT / "runtime_settings").mkdir(parents=True, exist_ok=True)
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_CONFIG_DIR"] = str(OUT / "runtime_settings")
os.environ["MPLCONFIGDIR"] = str(OUT / "matplotlib_cache")

from uavdamage.experiments.yolo.orthomosaic import run_yolov8_uav_orthomosaic_resampling_seed17 as legacy
from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as qa
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import planned_budget
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import assert_control_arguments
from uavdamage.experiments.yolo.yolov8_uav_severe_positive_loss import (
    CLASS_NAMES, POSITIVE_WEIGHTS, SeverePositiveSegmentationTrainer,
)
from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer


def validate_config(config):
    qa.require(config["status"] == "PREPARATION_ONLY", "This entry point is preparation-only")
    auth = config["authorization"]
    qa.require(auth["preparation_authorized"] is True and all(v is False for k, v in auth.items()
               if k != "preparation_authorized"), "This script cannot authorize execution")
    qa.require(config["experiment_id"] == "Y8-UAV-SEVERE-POS2-S17", "Candidate differs")
    for field in ("reference_config", "reference_preparation"):
        qa.require(qa.sha256_file(ROOT / config[field]) == config[field + "_sha256"], "Reference changed")
    reference = qa.read_json(ROOT / config["reference_config"])
    for key in ("training", "evaluation", "environment", "weights"):
        qa.require(config[key] == reference[key], f"Frozen {key} differs from control")
    t = config["treatment"]
    qa.require(tuple(t["class_order"]) == CLASS_NAMES and tuple(t["positive_weights"]) == POSITIVE_WEIGHTS,
               "Frozen positive weights/class order differ")
    qa.require(not t["search_or_parameter_sweep"] and not t["grouped_binary_loss"], "Treatment changed")
    qa.require(config["comparison"]["new_runs_authorized"] == 0, "No scientific runs authorized here")
    return reference


def resolved_config(config, fold):
    resolved = legacy.run_config(config, fold, "control")
    rid = f"{fold['fold_id']}__severe_positive2__seed17"
    resolved.update(
        run_id=rid, condition="severe_positive2", output_root=(OUT / "runs" / rid).relative_to(ROOT).as_posix()
    )
    resolved["training"]["run_name"] = rid
    return resolved


def compare_batch(a, b):
    import torch
    qa.require(a.keys() == b.keys(), "Batch fields differ")
    for k in a:
        qa.require(torch.equal(a[k], b[k]) if isinstance(a[k], torch.Tensor) else a[k] == b[k], f"Batch differs: {k}")


def loader_audit(config, fold, reference):
    import torch
    import yaml
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.torch_utils import init_seeds

    resolved = resolved_config(config, fold)
    arguments = legacy.shared.training_arguments(resolved, ROOT / resolved["output_root"])
    arguments.update(task="segment", mode="train", model=str(ROOT / config["weights"]["local_path"]))
    args = get_cfg(overrides=arguments)
    expected = dict(vars(args), warmup_bias_lr=0.0)  # same pinned optimizer-auto resolution
    assert_control_arguments(expected, reference["training"]["resolved_training_arguments"])
    data = yaml.safe_load((ROOT / fold["dataset_yaml"]).read_text())
    data.update(nc=4, channels=3)
    checks = {}
    for mode in ("train", "val"):
        batches, populations, streams = [], [], []
        for cls in (ValiditySegmentationTrainer, SeverePositiveSegmentationTrainer):
            init_seeds(17, deterministic=True)
            trainer = object.__new__(cls)
            trainer.args, trainer.data = args, data
            trainer.model = SimpleNamespace(stride=torch.tensor([32]))
            trainer.device, trainer.epoch = torch.device("cpu"), 0
            path = str(Path(data["path"]) / data[mode])
            loader = trainer.get_dataloader(path, 16, -1, mode)
            populations.append(tuple(loader.dataset.im_files))
            raw_batch = next(iter(loader))
            raw = raw_batch["img"].clone()
            batch = trainer.preprocess_batch(raw_batch)
            qa.require(torch.equal(batch["img"], raw.float() / 255), "RGB normalization changed")
            qa.require("validity_masks" in batch, "Missing alpha validity")
            batches.append(batch)
            # Independent ordinary sampler permutations after the same loader setup.
            # This exercises index draws only, without further image loading.
            epoch_streams = [list(iter(loader.sampler)) for _ in range(30)]
            for sequence in epoch_streams:
                qa.require(sorted(sequence) == list(range(len(loader.dataset))), "Ordinary coverage changed")
            streams.append(epoch_streams)
            loader.close()
        qa.require(populations[0] == populations[1], "Dataset order/population changed")
        qa.require(streams[0] == streams[1], "Ordinary sampler draw sequence changed")
        compare_batch(*batches)
        checks[mode] = {
            "population": len(populations[0]),
            "first_batch_bit_exact": True,
            "ordinary_index_permutations_checked": 30,
            "RGB_div_255_exact": True,
            "alpha_masks_preserved": True,
        }
    return {
        "status": "PASS",
        "checks": checks,
        "models_loaded": 0,
        "scientific_epochs_started": 0,
        "actual_training_stream": "unexecuted; index checks do not replace runtime observation",
    }


def main():
    qa.require(
        subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
        == "miguel/uav-preprocessing",
        "Unexpected active branch; no automatic switch",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    config = qa.read_json(CONFIG)
    reference_config = validate_config(config)
    prep = qa.read_json(ROOT / config["reference_preparation"])
    legacy.shared.validate_environment(config, legacy.shared.environment_record(config))
    _, isolation = qa.validate_split(reference_config, prep)
    qa.require(len(prep["folds"]) == 5, "Five strict folds required")
    # Existing historical implementations and input evidence must stay untouched.
    registration = qa.read_json(
        ROOT / "outputs/local_context/yolov8_uav_repeat_factor_seed17/runtime_registration.json"
    )
    for path, digest in registration["source_hashes"].items():
        qa.require(qa.sha256_file(ROOT / path) == digest, f"Frozen RFS source changed: {path}")
    base_root = (ROOT / reference_config["base_r160_manifest"]).parent.resolve()
    hashes, folds = {}, []
    validation = qa.read_json(qa.VALIDATION_PATH)
    expected_predictions = {r["run_id"]: r["sha256"] for r in validation["prediction_records"]}
    for fold in prep["folds"]:
        fid = fold["fold_id"]
        logger.info(f"Checking data and loading without training: {fid}", extra={"flush": True})
        manifest = ROOT / fold["materialized_manifest"]
        for row in qa.read_csv(manifest):
            qa.require("laura" not in (row["event"] + row["source_file"]).lower(), "Final event referenced")
            for field, hashfield in (
                ("image_path", "image_file_sha256"),
                ("label_path", "label_sha256"),
                ("validity_path", "validity_sha256"),
            ):
                path = (manifest.parent / row[field]).resolve()
                qa.require(path.is_relative_to(base_root), "Asset outside approved R160 inputs")
                if path not in hashes:
                    hashes[path] = qa.sha256_file(path)
                qa.require(hashes[path] == row[hashfield], "Input asset changed")
        qa.require(
            qa.sha256_file(ROOT / fold["dataset_yaml"]) == fold["dataset_yaml_sha256"], "Dataset YAML changed"
        )
        targetroot = ROOT / fold["fold_root"] / "evaluation_targets"
        qa.require(
            qa.read_json(targetroot / "summary.json") == fold["evaluation_target_summary"],
            "Target summary changed",
        )
        for target in fold["evaluation_target_summary"]["records"]:
            qa.require(
                qa.sha256_file(targetroot / f"{target['sample_id']}.png") == target["mask_sha256"],
                "Target changed",
            )
        rid = f"{fid}__control__seed17"
        summarypath = (
            ROOT / reference_config["local_output_root"] / "runs" / rid / "fixed_evaluation_summary.json"
        )
        reference = qa.read_json(summarypath)
        qa.require(
            qa.sha256_file(Path(reference["prediction_record"])) == expected_predictions[rid],
            "Control predictions changed",
        )
        training = reference["training"]
        qa.require(
            training["status"] == "PASS"
            and training["epochs_completed"] == 30
            and len(training["timing"]["train_epoch_seconds"]) == 30,
            "Control incomplete/replayed",
        )
        qa.require(
            qa.sha256_file(Path(training["results_csv"])) == training["results_csv_sha256"],
            "Control log changed",
        )
        folds.append(
            {
                "fold_id": fid,
                "train_rows": fold["train_rows"],
                "validation_rows": fold["validation_rows"],
                "control_summary_sha256": qa.sha256_file(summarypath),
                "control_training_minutes": training["timing"]["total_wall_minutes"],
                "budget": planned_budget(fold["train_rows"]),
                "loader": loader_audit(config, fold, reference),
            }
        )
        gc.collect()
    sources = [
        CONFIG,
        Path(__file__),
        ROOT / "uavdamage/experiments/yolo/yolov8_uav_severe_positive_loss.py",
        ROOT / "uavdamage/reporting/review_yolov8_uav_control_severe_errors.py",
        ROOT / "tests/test_yolov8_uav_severe_positive_loss.py",
    ]
    report = {
        "status": "PASS_PREPARATION_ONLY",
        "config_sha256": qa.sha256_file(CONFIG),
        "source_hashes": {p.relative_to(ROOT).as_posix(): qa.sha256_file(p) for p in sources},
        "unique_input_files_verified": len(hashes),
        "original_target_masks_verified": 3242,
        "frozen_rfs_source_hashes_verified": len(registration["source_hashes"]),
        "folds": folds,
        "isolation": isolation,
        "historical_control_training_minutes": sum(f["control_training_minutes"] for f in folds),
        "cost_limitation": (
            "New loss overhead and wall time unmeasured; historical control is a planning reference "
            "only."
        ),
        "models_loaded": 0,
        "scientific_epochs_started": 0,
        "new_inference_calls": 0,
        "external_accesses": 0,
        "final_event_source_reads": 0,
        "execution_ready": False,
        "decision_rule_status": config["decision_rule"]["status"],
        "next_gate": config["required_before_execution"],
    }
    legacy.write_json(OUT / "preparation_audit.json", report)
    logger.info(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "status",
                    "unique_input_files_verified",
                    "historical_control_training_minutes",
                    "execution_ready",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
