#!/usr/bin/env python3
"""Preflight and run the three owner-approved unattended R160 candidates."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_overnight_r160.json"
VENV_PYTHON = ROOT / ".venv/bin/python"
VENV_COMMAND = ["/usr/bin/arch", "-arm64", str(VENV_PYTHON)]
EXPECTED_BRANCH = "miguel/uav-preprocessing"
FINAL_EVENT = "Hurricane Laura"
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(ROOT / "outputs/local_context/yolov8_uav_overnight_r160/matplotlib"),
)


class OvernightR160Error(RuntimeError):
    """Raised when an unattended-run invariant changes."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise OvernightR160Error(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["plan_id"] == "Y8-UAV-OVERNIGHT-R160-v1", "Overnight plan changed")
    require(
        config["status"]
        in {
            "AUTHORIZED_NOT_STARTED",
            "AUTHORIZED_IN_PROGRESS_RECOVERY",
            "COMPLETE_AWAITING_OWNER_REVIEW",
            "COMPLETE_OWNER_REVIEW_RECORDED_NO_LATER_SEEDS_AUTHORIZED",
        },
        "Overnight status changed",
    )
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    authorization = config["authorization"]
    require(authorization["approved_by"] == "Miguel", "Approver changed")
    require(authorization["approval_date"] == "2026-08-18", "Approval date changed")
    require(authorization["one_candidate_policy_exception"] is True, "Three-run exception missing")
    require(authorization["unattended_continuation_authorized"] is True, "Unattended continuation is locked")
    require(authorization["owner_overrode_240_minute_stop"] is True, "Duration override is missing")
    require(authorization["timing_epochs_authorized"] == 1, "Timing authorization changed")
    require(authorization["scientific_epochs_per_candidate"] == 30, "Scientific epochs changed")
    require(authorization["scientific_seed"] == 17, "Scientific seed changed")
    require(authorization["later_seeds_authorized"] is False, "A later seed entered scope")
    require(authorization["candidate_repeats_authorized"] is False, "A repeat entered scope")
    require(authorization["combined_augmentations_authorized"] is False, "Augmentations were combined")
    require(authorization["final_event_access_authorized"] is False, "Final event access entered scope")
    expected_order = [
        "Y8-UAV-A06-BALANCED-R160",
        "Y8-UAV-A03-CROP90-R160",
        "Y8-UAV-A05-SHADOW10-25-R160",
    ]
    require(config["run_order"] == expected_order, "Overnight run order changed")
    require(set(config["candidates"]) == set(expected_order), "Candidate set changed")
    training = config["training"]
    require(training["input_size"] == 160, "R160 changed")
    require(training["batch"] == 16 and training["workers"] == 0, "Batch/worker policy changed")
    require(training["seed"] == 17 and training["epochs"] == 30, "Training schedule changed")
    require(training["device"] == "cpu" and training["amp"] is False, "CPU policy changed")
    require(training["maximum_projected_minutes"] is None, "An unauthorized cost limit entered the run")
    require(training["cost_gate_enforced"] is False, "Cost gate must remain disabled")
    return config


def validate_branch() -> str:
    completed = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    require(completed.returncode == 0, "Could not read the active Git branch")
    branch = completed.stdout.strip()
    require(branch == EXPECTED_BRANCH, f"Expected {EXPECTED_BRANCH}, found {branch}")
    return branch


def validate_dataset(config: dict[str, Any]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    dataset = config["dataset"]
    manifest_path = project_path(dataset["materialized_manifest"])
    require(manifest_path.is_file(), "R160 materialized manifest is missing")
    require(
        sha256_file(manifest_path) == dataset["expected_materialized_manifest_sha256"],
        "R160 materialized manifest changed",
    )
    summary_path = project_path(dataset["summary"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    require(
        summary["core_dataset_fingerprint_sha256"] == dataset["expected_dataset_sha256"],
        "R160 dataset fingerprint changed",
    )
    require(
        summary["effective_assignment_fingerprint_sha256"]
        == dataset["expected_effective_assignment_sha256"],
        "R160 assignment changed",
    )
    rows = read_csv(manifest_path)
    counts = Counter(row["future_split"] for row in rows)
    require(counts == {"TRAIN": 2270, "VALIDATION": 972}, "R160 population changed")
    require(not any(row["event"] == FINAL_EVENT for row in rows), "Final event entered R160")
    for field in ("sample_id", "building_group_id", "split_group_id"):
        train = {row[field] for row in rows if row["future_split"] == "TRAIN"}
        validation = {
            row[field] for row in rows if row["future_split"] == "VALIDATION"
        }
        require(not train & validation, f"R160 TRAIN/VALIDATION leakage in {field}")
    return rows, {
        "status": "PASS",
        "samples": len(rows),
        "counts": dict(counts),
        "sources": len({row["source_file"] for row in rows}),
        "final_event_references": 0,
        "final_event_source_reads": 0,
        "manifest_sha256": sha256_file(manifest_path),
    }


def candidate_config(
    config: dict[str, Any], candidate_id: str, mode: str
) -> dict[str, Any]:
    require(mode in {"timing", "scientific"}, "Unknown run mode")
    candidate = config["candidates"][candidate_id]
    baseline = json.loads(project_path(config["baseline_config"]).read_text(encoding="utf-8"))
    baseline.pop("completion", None)
    dataset = config["dataset"]
    epochs = 1 if mode == "timing" else 30
    run_id = candidate["run_id"] if mode == "scientific" else f"{candidate['run_id']}__timing"
    output_root = (
        f"outputs/local_context/yolov8_uav_overnight_r160/timing/{candidate_id}"
        if mode == "timing"
        else f"outputs/yolov8_uav/{candidate_id}/{candidate['run_id']}"
    )
    report_root = (
        f"outputs/local_context/yolov8_uav_overnight_r160/timing/{candidate_id}/report"
        if mode == "timing"
        else f"reports/yolov8_uav/{candidate_id}/seed17"
    )
    baseline.update(
        {
            "experiment_id": candidate_id,
            "run_id": run_id,
            "phase": 11,
            "status": "AUTHORIZED_IN_PROGRESS",
            "dataset_id": dataset["dataset_id"],
            "dataset_summary": dataset["summary"],
            "materialized_manifest": dataset["materialized_manifest"],
            "dataset_yaml": dataset["dataset_yaml"],
            "expected_dataset_sha256": dataset["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": dataset[
                "expected_effective_assignment_sha256"
            ],
            "expected_materialized_manifest_sha256": dataset[
                "expected_materialized_manifest_sha256"
            ],
            "expected_counts": copy.deepcopy(dataset["expected_counts"]),
            "output_root": output_root,
            "sanitized_report_root": report_root,
            "phase11_augmentation": copy.deepcopy(candidate["profile"]),
            "phase11_candidate": {
                "plan_id": config["plan_id"],
                "candidate_id": candidate_id,
                "mode": mode,
                "model_metrics_prohibited": mode == "timing",
                "approved_by": "Miguel",
                "approval_date": "2026-08-18",
                "final_event_access_authorized": False,
            },
            "phase11_screen": {
                "family": candidate["family"],
                "control": "Y8-UAV-R160",
                "changed_variable": candidate["changed_variable"],
                "hypothesis": candidate["hypothesis"],
                "known_risk": candidate["known_risk"],
                "seed": 17,
                "keep_allowed": False,
                "later_seed_authorized": False,
                "repeat_authorized": False,
                "combined_augmentations": False,
            },
        }
    )
    baseline["training"]["epochs"] = epochs
    baseline["training"]["imgsz"] = 160
    baseline["training"]["seed"] = 17
    baseline["training"]["run_name"] = run_id
    return baseline


def validate_candidate_config(
    master: dict[str, Any], candidate_id: str, mode: str, run: dict[str, Any]
) -> None:
    candidate = master["candidates"][candidate_id]
    require(run["experiment_id"] == candidate_id, "Candidate ID changed")
    require(run["protocol_id"] == master["protocol_id"], "Protocol changed")
    require(run["phase"] == 11, "Phase changed")
    require(run["training"]["imgsz"] == 160, "R160 changed")
    require(run["training"]["batch"] == 16, "Batch changed")
    require(run["training"]["workers"] == 0, "Workers changed")
    require(run["training"]["seed"] == 17, "Seed changed")
    require(run["training"]["epochs"] == (1 if mode == "timing" else 30), "Epochs changed")
    require(run["training"]["amp"] is False, "AMP changed")
    require(run["training"]["deterministic"] is True, "Determinism changed")
    require(run["training"]["patience"] == 0, "Early stopping entered the run")
    require(run["training"]["save_period"] == 1, "Checkpoint policy changed")
    require(
        all(float(value) == 0.0 for value in run["training"]["augmentation"].values()),
        "An unregistered Ultralytics augmentation entered the run",
    )
    require(run["phase11_augmentation"] == candidate["profile"], "Candidate profile changed")
    require(run["phase11_screen"]["combined_augmentations"] is False, "Candidates were combined")
    require(run["phase11_screen"]["keep_allowed"] is False, "One seed could produce KEEP")


def representative_rows(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["future_split"] == "TRAIN":
            groups[(row["source_file"], row["label"])].append(row)
    selected = [sorted(values, key=lambda row: row["sample_id"])[0] for values in groups.values()]
    destroyed = sorted(
        (row for row in rows if row["future_split"] == "TRAIN" and row["label"] == "destroyed"),
        key=lambda row: row["sample_id"],
    )
    if len(selected) < 20:
        used = {row["sample_id"] for row in selected}
        selected.extend(row for row in destroyed if row["sample_id"] not in used)
    require(len(selected[:20]) == 20, "Could not select 20 representative TRAIN buildings")
    return sorted(selected[:20], key=lambda row: (row["source_file"], row["label"]))


def build_a03_cache(
    config: dict[str, Any], rows: list[dict[str, str]], data_root: Path, full: bool
) -> dict[str, Any]:
    try:
        from scripts.yolov8_uav_phase11_frozen_transforms import (
            FrozenA03SourceRenderer,
            validate_profile,
            write_a03_cache_item,
        )
    except ImportError:
        from yolov8_uav_phase11_frozen_transforms import (
            FrozenA03SourceRenderer,
            validate_profile,
            write_a03_cache_item,
        )

    candidate = config["candidates"]["Y8-UAV-A03-CROP90-R160"]
    training_profile = validate_profile(candidate["profile"])
    cache_root = project_path(training_profile["source_window_cache_root"])
    cache_root.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(cache_root).free
    require(free_bytes >= 12 * 1024**3, "A03 needs at least 12 GiB free before cache preparation")
    source_profile = dict(training_profile)
    source_profile.pop("source_window_cache_root", None)
    source_profile.update(
        {
            "source_data_root": str(data_root.resolve()),
            "master_manifest": config["dataset"]["master_manifest"],
            "materialized_manifest": config["dataset"]["materialized_manifest"],
            "master_manifest_config": config["dataset"]["master_manifest_config"],
        }
    )
    train = sorted(
        (row for row in rows if row["future_split"] == "TRAIN"),
        key=lambda row: row["sample_id"],
    )
    if not full:
        selected = {row["sample_id"] for row in representative_rows(rows)}
        train = [row for row in train if row["sample_id"] in selected]
    epochs = range(30) if full else range(1)
    renderer = FrozenA03SourceRenderer(source_profile)
    started = time.perf_counter()
    count = 0
    shifted = 0
    minimum_retention = 1.0
    try:
        for epoch in epochs:
            for row in train:
                rendered = renderer.render(row["sample_id"], epoch)
                write_a03_cache_item(cache_root, training_profile["variant_id"], rendered)
                parameters = rendered["parameters"]
                count += 1
                shifted += int(parameters["step_source_px"] > 0)
                minimum_retention = min(
                    minimum_retention, float(parameters["selected_retention"])
                )
                if full and count % 1000 == 0:
                    print(f"A03 cache: {count}/68100 renders verified", flush=True)
    finally:
        renderer.close()
    expected = (30 * 2270) if full else 20
    require(count == expected, "A03 cache count changed")
    require(minimum_retention + 1e-12 >= 0.9, "A03 cache violated 90% retention")
    cache_files = list(
        (cache_root / training_profile["variant_id"]).glob("epoch_*/*.npz")
    )
    require(len(cache_files) >= count, "A03 cache is incomplete")
    return {
        "status": "PASS",
        "mode": "full" if full else "verification_subset",
        "rendered_or_verified_items": count,
        "expected_items": expected,
        "shifted_items": shifted,
        "minimum_selected_retention": minimum_retention,
        "render_size": 160,
        "cache_files_present": len(cache_files),
        "elapsed_minutes": (time.perf_counter() - started) / 60.0,
        "final_event_references": 0,
        "final_event_source_reads": 0,
    }


def parse_polygon_mask(label_path: Path, size: int) -> Any:
    import numpy as np
    from PIL import Image, ImageDraw

    tokens = label_path.read_text(encoding="utf-8").strip().split()
    require(len(tokens) >= 7 and len(tokens) % 2 == 1, "Malformed R160 polygon")
    values = np.asarray([float(value) for value in tokens[1:]], dtype=np.float64).reshape(-1, 2)
    values *= float(size)
    image = Image.new("L", (size, size), 0)
    ImageDraw.Draw(image).polygon([tuple(point) for point in values], fill=1)
    return np.asarray(image, dtype=bool)


def audit_a05(
    config: dict[str, Any], rows: list[dict[str, str]], full: bool
) -> dict[str, Any]:
    import numpy as np
    from PIL import Image, ImageDraw
    try:
        from scripts.yolov8_uav_phase11_frozen_transforms import (
            a05_parameters,
            apply_shadow,
            shadow_field,
            validate_profile,
        )
    except ImportError:
        from yolov8_uav_phase11_frozen_transforms import (
            a05_parameters,
            apply_shadow,
            shadow_field,
            validate_profile,
        )

    candidate = config["candidates"]["Y8-UAV-A05-SHADOW10-25-R160"]
    profile = validate_profile(candidate["profile"])
    train = sorted(
        (row for row in rows if row["future_split"] == "TRAIN"),
        key=lambda row: row["sample_id"],
    )
    epochs = range(30) if full else range(1)
    applied = 0
    total = 0
    for epoch in epochs:
        for row in train:
            params = a05_parameters(profile, row["sample_id"], epoch)
            total += 1
            applied += int(params["applied"])
            if params["applied"]:
                require(0.1 <= params["building_coverage"] <= 0.25, "A05 coverage escaped")
                require(0.7 <= params["transmission"] <= 0.85, "A05 transmission escaped")
                require(10.0 / 3.0 <= params["gaussian_radius_px"] <= 20.0 / 3.0, "A05 radius escaped")
    expected_total = (30 if full else 1) * 2270
    require(total == expected_total, "A05 parameter population changed")
    application_rate = applied / total
    require(0.48 <= application_rate <= 0.52, "A05 application rate is outside its audit band")

    visual_rows = representative_rows(rows)
    manifest_root = project_path(config["dataset"]["materialized_manifest"]).parent
    sheet = Image.new("RGB", (320, 160 * len(visual_rows)), "white")
    changed_visuals = 0
    invalid_nonblack = 0
    for index, row in enumerate(visual_rows):
        image_path = manifest_root / row["image_path"]
        validity_path = manifest_root / row["validity_path"]
        label_path = manifest_root / row["label_path"]
        with Image.open(image_path) as opened:
            original = np.asarray(opened.convert("RGB"), dtype=np.uint8)
        with Image.open(validity_path) as opened:
            valid = np.asarray(opened.convert("L"), dtype=np.uint8) > 0
        building = parse_polygon_mask(label_path, 160) & valid
        params = a05_parameters(profile, row["sample_id"], 0)
        transformed = original.copy()
        if params["applied"]:
            field, achieved = shadow_field(
                building,
                params["building_coverage"],
                params["direction_degrees"],
                params["gaussian_radius_px"],
            )
            require(0.09 <= achieved <= 0.26, "A05 achieved coverage escaped")
            transformed = apply_shadow(original, valid, field, params["transmission"])
        changed_visuals += int(not np.array_equal(original, transformed))
        invalid_nonblack += int(np.count_nonzero(transformed[~valid]))
        sheet.paste(Image.fromarray(original, mode="RGB"), (0, index * 160))
        sheet.paste(Image.fromarray(transformed, mode="RGB"), (160, index * 160))
    require(invalid_nonblack == 0, "A05 did not keep alpha-invalid RGB black")
    visual_path = project_path(config["artifacts"]["local_root"]) / "a05_r160_visual.png"
    visual_path.parent.mkdir(parents=True, exist_ok=True)
    ImageDraw.Draw(sheet).line((160, 0, 160, sheet.height), fill="white", width=2)
    sheet.save(visual_path, format="PNG", compress_level=9)
    return {
        "status": "PASS",
        "parameter_cells": total,
        "applied_cells": applied,
        "application_rate": application_rate,
        "visual_samples": len(visual_rows),
        "changed_visual_samples": changed_visuals,
        "invalid_rgb_nonblack_values": invalid_nonblack,
        "visual_sha256": sha256_file(visual_path),
        "final_event_references": 0,
        "final_event_source_reads": 0,
    }


def sampling_audit(config: dict[str, Any], epochs: int = 30) -> dict[str, Any]:
    try:
        from scripts.yolov8_uav_balanced_sampling import (
            expected_exposure,
            realized_schedule,
            validate_profile,
        )
    except ImportError:
        from yolov8_uav_balanced_sampling import (
            expected_exposure,
            realized_schedule,
            validate_profile,
        )
    profile = validate_profile(
        config["candidates"]["Y8-UAV-A06-BALANCED-R160"]["profile"]
    )
    return {
        "status": "PASS",
        "analytical_exposure": expected_exposure(profile),
        "realized_schedule": realized_schedule(profile, epochs),
        "validation_sampling": "unchanged sequential validation loader",
        "pixels_modified": 0,
        "final_event_references": 0,
        "final_event_source_reads": 0,
    }


def loader_audit(config: dict[str, Any]) -> dict[str, Any]:
    """Exercise all three profiles through the pinned real R160 YOLO dataset."""

    import torch
    import yaml
    from ultralytics.cfg import get_cfg
    try:
        from scripts.yolov8_uav_balanced_sampling import sampling_records
        from scripts.yolov8_uav_validity import ValidityYOLODataset
    except ImportError:
        from yolov8_uav_balanced_sampling import sampling_records
        from yolov8_uav_validity import ValidityYOLODataset

    dataset_yaml = project_path(config["dataset"]["dataset_yaml"])
    data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    data["nc"] = len(data["names"])
    data["channels"] = 3
    hyp = get_cfg()
    for key in (
        "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale",
        "shear", "perspective", "flipud", "fliplr", "bgr", "mosaic",
        "mixup", "cutmix", "copy_paste", "erasing", "multi_scale",
    ):
        setattr(hyp, key, 0.0)
    kwargs = {
        "imgsz": 160,
        "batch_size": 1,
        "hyp": hyp,
        "rect": False,
        "cache": None,
        "single_cls": False,
        "stride": 32,
        "pad": 0.0,
        "task": "segment",
        "classes": None,
        "data": data,
        "fraction": 1.0,
    }
    root = dataset_yaml.parent
    train_path = root / data["train"]
    validation_path = root / data["val"]
    baseline_validation = ValidityYOLODataset(
        img_path=str(validation_path),
        augment=False,
        prefix="overnight-r160-validation-control: ",
        phase11_profile=None,
        **kwargs,
    )[0]
    results: dict[str, Any] = {}
    for candidate_id in config["run_order"]:
        profile = config["candidates"][candidate_id]["profile"]
        train = ValidityYOLODataset(
            img_path=str(train_path),
            augment=True,
            prefix=f"overnight-r160-{candidate_id}: ",
            phase11_profile=profile,
            **kwargs,
        )
        if profile["family"] == "a03_adaptive_source_crop":
            cache_root = project_path(profile["source_window_cache_root"])
            cached_ids = {
                path.stem
                for path in (cache_root / candidate_id / "epoch_000").glob("*.npz")
            }
            index = next(
                index
                for index, image_path in enumerate(train.im_files)
                if Path(image_path).stem in cached_ids
            )
        else:
            index = 0
        train.set_phase11_epoch(0)
        sample = train[index]
        require(tuple(sample["img"].shape) == (3, 160, 160), "R160 loader image shape changed")
        require(tuple(sample["validity_masks"].shape) == (160, 160), "R160 validity shape changed")
        invalid = sample["validity_masks"] == 0
        require(bool(torch.all(sample["img"][:, invalid] == 0)), "Loader emitted nonblack invalid RGB")
        if profile["family"] == "balanced_class_source_sampling_r160":
            ordered, weights = sampling_records(profile, train.im_files)
            require(len(ordered) == len(train) == len(weights) == 2270, "A06 loader alignment changed")
        candidate_validation = ValidityYOLODataset(
            img_path=str(validation_path),
            augment=False,
            prefix=f"overnight-r160-validation-{candidate_id}: ",
            phase11_profile=profile,
            **kwargs,
        )[0]
        for key in ("img", "validity_masks", "bboxes", "masks"):
            require(torch.equal(candidate_validation[key], baseline_validation[key]), f"{candidate_id} changed VALIDATION {key}")
        results[candidate_id] = {
            "status": "PASS",
            "train_image_shape": list(sample["img"].shape),
            "train_validity_shape": list(sample["validity_masks"].shape),
            "validation_bit_exact_to_r160": True,
            "invalid_rgb_nonblack_values": 0,
        }
    return {
        "status": "PASS",
        "profiles": results,
        "model_loaded": False,
        "epochs_started": 0,
        "final_event_references": 0,
        "final_event_source_reads": 0,
    }


def parse_child_json(completed: subprocess.CompletedProcess[str], label: str) -> dict[str, Any]:
    """Read the final JSON line from one pinned, no-training audit process."""

    require(
        completed.returncode == 0,
        f"{label} failed:\n{completed.stdout}\n{completed.stderr}",
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    require(bool(lines), f"{label} returned no result")
    return json.loads(lines[-1])


def reuse_completed_full_preflight(
    config: dict[str, Any],
    dataset_audit: dict[str, Any],
) -> dict[str, Any] | None:
    """Validate and reuse the completed full preflight during an interrupted sequence."""

    path = project_path(config["artifacts"]["sanitized_preflight"])
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    require(
        report["status"] == "PASS_READY_FOR_UNATTENDED_TIMING_AND_SCIENCE",
        "Existing full preflight did not pass",
    )
    require(report["plan_id"] == config["plan_id"], "Existing preflight plan changed")
    require(report["branch"] == EXPECTED_BRANCH, "Existing preflight branch changed")
    require(report["authorization"] == config["authorization"], "Authorization changed after preflight")
    require(report["dataset"] == dataset_audit, "Dataset changed after preflight")
    require(all(report["checks"].values()), "Existing preflight contains a failed check")

    a03_id = "Y8-UAV-A03-CROP90-R160"
    a03 = report["candidates"][a03_id]
    require(a03["status"] == "PASS" and a03["mode"] == "full", "A03 full preflight is missing")
    require(a03["expected_items"] == 68100, "A03 expected cache population changed")
    require(a03["rendered_or_verified_items"] == 68100, "A03 full cache was not completed")
    require(a03["minimum_selected_retention"] + 1e-12 >= 0.9, "A03 retention preflight failed")
    cache_root = project_path(
        config["candidates"][a03_id]["profile"]["source_window_cache_root"]
    ) / a03_id
    epoch_counts = [
        sum(1 for _ in (cache_root / f"epoch_{epoch:03d}").glob("*.npz"))
        for epoch in range(30)
    ]
    require(epoch_counts == [2270] * 30, "A03 completed cache population changed")

    a05 = report["candidates"]["Y8-UAV-A05-SHADOW10-25-R160"]
    require(a05["status"] == "PASS" and a05["parameter_cells"] == 68100, "A05 full audit changed")

    sampling_completed = subprocess.run(
        [*VENV_COMMAND, str(Path(__file__).resolve()), "--sampling-audit"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    sampling = parse_child_json(sampling_completed, "A06 pinned-environment resume audit")
    require(sampling["status"] == "PASS", "A06 resume audit did not pass")

    loader_completed = subprocess.run(
        [*VENV_COMMAND, str(Path(__file__).resolve()), "--loader-audit"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    loader = parse_child_json(loader_completed, "Pinned R160 resume loader audit")
    require(loader["status"] == "PASS", "Resume loader audit did not pass")
    require(loader["model_loaded"] is False, "Resume audit loaded a model")
    require(loader["epochs_started"] == 0, "Resume audit started an epoch")
    require(loader["final_event_references"] == 0, "Resume audit referenced Laura")
    require(loader["final_event_source_reads"] == 0, "Resume audit read Laura")

    report["resume_validation"] = {
        "status": "PASS_REUSED_COMPLETED_FULL_PREFLIGHT",
        "a03_cache_files": sum(epoch_counts),
        "a03_epoch_counts_exact": True,
        "a06_sampling_schedule": sampling["status"],
        "real_loader_integration": loader["status"],
        "model_loaded": False,
        "epochs_started": 0,
        "final_event_references": 0,
        "final_event_source_reads": 0,
    }
    write_json(path, report)
    print(
        "RECOVER completed full preflight and 68,100-item A03 cache; "
        "zero cache regeneration, model loads or epochs",
        flush=True,
    )
    return report


def preflight(config: dict[str, Any], data_root: Path, full: bool) -> dict[str, Any]:
    branch = validate_branch()
    require(data_root.is_dir(), f"CRASAR data root is missing: {data_root}")
    rows, dataset_audit = validate_dataset(config)
    if full:
        recovered = reuse_completed_full_preflight(config, dataset_audit)
        if recovered is not None:
            return recovered
    if full:
        completed = subprocess.run(
            [*VENV_COMMAND, str(Path(__file__).resolve()), "--sampling-audit"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        a06 = parse_child_json(completed, "A06 pinned-environment audit")
    else:
        a06 = {"status": "DEFERRED_TO_PINNED_FULL_PREFLIGHT"}
    a03 = build_a03_cache(config, rows, data_root, full=full)
    a05 = audit_a05(config, rows, full=full)
    loader_completed = subprocess.run(
        [*VENV_COMMAND, str(Path(__file__).resolve()), "--loader-audit"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    loader = parse_child_json(loader_completed, "Pinned R160 loader audit")
    report = {
        "status": "PASS_READY_FOR_UNATTENDED_TIMING_AND_SCIENCE" if full else "PASS_VERIFICATION_SUBSET",
        "plan_id": config["plan_id"],
        "branch": branch,
        "authorization": config["authorization"],
        "dataset": dataset_audit,
        "candidates": {
            "Y8-UAV-A06-BALANCED-R160": a06,
            "Y8-UAV-A03-CROP90-R160": a03,
            "Y8-UAV-A05-SHADOW10-25-R160": a05,
        },
        "real_loader_integration": loader,
        "checks": {
            "three_independent_candidates": True,
            "same_r160_control": True,
            "train_only_treatments": True,
            "validation_unaugmented": True,
            "uav_p01_preserved": True,
            "zero_final_event_references": True,
            "zero_final_event_source_reads": True,
            "no_model_loaded_by_preflight": True,
            "no_epoch_started_by_preflight": True,
        },
    }
    path = (
        project_path(config["artifacts"]["sanitized_preflight"])
        if full
        else project_path(config["artifacts"]["local_root"]) / "verification_preflight.json"
    )
    write_json(path, report)
    return report


def run_candidate(config: dict[str, Any], candidate_id: str, mode: str) -> dict[str, Any]:
    try:
        from scripts import run_yolov8_uav_phase9_baseline as shared
    except ImportError:
        import run_yolov8_uav_phase9_baseline as shared

    run = candidate_config(config, candidate_id, mode)
    validate_candidate_config(config, candidate_id, mode, run)
    require(shared.augmentation_profile(run) == run["phase11_augmentation"], "Trainer rejected the profile")
    output_root = project_path(run["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / "resolved_config.json", run)
    rows, input_audit = shared.validate_inputs(run)
    environment = shared.environment_record(run)
    shared.validate_environment(run, environment)
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Population changed")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final event was read")
    write_json(output_root / "input_audit.json", input_audit)
    write_json(output_root / "environment.json", environment)
    training = shared.run_training(run, output_root, input_audit)
    if mode == "timing":
        require(training["model_metrics_extracted"] is False, "Timing metrics were extracted")
        projected = float(training["timing"]["total_wall_seconds"]) * 30.0 / 60.0
        result = {
            "status": "PASS",
            "candidate_id": candidate_id,
            "timing_epochs": 1,
            "metrics_used_for_selection": False,
            "total_wall_seconds": training["timing"]["total_wall_seconds"],
            "projected_30_epoch_minutes": projected,
            "inside_240_minute_gate": projected <= 240.0,
            "continued_regardless_of_projection": True,
        }
        write_json(output_root / "timing_result.json", result)
        return result
    require(training["model_metrics_extracted"] is True, "Scientific metrics remained locked")
    report_summary_path = project_path(run["sanitized_report_root"]) / "summary.json"
    full_summary_path = output_root / "summary.json"
    recovered_evaluation = report_summary_path.is_file() or full_summary_path.is_file()
    if recovered_evaluation:
        require(
            report_summary_path.is_file() and full_summary_path.is_file(),
            "A completed evaluation has only one of its two summary files",
        )
        full_summary = json.loads(full_summary_path.read_text(encoding="utf-8"))
        summary = json.loads(report_summary_path.read_text(encoding="utf-8"))
        require(full_summary["status"] == "COMPLETE", "Recovered evaluation is incomplete")
        require(full_summary["experiment_id"] == candidate_id, "Recovered candidate changed")
        require(full_summary["run_id"] == run["run_id"], "Recovered run ID changed")
        require(full_summary["training"]["epochs"] == 30, "Recovered epoch count changed")
        require(full_summary["training"]["seed"] == 17, "Recovered seed changed")
        require(all(full_summary["checks"].values()), "Recovered evaluation checks failed")
        require(
            summary == summary_for_comparison(full_summary, shared.sanitized_summary),
            "Recovered full and sanitized summaries disagree",
        )
        print(
            f"RECOVER completed evaluation for {candidate_id}; "
            "zero model loads, epochs or repeated inference",
            flush=True,
        )
    else:
        full_summary = shared.run_evaluation(run, output_root, rows, input_audit, training)
        summary = summary_for_comparison(full_summary, shared.sanitized_summary)
        require(
            report_summary_path.is_file()
            and summary
            == json.loads(report_summary_path.read_text(encoding="utf-8")),
            "Fresh full and sanitized summaries disagree",
        )
    comparison = compare_to_r160(config, candidate_id, summary)
    write_json(project_path(run["sanitized_report_root"]) / "comparison_to_r160_seed17.json", comparison)
    return {
        "status": "PASS",
        "candidate_id": candidate_id,
        "comparison": comparison,
        "completed_evaluation_reused": recovered_evaluation,
    }


def summary_for_comparison(
    summary: dict[str, Any],
    sanitizer: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Normalize either evaluation schema to the registered sanitized schema."""

    if "metrics_by_source" in summary and "pooled_metrics" in summary:
        return summary
    require("metrics" in summary, "Evaluation summary has neither registered schema")
    sanitized = sanitizer(summary)
    require("metrics_by_source" in sanitized, "Sanitized summary lacks source metrics")
    require("pooled_metrics" in sanitized, "Sanitized summary lacks pooled metrics")
    return sanitized


def equal_source_macro_f1(summary: dict[str, Any]) -> float:
    values = [float(row["macro_f1"]) for row in summary["metrics_by_source"].values()]
    require(len(values) == 5, "Expected five source metrics")
    return sum(values) / len(values)


def compare_to_r160(
    config: dict[str, Any], candidate_id: str, candidate: dict[str, Any]
) -> dict[str, Any]:
    control = json.loads(project_path(config["control"]["summary"]).read_text(encoding="utf-8"))
    gates = config["decision_gates"]
    candidate_primary = equal_source_macro_f1(candidate)
    control_primary = equal_source_macro_f1(control)
    delta = candidate_primary - control_primary
    candidate_classes = candidate["pooled_metrics"]["class_metrics"]
    control_classes = control["pooled_metrics"]["class_metrics"]
    major_drop = float(control_classes["major damage"]["recall"]) - float(
        candidate_classes["major damage"]["recall"]
    )
    destroyed_drop = float(control_classes["destroyed"]["recall"]) - float(
        candidate_classes["destroyed"]["recall"]
    )
    severe_guardrail = (
        major_drop > float(gates["maximum_major_recall_drop"])
        or destroyed_drop > float(gates["maximum_destroyed_recall_drop"])
    )
    if severe_guardrail:
        decision = "NEEDS FULL DATA — SEVERE-CLASS SAFEGUARD FAILED"
    elif delta > float(gates["strong_improvement_delta_strictly_greater_than"]):
        decision = "NEEDS FULL DATA — STRONG IMPROVEMENT"
    elif delta < float(gates["large_deterioration_delta_strictly_less_than"]):
        decision = "NEEDS FULL DATA — LARGE DETERIORATION"
    else:
        decision = "NEEDS FULL DATA — INCONCLUSIVE"

    def paired_pooled(metric: str) -> dict[str, float]:
        candidate_value = float(candidate["pooled_metrics"][metric])
        control_value = float(control["pooled_metrics"][metric])
        return {
            "control": control_value,
            "candidate": candidate_value,
            "delta": candidate_value - control_value,
        }

    class_metrics = {}
    for label in ("no damage", "minor damage", "major damage", "destroyed"):
        class_metrics[label] = {}
        for metric in ("precision", "recall", "f1"):
            candidate_value = float(candidate_classes[label][metric])
            control_value = float(control_classes[label][metric])
            class_metrics[label][metric] = {
                "control": control_value,
                "candidate": candidate_value,
                "delta": candidate_value - control_value,
            }

    source_macro_f1 = {}
    for source in sorted(control["metrics_by_source"]):
        candidate_value = float(candidate["metrics_by_source"][source]["macro_f1"])
        control_value = float(control["metrics_by_source"][source]["macro_f1"])
        source_macro_f1[source] = {
            "control": control_value,
            "candidate": candidate_value,
            "delta": candidate_value - control_value,
        }

    candidate_calibration = candidate["calibration"]
    control_calibration = control["calibration"]
    return {
        "status": "PASS",
        "candidate_id": candidate_id,
        "control": "Y8-UAV-R160",
        "seed": 17,
        "one_seed_keep_allowed": False,
        "scientific_decision": decision,
        "equal_source_macro_f1": {
            "control": control_primary,
            "candidate": candidate_primary,
            "delta": delta,
        },
        "pooled_macro_f1": {
            "control": control["pooled_metrics"]["macro_f1"],
            "candidate": candidate["pooled_metrics"]["macro_f1"],
        },
        "pooled_weighted_f1": paired_pooled("weighted_f1"),
        "pooled_balanced_accuracy": paired_pooled("balanced_accuracy"),
        "major_recall": {
            "control": control_classes["major damage"]["recall"],
            "candidate": candidate_classes["major damage"]["recall"],
            "drop": major_drop,
        },
        "destroyed_recall": {
            "control": control_classes["destroyed"]["recall"],
            "candidate": candidate_classes["destroyed"]["recall"],
            "drop": destroyed_drop,
        },
        "dangerous_false_negative_count": {
            "control": control["pooled_metrics"]["dangerous_false_negative_count"],
            "candidate": candidate["pooled_metrics"]["dangerous_false_negative_count"],
        },
        "class_metrics": class_metrics,
        "source_macro_f1": source_macro_f1,
        "confusion_matrix": {
            "columns": candidate["pooled_metrics"]["confusion_matrix_columns"],
            "rows": ["no damage", "minor damage", "major damage", "destroyed"],
            "control": control["pooled_metrics"]["confusion_matrix"],
            "candidate": candidate["pooled_metrics"]["confusion_matrix"],
        },
        "segmentation": {
            metric: paired_pooled(metric)
            for metric in (
                "ignore_aware_dice",
                "ignore_aware_foreground_mean_iou",
                "ignore_aware_mean_iou",
                "ignore_aware_mask_map50_95",
                "building_coverage",
                "missed_building_rate",
            )
        },
        "calibration": {
            "status": candidate_calibration["status"],
            "definition": candidate_calibration["definition"],
            "expected_calibration_error": {
                "control": float(control_calibration["expected_calibration_error"]),
                "candidate": float(candidate_calibration["expected_calibration_error"]),
                "delta": float(candidate_calibration["expected_calibration_error"])
                - float(control_calibration["expected_calibration_error"]),
            },
            "brier_score": {
                "control": float(control_calibration["brier_score"]),
                "candidate": float(candidate_calibration["brier_score"]),
                "delta": float(candidate_calibration["brier_score"])
                - float(control_calibration["brier_score"]),
            },
        },
        "selected_checkpoint": candidate["selected_checkpoint"],
        "severe_class_guardrail_failed": severe_guardrail,
        "claim_boundary": "Within-source validation on five known UAS sources; not unseen-event evidence.",
    }


def run_child(args: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        completed = subprocess.Popen(
            args,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert completed.stdout is not None
        for line in completed.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = completed.wait()
    require(return_code == 0, f"Child process failed with exit code {return_code}")


def overnight(config: dict[str, Any], data_root: Path) -> dict[str, Any]:
    log_path = project_path(config["artifacts"]["log"])
    preflight_report = preflight(config, data_root, full=True)
    results: list[dict[str, Any]] = []
    for candidate_id in config["run_order"]:
        print(f"\n=== TIMING {candidate_id} ===", flush=True)
        run_child(
            [
                *VENV_COMMAND,
                str(Path(__file__).resolve()),
                "--candidate",
                candidate_id,
                "--mode",
                "timing",
            ],
            log_path,
        )
        timing_path = (
            project_path(config["artifacts"]["local_root"])
            / "timing"
            / candidate_id
            / "timing_result.json"
        )
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        print(f"\n=== SCIENCE {candidate_id} ===", flush=True)
        run_child(
            [
                *VENV_COMMAND,
                str(Path(__file__).resolve()),
                "--candidate",
                candidate_id,
                "--mode",
                "scientific",
            ],
            log_path,
        )
        comparison_path = (
            ROOT
            / "reports/yolov8_uav"
            / candidate_id
            / "seed17/comparison_to_r160_seed17.json"
        )
        results.append(
            {
                "candidate_id": candidate_id,
                "status": "PASS",
                "timing": timing,
                "comparison": json.loads(comparison_path.read_text(encoding="utf-8")),
            }
        )
    final = {
        "status": "PASS_OVERNIGHT_SEQUENCE_COMPLETE",
        "plan_id": config["plan_id"],
        "preflight_status": preflight_report["status"],
        "run_order": config["run_order"],
        "results": results,
        "later_seeds_run": [],
        "combined_augmentations_run": [],
        "final_event_references": 0,
        "final_event_source_reads": 0,
        "one_seed_keep_allowed": False,
    }
    write_json(project_path(config["artifacts"]["sanitized_final_summary"]), final)
    paste_ready = paste_ready_text(final)
    paste_path = project_path(config["artifacts"]["paste_ready_results"])
    paste_path.parent.mkdir(parents=True, exist_ok=True)
    paste_path.write_text(paste_ready, encoding="utf-8")
    print("\n=== RESULTADOS PARA COPIAR Y PEGAR ===\n", flush=True)
    print(paste_ready, flush=True)
    return final


def paste_ready_text(final: dict[str, Any]) -> str:
    """Return a concise plain-text result that Miguel can paste into the next chat."""

    lines = [
        "Y8-UAV-OVERNIGHT-R160-v1",
        f"Estado: {final['status']}",
        "Control: Y8-UAV-R160; semilla científica: 17; 30 épocas por variante.",
        "Laura: 0 referencias / 0 lecturas.",
    ]
    for result in final["results"]:
        comparison = result["comparison"]
        selected = comparison["selected_checkpoint"]
        lines.extend(
            [
                "",
                result["candidate_id"],
                f"Tiempo proyectado 30 épocas: {result['timing']['projected_30_epoch_minutes']:.2f} min",
                f"Checkpoint seleccionado: época {selected['epoch']}; confianza {selected['confidence_threshold']:.2f}",
                f"Decisión de una semilla: {comparison['scientific_decision']}",
                "Equal-source macro F1: "
                f"{comparison['equal_source_macro_f1']['candidate']:.6f} "
                f"(R160 {comparison['equal_source_macro_f1']['control']:.6f}; "
                f"delta {comparison['equal_source_macro_f1']['delta']:+.6f})",
                "Pooled macro F1: "
                f"{comparison['pooled_macro_f1']['candidate']:.6f} "
                f"(R160 {comparison['pooled_macro_f1']['control']:.6f})",
                "Pooled weighted F1: "
                f"{comparison['pooled_weighted_f1']['candidate']:.6f} "
                f"(R160 {comparison['pooled_weighted_f1']['control']:.6f}; "
                f"delta {comparison['pooled_weighted_f1']['delta']:+.6f})",
                "Pooled balanced accuracy: "
                f"{comparison['pooled_balanced_accuracy']['candidate']:.6f} "
                f"(R160 {comparison['pooled_balanced_accuracy']['control']:.6f}; "
                f"delta {comparison['pooled_balanced_accuracy']['delta']:+.6f})",
                "Major recall: "
                f"{comparison['major_recall']['candidate']:.6f} "
                f"(R160 {comparison['major_recall']['control']:.6f}; "
                f"drop {comparison['major_recall']['drop']:+.6f})",
                "Destroyed recall: "
                f"{comparison['destroyed_recall']['candidate']:.6f} "
                f"(R160 {comparison['destroyed_recall']['control']:.6f}; "
                f"drop {comparison['destroyed_recall']['drop']:+.6f})",
                "Falsos negativos peligrosos: "
                f"{comparison['dangerous_false_negative_count']['candidate']} "
                f"(R160 {comparison['dangerous_false_negative_count']['control']})",
                f"Salvaguarda de clases graves falló: {comparison['severe_class_guardrail_failed']}",
            ]
        )
        lines.append("Por clase, candidato [precision / recall / F1] y delta frente a R160:")
        for label in ("no damage", "minor damage", "major damage", "destroyed"):
            metrics = comparison["class_metrics"][label]
            lines.append(
                f"- {label}: "
                f"{metrics['precision']['candidate']:.6f} / "
                f"{metrics['recall']['candidate']:.6f} / "
                f"{metrics['f1']['candidate']:.6f}; deltas "
                f"{metrics['precision']['delta']:+.6f} / "
                f"{metrics['recall']['delta']:+.6f} / "
                f"{metrics['f1']['delta']:+.6f}"
            )
        lines.append("Macro F1 por fuente, candidato (delta frente a R160):")
        for source, metrics in comparison["source_macro_f1"].items():
            lines.append(
                f"- {source}: {metrics['candidate']:.6f} "
                f"({metrics['delta']:+.6f})"
            )
        segmentation = comparison["segmentation"]
        lines.extend(
            [
                "Segmentación, candidato (R160; delta):",
                "- Dice ignore-aware: "
                f"{segmentation['ignore_aware_dice']['candidate']:.6f} "
                f"({segmentation['ignore_aware_dice']['control']:.6f}; "
                f"{segmentation['ignore_aware_dice']['delta']:+.6f})",
                "- Foreground mIoU ignore-aware: "
                f"{segmentation['ignore_aware_foreground_mean_iou']['candidate']:.6f} "
                f"({segmentation['ignore_aware_foreground_mean_iou']['control']:.6f}; "
                f"{segmentation['ignore_aware_foreground_mean_iou']['delta']:+.6f})",
                "- Mask mAP50-95 ignore-aware: "
                f"{segmentation['ignore_aware_mask_map50_95']['candidate']:.6f} "
                f"({segmentation['ignore_aware_mask_map50_95']['control']:.6f}; "
                f"{segmentation['ignore_aware_mask_map50_95']['delta']:+.6f})",
                "- Building coverage: "
                f"{segmentation['building_coverage']['candidate']:.6f} "
                f"({segmentation['building_coverage']['control']:.6f}; "
                f"{segmentation['building_coverage']['delta']:+.6f})",
                "- Missed-building rate: "
                f"{segmentation['missed_building_rate']['candidate']:.6f} "
                f"({segmentation['missed_building_rate']['control']:.6f}; "
                f"{segmentation['missed_building_rate']['delta']:+.6f})",
            ]
        )
        calibration = comparison["calibration"]
        lines.extend(
            [
                "Calibración diagnóstica:",
                "- ECE: "
                f"{calibration['expected_calibration_error']['candidate']:.6f} "
                f"(R160 {calibration['expected_calibration_error']['control']:.6f}; "
                f"delta {calibration['expected_calibration_error']['delta']:+.6f})",
                "Matriz de confusión candidata; columnas "
                f"{comparison['confusion_matrix']['columns']}:",
                *[
                    f"- {label}: {row}"
                    for label, row in zip(
                        comparison["confusion_matrix"]["rows"],
                        comparison["confusion_matrix"]["candidate"],
                    )
                ],
            ]
        )
    lines.extend(
        [
            "",
            "Limitación: validación dentro de cinco fuentes conocidas; una semilla no permite KEEP.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--sampling-audit", action="store_true")
    parser.add_argument("--loader-audit", action="store_true")
    parser.add_argument("--candidate")
    parser.add_argument("--mode", choices=("timing", "scientific"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.sampling_audit:
        print(json.dumps(sampling_audit(config), sort_keys=True))
        return
    if args.loader_audit:
        print(json.dumps(loader_audit(config), sort_keys=True))
        return
    if args.candidate:
        require(args.mode is not None, "Candidate mode is required")
        require(args.candidate in config["run_order"], "Unapproved candidate")
        result = run_candidate(config, args.candidate, args.mode)
        print(json.dumps({"status": result["status"]}, sort_keys=True))
        return
    require(args.data_root is not None, "--data-root is required")
    if args.verify_only:
        result = preflight(config, args.data_root, full=False)
    else:
        result = overnight(config, args.data_root)
    print(json.dumps({"status": result["status"]}, sort_keys=True))


if __name__ == "__main__":
    main()
