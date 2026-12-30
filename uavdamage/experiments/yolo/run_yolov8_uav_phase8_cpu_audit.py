#!/usr/bin/env python3
"""Run and compare two isolated phase-8 CPU determinism smoke tests."""

from __future__ import annotations

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
import copy
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase8_smoke_test.json"

# Ultralytics checkpoints retain the original script-mode name.
from uavdamage.validity import yolov8_uav_validity
sys.modules.setdefault("yolov8_uav_validity", yolov8_uav_validity)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def model_state(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = checkpoint.get("model")
    require(model is not None, f"Checkpoint has no model: {checkpoint_path}")
    return {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.reshape(-1).view(torch.uint8).numpy().tobytes()


def state_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name]
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor_bytes(tensor))
    return digest.hexdigest()


def compare_states(
    first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]
) -> dict[str, Any]:
    require(first.keys() == second.keys(), "Checkpoint parameter names differ")
    differing_values = 0
    total_values = 0
    maximum_absolute_difference = 0.0
    differing_tensors: list[str] = []
    for name in sorted(first):
        left = first[name]
        right = second[name]
        require(left.shape == right.shape, f"Checkpoint tensor shape differs: {name}")
        require(left.dtype == right.dtype, f"Checkpoint tensor dtype differs: {name}")
        equal = torch.equal(left, right)
        total_values += left.numel()
        if not equal:
            differing_tensors.append(name)
            differing_values += int(torch.count_nonzero(left != right).item())
            if left.is_floating_point():
                difference = (left.float() - right.float()).abs().max().item()
                maximum_absolute_difference = max(maximum_absolute_difference, float(difference))
    return {
        "exact_match": not differing_tensors,
        "tensor_count": len(first),
        "total_values": total_values,
        "differing_tensor_count": len(differing_tensors),
        "differing_value_count": differing_values,
        "maximum_absolute_difference": maximum_absolute_difference,
        "differing_tensors": differing_tensors,
        "first_sha256": state_digest(first),
        "second_sha256": state_digest(second),
    }


def prepare_repeat_config(
    base: dict[str, Any], audit_root: Path, repeat_number: int
) -> tuple[Path, Path]:
    config = copy.deepcopy(base)
    repeat_root = audit_root / f"repeat_{repeat_number}"
    config["experiment_id"] = f"Y8-UAV-PHASE8-CPU-REPEAT-{repeat_number}-v1"
    config["status"] = "CPU_DETERMINISM_AUDIT"
    config["environment"]["device"] = "cpu"
    config["training"]["amp"] = False
    config["training"]["run_name"] = f"phase8_cpu_repeat_{repeat_number}"
    config["output_root"] = repeat_root.relative_to(ROOT).as_posix()
    config_path = audit_root / f"repeat_{repeat_number}_config.json"
    write_json(config_path, config)
    return config_path, repeat_root


def run_repeat(config_path: Path, audit_root: Path, repeat_number: int) -> dict[str, Any]:
    runtime_root = audit_root / "runtime"
    mpl_root = runtime_root / "matplotlib"
    yolo_root = runtime_root / "ultralytics"
    mpl_root.mkdir(parents=True, exist_ok=True)
    yolo_root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(mpl_root),
            "YOLO_CONFIG_DIR": str(yolo_root),
            "PYTHONHASHSEED": "17",
        }
    )
    log_path = audit_root / f"repeat_{repeat_number}.log"
    logger.info(f"START CPU repeat {repeat_number}/2", extra={"flush": True})
    with log_path.open("w", encoding="utf-8") as log_handle:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "uavdamage.experiments.yolo.run_yolov8_uav_phase8_smoke_test",
                "--config",
                str(config_path),
            ],
            cwd=ROOT,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
    if completed.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8").splitlines()[-80:])
        raise RuntimeError(f"CPU repeat {repeat_number} failed:\n{tail}")
    repeat_config = load_json(config_path)
    summary_path = ROOT / repeat_config["output_root"] / "summary.json"
    require(summary_path.is_file(), f"Missing repeat summary: {summary_path}")
    logger.info(f"PASS CPU repeat {repeat_number}/2", extra={"flush": True})
    return load_json(summary_path)


def metric_comparison(first: dict[str, float], second: dict[str, float]) -> dict[str, Any]:
    require(first.keys() == second.keys(), "Recorded metric names differ between CPU repeats")
    rows = []
    excluded_runtime_rows = []
    for name in sorted(first):
        left = float(first[name])
        right = float(second[name])
        row = {
            "metric": name,
            "repeat_1": left,
            "repeat_2": right,
            "absolute_difference": abs(left - right),
            "exact_match": left == right,
        }
        if name == "time":
            excluded_runtime_rows.append(row)
        else:
            rows.append(row)
    return {
        "exact_match": all(row["exact_match"] for row in rows),
        "maximum_absolute_difference": max(row["absolute_difference"] for row in rows),
        "rows": rows,
        "excluded_runtime_rows": excluded_runtime_rows,
    }


def write_metric_comparison(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    base = load_json(DEFAULT_CONFIG)
    audit = base["cpu_determinism_audit"]
    require(audit["repetitions"] == 2, "CPU audit must contain exactly two repeats")
    require(audit["device"] == "cpu", "CPU audit requested a non-CPU device")
    require(audit["amp"] is False, "CPU audit must disable unsupported AMP")
    audit_root = ROOT / audit["output_root"]
    require(not audit_root.exists(), f"Refusing to overwrite CPU audit: {audit_root}")
    audit_root.mkdir(parents=True)

    summaries = []
    for repeat_number in (1, 2):
        config_path, _ = prepare_repeat_config(base, audit_root, repeat_number)
        summaries.append(run_repeat(config_path, audit_root, repeat_number))

    first, second = summaries
    subset_exact = first["subset"]["manifest_sha256"] == second["subset"]["manifest_sha256"]
    require(first["dataset_fingerprint_sha256"] == second["dataset_fingerprint_sha256"], "Dataset changed")
    require(first["effective_assignment_sha256"] == second["effective_assignment_sha256"], "Split changed")
    require(subset_exact, "CPU repeats used different subset manifests")

    metrics = metric_comparison(first["metrics"], second["metrics"])
    write_metric_comparison(audit_root / "metric_comparison.csv", metrics.pop("rows"))
    excluded_runtime_rows = metrics.pop("excluded_runtime_rows")

    checkpoint_comparisons = {}
    for checkpoint_name, artifact_key in (("best", "best_checkpoint"), ("last", "last_checkpoint")):
        first_state = model_state(Path(first["artifacts"][artifact_key]))
        second_state = model_state(Path(second["artifacts"][artifact_key]))
        checkpoint_comparisons[checkpoint_name] = compare_states(first_state, second_state)

    exact_repeatability = metrics["exact_match"] and all(
        comparison["exact_match"] for comparison in checkpoint_comparisons.values()
    )
    projected_minutes = [
        float(summary["timing"]["projected_30_epoch_minutes"]) for summary in summaries
    ]
    average_projected_minutes = sum(projected_minutes) / len(projected_minutes)
    steady_state_projected_minutes = projected_minutes[-1]
    one_time_overhead_seconds = [
        max(
            0.0,
            float(summary["timing"]["total_wall_seconds_including_setup_and_final_validation"])
            - float(summary["timing"]["observed_train_seconds"])
            - float(summary["timing"]["observed_first_validation_seconds"]),
        )
        for summary in summaries
    ]
    conservative_projected_minutes = steady_state_projected_minutes + max(one_time_overhead_seconds) / 60
    target = float(base["runtime_guardrails_minutes"]["target"])
    stop = float(base["runtime_guardrails_minutes"]["stop_above"])
    if not exact_repeatability:
        recommendation = "REJECT CPU AS STRICTLY REPEATABLE"
    elif conservative_projected_minutes <= target:
        recommendation = "RECOMMEND CPU — REPEATABLE AND WITHIN TARGET"
    elif conservative_projected_minutes <= stop:
        recommendation = "RECOMMEND CPU IF MIGUEL APPROVES RUNTIME"
    else:
        recommendation = "REJECT CPU RUNTIME; USE DOCUMENTED MPS BEST EFFORT"

    summary = {
        "experiment_id": "Y8-UAV-PHASE8-CPU-DETERMINISM-AUDIT-v1",
        "phase": 8,
        "status": "PASS" if exact_repeatability else "FAIL",
        "technical_only": True,
        "performance_interpretation_prohibited": True,
        "authorized_by_miguel": audit["authorized_by_miguel"],
        "repeat_count": 2,
        "fixed_conditions": {
            "device": "cpu",
            "amp": False,
            "seed": base["training"]["seed"],
            "epochs": base["training"]["epochs"],
            "imgsz": base["training"]["imgsz"],
            "batch": base["training"]["batch"],
            "zero_augmentation": True,
            "same_initial_weights_sha256": base["weights"]["sha256"],
            "same_subset_manifest_sha256": first["subset"]["manifest_sha256"],
            "zero_final_event_references": True,
        },
        "metric_comparison": metrics,
        "excluded_runtime_field_comparison": excluded_runtime_rows,
        "checkpoint_model_tensor_comparison": checkpoint_comparisons,
        "exact_repeatability_observed": exact_repeatability,
        "timing": {
            "repeat_1": first["timing"],
            "repeat_2": second["timing"],
            "projected_30_epoch_minutes_each": projected_minutes,
            "projected_30_epoch_minutes_average": average_projected_minutes,
            "steady_state_projected_30_epoch_minutes": steady_state_projected_minutes,
            "maximum_observed_one_time_overhead_seconds": max(one_time_overhead_seconds),
            "conservative_projected_total_minutes": conservative_projected_minutes,
            "one_hour_target_met": conservative_projected_minutes <= target,
            "four_hour_stop_limit_met": conservative_projected_minutes <= stop,
        },
        "recommendation": recommendation,
        "artifacts": {
            "repeat_1_summary": first["artifacts"],
            "repeat_2_summary": second["artifacts"],
            "metric_comparison_csv": str(audit_root / "metric_comparison.csv"),
            "repeat_1_log": str(audit_root / "repeat_1.log"),
            "repeat_2_log": str(audit_root / "repeat_2.log"),
        },
        "limitations": [
            "Two identical one-epoch subset runs provide direct local evidence but do not prove "
            "repeatability for every future machine or software version.",
            "The 30-epoch timing projection scales batch times from the 115-building technical subset "
            "and remains approximate.",
            "No model-quality conclusion or model-selection decision may use these one-epoch metrics.",
        ],
    }
    write_json(audit_root / "summary.json", summary)
    logger.info(json.dumps(summary, indent=2, sort_keys=True), extra={"flush": True})


if __name__ == "__main__":
    main()
