#!/usr/bin/env python3
"""Run the 30-epoch scientific training for Y8-UAV-COMBO-M125-R160.

Seeds 17 and 29 only. Miguel authorized two seeds on 2026-08-16, which is a
declared deviation from the frozen paired ladder 17/29/43: the registered
"win 2 of 3 paired seeds" rule cannot be applied, and this row is therefore not
directly comparable with B00, M10 or R160. That limitation is written into
every artifact this script produces.

Stages:

``approve``   record Miguel's time approval after he has seen the timing epoch.
              This is his authorization act; nothing trains here.
``validate``  resolve and check the run configuration without training.
``train``     the 30 epochs.
``all``       train, evaluate, and write the summary and the control comparison.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.experiments.yolo.phase11 import audit_yolov8_uav_phase11_p06_combo as combo_audit

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_combo_m125_r160.json"
CANDIDATE_ID = "Y8-UAV-COMBO-M125-R160"
AUTHORIZED_SEEDS = (17, 29)
TIMING_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-COMBO-M125-R160/timing_epoch.json"
CONTROL_REPORT_ROOT = ROOT / "reports/yolov8_uav/Y8-UAV-R160"

SEED_LIMITATION = (
    "Two seeds (17, 29) were authorized by Miguel on 2026-08-16 instead of the frozen "
    "paired ladder 17/29/43. The registered 'win 2 of 3 paired seeds' rule cannot be "
    "applied, and this row is not directly comparable with B00, M10 or R160."
)
COMBINED_LIMITATION = (
    "Against Y8-UAV-B00 this row changes two variables at once (context margin and input "
    "resolution). Only the comparison against Y8-UAV-R160 is single-variable, and it "
    "measures the simple effect of a 12.5 percent margin at 160px, not the margin x "
    "resolution interaction, because +12.5 percent was never run alone at 96px."
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_candidate(path: Path, stage: str) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["candidate_id"] == CANDIDATE_ID, "This runner only serves the combo candidate")
    require(config["control"] == "Y8-UAV-R160", "The combo control changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["dataset"]["materialized"] is True, "The combo dataset is not materialized")
    require(
        config["no_training_result"]["status"]
        == "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        "The no-training gate has not passed",
    )
    require(tuple(config["scientific_seeds"]) == AUTHORIZED_SEEDS, "The authorized seed set changed")
    require(config["decision_rule"]["keep_allowed"] is False, "No phase-11 row may produce KEEP")
    if stage == "approve":
        require(
            config["timing_epoch_completed"] is True,
            "Approve the time only after the timing epoch has run",
        )
        return config
    require(
        config["scientific_training_authorized"] is True,
        "Scientific training requires Miguel's time approval: run --stage approve first",
    )
    return config


def approve_time(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    require(TIMING_REPORT.is_file(), "The timing report is missing")
    timing = json.loads(TIMING_REPORT.read_text(encoding="utf-8"))
    require(timing["status"] == "PASS", "The timing epoch did not pass")
    projected = float(timing["projected_30_epoch_minutes"])
    require(
        projected <= float(config["cost"]["hard_stop_above_minutes"]),
        f"Projected {projected:.2f} minutes per run is above the frozen hard stop; "
        "this run is blocked and needs a separate methodology decision",
    )
    config["scientific_training_authorized"] = True
    config["status"] = "SCIENTIFIC_TRAINING_AUTHORIZED_NOT_STARTED"
    config["cost"]["approved_projection_minutes_per_run"] = projected
    config["cost"]["approved_by"] = "Miguel"
    config["cost"]["approval_basis"] = "measured one-epoch timing on seed 17"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "approved_projection_minutes_per_run": projected,
        "approved_total_minutes_two_seeds": projected * 2.0,
        "seeds_authorized": list(AUTHORIZED_SEEDS),
        "epochs_started": 0,
        "next_gate": "RUN_SEED_17_THEN_SEED_29",
    }


def build_run_config(config: dict[str, Any], seed: int) -> dict[str, Any]:
    run = combo_audit.build_training_config(config, seed=seed, epochs=30)
    run_id = f"{CANDIDATE_ID}__margin_125_resolution_160__seed{seed}"
    run.update(
        {
            "run_id": run_id,
            "status": "IN_PROGRESS",
            "output_root": f"outputs/yolov8_uav/{CANDIDATE_ID}/{run_id}",
            "sanitized_report_root": f"reports/yolov8_uav/{CANDIDATE_ID}/seed{seed}",
            "phase11_candidate": {
                "candidate_id": CANDIDATE_ID,
                "control": "Y8-UAV-R160",
                "candidate_type": "DATASET_LEVEL_COMBINED_MARGIN_AND_RESOLUTION",
                "changed_variable_vs_control": config["variant"]["changed_variable_vs_control"],
                "changed_variables_vs_baseline": config["variant"]["changed_variables"],
                "seed": seed,
                "seeds_authorized": list(AUTHORIZED_SEEDS),
                "decision_label": "TWO SEED SCREEN IN PROGRESS",
                "keep_or_definitive_reject_allowed": False,
                "seed_ladder_deviation": SEED_LIMITATION,
                "combined_variable_limitation": COMBINED_LIMITATION,
            },
        }
    )
    run["training"]["run_name"] = run_id
    combo_audit.validate_training_config(config, run, seed=seed, epochs=30)
    require(run["training"]["epochs"] == 30, "The scientific run must be 30 epochs")
    return run


def validate_run(config: dict[str, Any], seed: int):
    run = build_run_config(config, seed)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(input_audit["total"] == 3242, "The full combo population was not used")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["zero_augmentation"], "Augmentation entered the scientific run")
    require(
        input_audit["final_event_audit"]["sealed_references"] == 0,
        "Final event entered the scientific run",
    )
    require(
        input_audit["source_data_reads_from_final_event"] == 0, "Final-event source was read"
    )
    return run, rows, input_audit, environment


def completed_training(output_root: Path) -> dict[str, Any] | None:
    path = output_root / "training_complete.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(payload.get("status") == "PASS", "The completed training record is not PASS")
    require(payload.get("epochs_completed") == 30, "The completed training has the wrong epoch count")
    require(
        payload.get("epoch_checkpoint_count") == 30,
        "The completed training has missing checkpoints",
    )
    return payload


def record_completed_seed(config_path: Path, config: dict[str, Any], seed: int) -> None:
    completed = list(config.get("completed_scientific_seeds", []))
    if seed not in completed:
        completed.append(seed)
        completed.sort()
    config["completed_scientific_seeds"] = completed
    if set(completed) == set(AUTHORIZED_SEEDS):
        config["status"] = "BOTH_AUTHORIZED_SEEDS_COMPLETE_WAITING_MIGUEL_REVIEW"
    else:
        config["status"] = "SCIENTIFIC_TRAINING_IN_PROGRESS"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def control_summary(seed: int) -> dict[str, Any] | None:
    path = CONTROL_REPORT_ROOT / f"seed{seed}" / "summary.json"
    if not path.is_file():
        path = CONTROL_REPORT_ROOT / "summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_control_comparison(
    config: dict[str, Any], seed: int, summary: dict[str, Any], report_root: Path
) -> dict[str, Any]:
    control = control_summary(seed)
    comparison: dict[str, Any] = {
        "candidate_id": CANDIDATE_ID,
        "control": "Y8-UAV-R160",
        "seed": seed,
        "single_variable_against_control": "context margin 0 to 12.5 percent at 160px",
        "limitations": [SEED_LIMITATION, COMBINED_LIMITATION] + list(config["limitations"]),
        "keep_allowed": False,
        "decision_owner": "Miguel",
        "decision_status": "PENDING_MIGUEL_REVIEW",
    }
    if control is None:
        comparison["status"] = "CONTROL_SUMMARY_NOT_FOUND"
        comparison["note"] = (
            "The R160 sanitized summary for this seed was not found; compare manually "
            "against reports/yolov8_uav/Y8-UAV-R160 before drawing any conclusion."
        )
    else:
        comparison["status"] = "PASS"
        for key in (
            "pooled_macro_f1",
            "pooled_weighted_f1",
            "balanced_accuracy",
            "major_recall",
            "destroyed_recall",
            "combined_major_destroyed_recall",
            "dangerous_false_negative_count",
        ):
            candidate_value = summary.get(key)
            control_value = control.get(key)
            if isinstance(candidate_value, (int, float)) and isinstance(
                control_value, (int, float)
            ):
                comparison[key] = {
                    "candidate": candidate_value,
                    "control": control_value,
                    "delta": candidate_value - control_value,
                }
    yolo_baseline.write_json(report_root / f"comparison_to_r160_seed{seed}.json", comparison)
    return comparison


def run_seed(config_path: Path, config: dict[str, Any], seed: int, stage: str) -> dict[str, Any]:
    require(seed in AUTHORIZED_SEEDS, f"Unauthorized seed: {seed}")
    run, rows, input_audit, environment = validate_run(config, seed)
    if stage == "validate":
        return {
            "status": "PASS",
            "candidate_id": CANDIDATE_ID,
            "seed": seed,
            "epochs_started": 0,
            "samples": input_audit["total"],
            "next_gate": "RUN_THE_TRAIN_OR_ALL_STAGE",
        }

    output_root = project_path(run["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    yolo_baseline.write_json(output_root / "input_audit.json", input_audit)
    yolo_baseline.write_json(output_root / "resolved_combo_config.json", run)
    yolo_baseline.write_json(output_root / "environment.json", environment)
    yolo_baseline.write_json(
        output_root / "authorization_snapshot.json",
        {
            "approved_by": config["authorization"]["approved_by"],
            "approval_date": config["authorization"]["approval_date"],
            "authorized_scope": config["authorization"]["scope"],
            "seeds_authorized": list(AUTHORIZED_SEEDS),
            "seed_ladder_deviation": SEED_LIMITATION,
            "combined_variable_limitation": COMBINED_LIMITATION,
            "approved_projection_minutes_per_run": config["cost"].get(
                "approved_projection_minutes_per_run"
            ),
        },
    )

    existing_summary = output_root / "summary.json"
    if existing_summary.is_file():
        summary = json.loads(existing_summary.read_text(encoding="utf-8"))
        require(summary.get("status") == "COMPLETE", "The existing summary is not complete")
        logger.info(f"PASS reused complete combo seed {seed}", extra={"flush": True})
        record_completed_seed(config_path, config, seed)
        return summary

    training = completed_training(output_root)
    if training is None:
        training = yolo_baseline.run_training(run, output_root, input_audit)
    else:
        logger.info(f"PASS reused completed training for combo seed {seed}", extra={"flush": True})
    if stage == "train":
        return training

    summary = yolo_baseline.run_evaluation(run, output_root, rows, input_audit, training)
    summary["phase11_candidate"] = copy.deepcopy(run["phase11_candidate"])
    summary["phase11_candidate"]["run_completed"] = True
    summary["limitations"] = list(summary.get("limitations", [])) + [
        SEED_LIMITATION,
        COMBINED_LIMITATION,
    ]
    yolo_baseline.write_json(output_root / "summary.json", summary)

    report_root = project_path(run["sanitized_report_root"])
    sanitized = yolo_baseline.sanitized_summary(summary)
    yolo_baseline.write_json(report_root / "summary.json", sanitized)
    write_control_comparison(config, seed, sanitized, report_root)
    record_completed_seed(config_path, config, seed)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, choices=AUTHORIZED_SEEDS)
    parser.add_argument(
        "--stage", choices=("approve", "validate", "train", "all"), default="validate"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_candidate(args.config, args.stage)

    if args.stage == "approve":
        result = approve_time(args.config, config)
        logger.info(json.dumps(result, indent=2, sort_keys=True))
        return

    require(args.seed is not None, "A seed is required: --seed 17 or --seed 29")
    result = run_seed(args.config, config, args.seed, args.stage)
    handoff = {
        "status": result.get("status", "PASS"),
        "candidate_id": CANDIDATE_ID,
        "seed": args.seed,
        "stage": args.stage,
        "keep_allowed": False,
        "seed_ladder_deviation": SEED_LIMITATION,
        "combined_variable_limitation": COMBINED_LIMITATION,
        "decision_owner": "Miguel",
        "next_gate": (
            "REQUEST_SEPARATE_AUTHORIZATION_BEFORE_PREPARING_ANY_NEXT_CANDIDATE"
            if args.stage == "all"
            else "CONTINUE_THE_AUTHORIZED_STAGE"
        ),
    }
    logger.info("COMBO_SCIENTIFIC_HANDOFF_BEGIN")
    logger.info(json.dumps(handoff, indent=2, sort_keys=True))
    logger.info("COMBO_SCIENTIFIC_HANDOFF_END")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        failure = {
            "status": "FAIL",
            "candidate_id": CANDIDATE_ID,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "rerun_authorized": False,
            "instruction": "DO_NOT_RERUN_RETURN_THIS_BLOCK",
        }
        logger.error("COMBO_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        logger.error(json.dumps(failure, indent=2, sort_keys=True))
        logger.error("COMBO_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
