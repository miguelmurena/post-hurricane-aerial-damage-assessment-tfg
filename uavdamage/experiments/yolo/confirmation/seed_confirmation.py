"""Single-run authorization, training and artifact checks for phase 12."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from uavdamage.experiments.experiment_files import (
    ROOT as ROOT,
    active_branch as active_branch,
    project_path,
    read_json,
    require,
    sha256_file as sha256_file,
    write_json,
)
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline

shared = yolo_baseline  # Historical module alias.

EPOCHS = 30


@dataclass(frozen=True)
class Confirmation:
    """Bind the identity and allowed status transitions to one registered run."""

    treatment: str
    condition: str
    seed: int
    run_id: str
    authorized: str
    in_progress: str
    complete: str
    failed: str

    def artifact_paths(self, config: Mapping[str, Any]) -> tuple[Path, ...]:
        """Resolve the registered output and report locations relative to the project root."""
        keys = ["output_root", "report_root", "failure_report", "handoff_report"]
        if self.treatment != "b00":
            keys.append("comparison_report")
        return tuple(project_path(config["artifacts"][key]) for key in keys)

    def consume_authorization(self, config_path: Path, config: dict[str, Any], update_operational_state) -> None:
        """Record the start and consume the one-use permission before training."""
        require(config["status"] == self.authorized, "Authorization cannot be consumed from this state")
        config["status"] = self.in_progress
        config["scientific_training_authorized"] = False
        config["authorization_consumed"] = True
        config["model_loading_authorized"] = False
        write_json(config_path, config)
        update_operational_state(self.in_progress, consumed=True, completed=False)

    def complete_authorization(
        self,
        config_path: Path,
        config: dict[str, Any],
        result: Mapping[str, Any],
        update_operational_state,
    ) -> None:
        """Store the completed result and the next review gate with training disabled."""
        config["status"] = self.complete
        config["scientific_training_authorized"] = False
        config["authorization_consumed"] = True
        config["scientific_training_completed"] = True
        config["model_loading_authorized"] = False
        config["scientific_result"] = dict(result)
        config["next_gate"] = result["next_gate"]
        write_json(config_path, config)
        update_operational_state(self.complete, consumed=True, completed=True, result=result)

    def mark_failed(self, config_path: Path, error: Exception, update_operational_state) -> None:
        """Record a failed attempt without restoring spent training authorization."""
        config = read_json(config_path)
        if config.get("authorization_consumed") is not True:
            return
        if config.get("scientific_training_completed") is True:
            return
        config["status"] = self.failed
        config["scientific_training_authorized"] = False
        config["model_loading_authorized"] = False
        failure = {
            "status": self.failed,
            "condition": self.condition,
            "seed": self.seed,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "authorization_consumed": True,
            "retry_authorized": False,
            "next_gate": "RETURN_FAILURE_TO_MIGUEL_DO_NOT_RERUN",
        }
        config["scientific_failure"] = failure
        config["next_gate"] = failure["next_gate"]
        write_json(config_path, config)
        write_json(self.artifact_paths(config)[2], failure)
        update_operational_state(self.failed, consumed=True, completed=False, result=failure)

    def build_b00(self, parent, build_prepared_run) -> dict[str, Any]:
        """Construct the baseline control for the confirmation seed."""
        run = build_prepared_run(parent, self.condition, self.seed)
        require(run["run_id"] == self.run_id, "Prepared B00 run ID changed")
        run["status"] = f"PHASE12_B00_SEED{self.seed}_SCIENTIFIC_IN_PROGRESS"
        gate = run["phase12_confirmation"]
        gate.update(
            {
                "scientific_training_authorized": True,
                "model_loading_authorized": True,
                "metrics_authorized": True,
                "authorization_id": f"Y8-UAV-B00-SEED{self.seed}-SCIENTIFIC-AUTH-v1",
                "authorized_scientific_runs": [self.run_id],
            }
        )
        run["phase11_candidate"] = {
            "purpose": f"PHASE12_PAIRED_REFERENCE_SEED{self.seed}",
            "control": "PAIRED_REFERENCE",
            "model_metrics_prohibited": False,
            "scientific_training_authorized": True,
            "other_seed_authorized": False,
            "other_candidate_authorized": False,
            "final_event_access_authorized": False,
        }
        run["phase11_screen"] = {
            "candidate_id": self.condition,
            "family": "PHASE12_CONFIRMATION_CONTROL",
            "seed": self.seed,
            "decision_label": "PAIRED_REFERENCE_ONLY_NO_INDIVIDUAL_DECISION",
            "keep_allowed_from_individual_run": False,
            "repeat_authorized": False,
            "claim_boundary": parent["datasets"]["interpretation_boundary"],
        }
        self.validate_training(run, 96, "B00")
        training = run["training"]
        require(
            all(float(value) == 0.0 for value in training["augmentation"].values()),
            "Augmentation entered B00",
        )
        require("phase11_augmentation" not in run, "Custom augmentation entered B00")
        require(yolo_baseline.augmentation_profile(run) is None, "Shared runner found B00 augmentation")
        return run

    def build_r160(self, parent, runtime_run, control) -> dict[str, Any]:
        """Derive the 160-pixel control configuration for a paired comparison."""
        run = runtime_run(parent, self.condition, self.seed)
        require(run["run_id"] == self.run_id, "Prepared R160 run ID changed")
        run["status"] = f"PHASE12_R160_SEED{self.seed}_SCIENTIFIC_IN_PROGRESS"
        gate = run["phase12_confirmation"]
        gate.update(
            {
                "authorization_id": f"Y8-UAV-R160-SEED{self.seed}-SCIENTIFIC-AUTH-v1",
                "authorized_scientific_runs": [self.run_id],
            }
        )
        run["phase11_candidate"].update(
            {
                "purpose": f"PHASE12_R160_SEED{self.seed}_CONFIRMATION",
                "control": control,
                "scientific_training_authorized": True,
            }
        )
        self.validate_training(run, 160, "R160")
        training = run["training"]
        require(
            all(float(value) == 0.0 for value in training["augmentation"].values()),
            "Augmentation entered R160",
        )
        require("phase11_augmentation" not in run, "Custom augmentation entered R160")
        require(yolo_baseline.augmentation_profile(run) is None, "Shared runner found R160 augmentation")
        return run

    def build_flips(self, parent, runtime_run, control, authorization_id) -> dict[str, Any]:
        """Apply the frozen flip treatment to the paired control configuration."""
        run = runtime_run(parent, self.condition, self.seed)
        require(run["run_id"] == self.run_id, "Prepared flips run ID changed")
        run["status"] = f"PHASE12_FLIPS_SEED{self.seed}_SCIENTIFIC_IN_PROGRESS"
        run["phase12_confirmation"].update(
            {
                "authorization_id": authorization_id,
                "authorized_scientific_runs": [self.run_id],
            }
        )
        run["phase11_candidate"].update(
            {
                "purpose": f"PHASE12_FLIPS_SEED{self.seed}_CONFIRMATION",
                "control": control,
                "scientific_training_authorized": True,
            }
        )
        self.validate_training(run, 160, "Flips")
        training = run["training"]
        require(
            all(float(value) == 0.0 for value in training["augmentation"].values()),
            "Unregistered Ultralytics augmentation entered flips",
        )
        profile = run["phase11_augmentation"]
        require(profile["train_only"] is True, "Flips left TRAIN-only scope")
        require(profile["validation_augmentation"] == "none", "Validation augmentation entered")
        require(profile["horizontal_probability"] == 0.5, "Horizontal probability changed")
        require(profile["vertical_probability"] == 0.5, "Vertical probability changed")
        require(profile["interpolation"] == "none", "Interpolation entered flips")
        require(profile["seed"] == self.seed, "Flips seed changed")
        require(yolo_baseline.augmentation_profile(run) == profile, "Shared runner rejected flips")
        require(
            yolo_baseline.trainer_class_for_config(run).augmentation_profile == profile,
            "Trainer did not bind the registered flips profile",
        )
        return run

    def validate_training(self, run, size, label):
        """Check the registered training parameters for the expected size and treatment."""
        training = run["training"]
        require(run["experiment_id"] == self.condition, "Unexpected experiment ID")
        require(training["epochs"] == EPOCHS, "Scientific run must use 30 epochs")
        require(training["imgsz"] == size, f"{label} must use {size}px input")
        require(training["batch"] == 16, "Batch changed")
        require(training["workers"] == 0, "Worker policy changed")
        require(training["seed"] == self.seed, "Seed changed")
        require(training["amp"] is False, "AMP changed")
        require(training["deterministic"] is True, "Determinism changed")
        require(training["patience"] == 0, "Early stopping entered science")
        require(training["save_period"] == 1, "Checkpoint schedule changed")

    def train_and_evaluate(self, config_path, config, validated, consume_authorization):
        """Write the validated inputs and consume the permission just before training."""
        run = validated["run"]
        rows = validated["rows"]
        audit = validated["audit"]
        environment = validated["environment"]
        output_root, report_root = self.artifact_paths(config)[:2]
        output_root.mkdir(parents=True, exist_ok=False)
        write_json(output_root / "authorization_snapshot.json", config)
        write_json(output_root / "input_audit.json", audit)
        write_json(output_root / f"resolved_phase12_{self.treatment}_seed{self.seed}_config.json", run)
        write_json(output_root / "environment.json", environment)

        # Consume the one-shot permission immediately before the first model load.
        consume_authorization(config_path, config)
        training = yolo_baseline.run_training(run, output_root, audit)
        require(training["epochs_completed"] == EPOCHS, "Scientific training did not complete 30 epochs")
        require(training["epoch_checkpoint_count"] == EPOCHS, "Scientific training lacks 30 checkpoints")
        require(training["model_metrics_extracted"] is True, "Scientific metrics remained locked")
        if self.treatment == "flips":
            require(training["zero_augmentation"] is False, "Registered flips were not used")
            require(training["registered_augmentation_profile"] == run["phase11_augmentation"], "Flips profile changed")
        else:
            require(training["zero_augmentation"] is True, f"{self.treatment.upper()} training used augmentation")

        summary = yolo_baseline.run_evaluation(run, output_root, rows, audit, training)
        require(summary["status"] == "COMPLETE", "Scientific evaluation did not complete")
        require(all(summary["checks"].values()), "A scientific exit check failed")
        summary["phase12_confirmation"] = copy.deepcopy(run["phase12_confirmation"])
        summary["phase12_confirmation"]["run_completed"] = True
        write_json(output_root / "summary.json", summary)
        sanitized = yolo_baseline.sanitized_summary(summary)
        write_json(report_root / "summary.json", sanitized)
        return training, summary, sanitized
