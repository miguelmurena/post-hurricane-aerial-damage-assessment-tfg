"""Validate and time a single epoch with all scientific metrics locked."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage.experiments.yolo.confirmation.advisor_experiment import (
    BASELINE_CONFIG, PROTOCOL_VERSION, ROOT, project_path, read_epoch_seconds_without_model_metrics,
    require, sha256_file, shared, timing_band, write_json,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class Timing:
    candidate_id: str
    run_id: str
    timing_root: Path
    sanitized_report: Path
    failure_report: Path
    name: str
    profile_key: str

    def validate_scope(self, candidate):
        """Reject any operation outside the registered candidate's permitted scope."""
        require(candidate["candidate_id"] == self.candidate_id, "Timing candidate changed")
        require(candidate["control"] == "Y8-UAV-R160", "R160 control changed")
        require(candidate["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
        require(
            candidate["transform_protocol_version"] == PROTOCOL_VERSION,
            "Advisor transform protocol changed",
        )
        require(candidate["allowed_timing_epochs"] == 1, "Timing epoch count changed")
        require(candidate["allowed_timing_seed"] == 17, "Timing seed changed")
        require(candidate["candidate_metrics_may_be_viewed"] is False, "Timing metrics unlocked")
        require(candidate["scientific_training_authorized"] is False, "Science entered timing")
        require(candidate["later_seed_authorized"] is False, "Another seed entered timing")
        require(candidate["repeat_authorized"] is False, "A repeat entered timing")
        require(
            candidate["next_candidate_preparation_authorized"] is False,
            "Another candidate entered timing",
        )
        require(candidate["external_search_authorized"] is False, "External search authorized")
        require(
            candidate["external_service_access_authorized"] is False,
            "External service access authorized",
        )
        require(candidate["final_event_access_authorized"] is False, "Final event authorized")

    def validate_state(self, candidate, state_path, path, authorized, expected_state):
        """Check the requested stage against the saved candidate and review gate."""
        dataset = candidate["dataset"]
        require(
            sha256_file(project_path(dataset["dataset_yaml"])) == dataset["expected_dataset_yaml_sha256"],
            "R160 dataset YAML changed",
        )

        state = json.loads(state_path.read_text(encoding="utf-8"))
        current = state["current_candidate"]
        require(state["status"] == expected_state, f"Operational {self.name} state changed")
        require(current["logical_id"] == self.candidate_id, f"{self.name} is not the current candidate")
        require(current["config"] == path.relative_to(ROOT).as_posix(), "State timing config changed")
        require(current["transform_protocol_version"] == PROTOCOL_VERSION, "State profile changed")
        require(
            current["timing_epoch_authorized"] is authorized,
            "State timing authorization changed",
        )
        require(current["timing_authorization_consumed"] is False, "State timing was consumed")
        require(current["timing_epoch_completed"] is False, "State timing is complete")
        require(current["scientific_training_authorized"] is False, "State authorizes science")
        require(current["later_seed_authorized"] is False, "State authorizes another seed")
        require(current["repeat_authorized"] is False, "State authorizes a repeat")
        require(current["final_event_access_authorized"] is False, "State authorizes final event")
        require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate unlocked")
        require(state["next_candidate_locked_until_miguel_review"] is True, "Owner-review lock missing")

    def command(self, args, load_candidate, validate_only, run_timing):
        """Dispatch a validation or execution request using the supplied stage callbacks."""
        config_path = args.config.resolve()
        candidate = load_candidate(config_path, require_timing_authorization=args.stage == "timing")
        if args.stage == "validate":
            validated = validate_only(candidate)
            logger.info(
                json.dumps(
                    {
                        "status": "PASS",
                        "candidate_id": self.candidate_id,
                        "samples": validated["input_audit"]["total"],
                        "train": validated["input_audit"]["counts"]["TRAIN"],
                        "validation": validated["input_audit"]["counts"]["VALIDATION"],
                        "seed": 17,
                        "epochs_started": 0,
                        "model_loaded": False,
                        "metrics_prohibited": True,
                        "timing_epoch_authorized": candidate["timing_epoch_authorized"],
                        "scientific_training_authorized": False,
                        "other_seed_authorized": False,
                        "other_candidate_authorized": False,
                        "laura_references": 0,
                        "laura_source_reads": 0,
                        "next_gate": candidate["next_gate"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return
        result = run_timing(config_path, candidate)
        logger.info(f"ADVISOR_{self.name.upper()}_TIMING_HANDOFF_BEGIN")
        logger.info(
            json.dumps(
                {
                    "status": result["status"],
                    "candidate_id": self.candidate_id,
                    "complete_timing_epochs": 1,
                    "measured_epoch_seconds": result[
                        "measured_epoch_seconds_including_validation_and_checkpoint"
                    ],
                    "observed_total_wall_seconds": result["observed_one_epoch_total_wall_seconds"],
                    "projected_30_epoch_minutes": result["projected_30_epoch_minutes"],
                    "time_band": result["time_band"],
                    "metrics_extracted_or_interpreted": False,
                    "scientific_training_completed": False,
                    "other_seed_run": False,
                    "other_candidate_run": False,
                    "laura_references": 0,
                    "laura_source_reads": 0,
                    "report": self.sanitized_report.relative_to(ROOT).as_posix(),
                    "report_sha256": sha256_file(self.sanitized_report),
                    "next_gate": result["next_gate"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        logger.info(f"ADVISOR_{self.name.upper()}_TIMING_HANDOFF_END")

    def update_authorization_state(
        self,
        state_path: Path,
        config_path: Path,
        candidate: dict[str, Any],
        status: str,
        completed: bool,
        timing_result: dict[str, Any] | None = None,
    ) -> None:
        """Persist the timing stage and synchronize its local review status."""
        candidate["timing_authorization_consumed"] = True
        candidate["timing_epoch_authorized"] = False
        candidate["timing_epoch_completed"] = completed
        candidate["status"] = status
        if timing_result is not None:
            candidate["timing_result"] = timing_result
            candidate["next_gate"] = timing_result["next_gate"]
        write_json(config_path, candidate)

        state = json.loads(state_path.read_text(encoding="utf-8"))
        current = state["current_candidate"]
        current["timing_authorization_consumed"] = True
        current["timing_epoch_authorized"] = False
        current["timing_epoch_completed"] = completed
        if timing_result is not None:
            current["timing_result"] = timing_result
            current["next_gate"] = timing_result["next_gate"]
        if self.name == "Gaussian":
            current["status"] = status
        state["status"] = f"ADVISOR_{self.name.upper()}_{status}"
        gate = state["current_advisor_preparation_gate"]
        gate["status"] = f"ROT3_{status}" if self.name == "ROT3" else status
        gate["timing_authorization_consumed"] = True
        gate["timing_epoch_authorized"] = False
        gate["timing_epoch_completed"] = completed
        if timing_result is not None:
            gate["timing_result"] = timing_result
            gate["required_actions"] = [timing_result["next_gate"]]
            review_gate = state["current_review_gate"]
            review_gate["status"] = "TIMING_COMPLETE_WAITING_SCIENTIFIC_AUTHORIZATION"
            review_gate["required_action"] = timing_result["next_gate"]
        write_json(state_path, state)

    def validate_preparation(self, candidate, require_timing_authorization):
        """Check candidate evidence and return whether the timing run is authorized."""
        authorized = candidate["status"] == "TIMING_EPOCH_AUTHORIZED_NOT_STARTED"
        require(
            candidate["status"]
            in {
                "TIMING_EPOCH_PREPARED_AWAITING_MIGUEL_AUTHORIZATION",
                "TIMING_EPOCH_AUTHORIZED_NOT_STARTED",
            },
            f"{self.name} timing status changed",
        )
        if require_timing_authorization:
            require(authorized, f"{self.name} timing is not authorized")
        require(
            candidate["timing_epoch_authorized"] is authorized,
            f"{self.name} timing authorization state changed",
        )
        require(candidate["timing_authorization_consumed"] is False, "Timing permission consumed")
        require(candidate["timing_epoch_completed"] is False, "Timing already complete")
        if authorized:
            authorization = candidate["timing_authorization"]
            require(isinstance(authorization, dict), "Owner timing authorization is missing")
            require(authorization["approved_by"] == "Miguel", "Owner authorization is missing")
            require(authorization["epochs"] == 1 and authorization["seed"] == 17, "Authorization changed")
            require(authorization["device"] == "cpu", "Timing device changed")
            require(authorization["input_size"] == 160, "Authorized input size changed")
            require(authorization["train_samples"] == 2270, "Authorized TRAIN count changed")
            require(authorization["validation_samples"] == 972, "Authorized VALIDATION count changed")
            require(authorization["metrics_prohibited"] is True, "Timing metrics are not prohibited")
            require(authorization["retry_authorized"] is False, "A timing retry was authorized")
            require(authorization["scientific_training_authorized"] is False, "Science was authorized")
            require(authorization["other_seed_authorized"] is False, "Another seed was authorized")
            require(authorization["other_candidate_authorized"] is False, "Another candidate was authorized")
            require(authorization["final_event_access_authorized"] is False, "Final event was authorized")
            require(
                authorization["split_rebuild_or_remap_authorized"] is False,
                "The frozen split was changed",
            )
        else:
            require(candidate["timing_authorization"] is None, "Unapproved timing details entered config")

        preparation_path = project_path(candidate["preparation_config"])
        require(preparation_path.is_file(), "Advisor preparation config is missing")
        require(
            sha256_file(preparation_path) == candidate["expected_preparation_config_sha256"],
            "Advisor preparation config changed",
        )
        preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
        require(preparation["status"] == "PREPARED_NO_TRAINING", "Preparation status changed")
        require(preparation["timing_epoch_authorized"] is False, "Preparation-only scope changed")
        require(preparation["scientific_training_authorized"] is False, "Preparation unlocked science")
        require(
            preparation["profiles"][self.candidate_id] == candidate["profile"],
            f"Frozen {self.name} profile changed",
        )
        require(
            preparation["split_protocol_decision"]["status"]
            == "RESOLVED_BY_MIGUEL_RETAIN_FROZEN_WITHIN_SOURCE_SPLIT",
            "Frozen split decision changed",
        )
        return authorized

    def audit_reports(self, candidate):
        """Read and verify the static and loader audits required for timing."""
        evidence = candidate["preparation_evidence"]
        static_path = project_path(evidence["sanitized_report"])
        loader_path = project_path(evidence["sanitized_loader_report"])
        require(static_path.is_file() and loader_path.is_file(), "No-training evidence is missing")
        require(
            sha256_file(static_path) == evidence["expected_sanitized_report_sha256"],
            "Static no-training report changed",
        )
        require(
            sha256_file(loader_path) == evidence["expected_sanitized_loader_report_sha256"],
            "Loader no-training report changed",
        )
        static = json.loads(static_path.read_text(encoding="utf-8"))
        loader = json.loads(loader_path.read_text(encoding="utf-8"))
        require(static["status"] == "PASS_VISUAL_APPROVED_NO_TRAINING", "Static gate changed")
        require(loader["status"] == "PASS", "Loader gate changed")
        require(static["scope"]["timing_epochs_run"] == 0, "A prior timing epoch entered evidence")
        require(static["scope"]["scientific_epochs_run"] == 0, "A scientific epoch entered evidence")
        return static, loader

    def build_timing_config(self, candidate: dict[str, Any]) -> dict[str, Any]:
        """Build the single-epoch timing configuration with scientific metrics locked."""
        baseline = shared.load_config(BASELINE_CONFIG)
        run = copy.deepcopy(baseline)
        run.pop("completion", None)
        dataset = candidate["dataset"]
        run.update(
            {
                "experiment_id": self.candidate_id,
                "run_id": self.run_id,
                "phase": 11,
                "status": "TIMING_ONLY_METRICS_PROHIBITED",
                "dataset_id": dataset["dataset_id"],
                "dataset_summary": dataset["dataset_summary"],
                "materialized_manifest": dataset["materialized_manifest"],
                "dataset_yaml": dataset["dataset_yaml"],
                "expected_dataset_sha256": dataset["expected_dataset_sha256"],
                "expected_effective_assignment_sha256": dataset["expected_effective_assignment_sha256"],
                "expected_materialized_manifest_sha256": dataset["expected_materialized_manifest_sha256"],
                "expected_counts": copy.deepcopy(dataset["expected_counts"]),
                "output_root": str(self.timing_root),
                "sanitized_report_root": str(self.sanitized_report.parent),
                "phase11_augmentation": copy.deepcopy(candidate["profile"]),
                "phase11_candidate": {
                    "purpose": "TIMING_ONLY",
                    "control": "Y8-UAV-R160",
                    "transform_protocol_version": PROTOCOL_VERSION,
                    "metrics_used_for_scientific_selection": False,
                    "model_metrics_prohibited": True,
                    "scientific_training_authorized": False,
                    "other_seed_authorized": False,
                    "other_candidate_authorized": False,
                    "final_event_access_authorized": False,
                },
            }
        )
        run["training"]["epochs"] = 1
        run["training"]["imgsz"] = 160
        run["training"]["seed"] = 17
        run["training"]["run_name"] = self.run_id
        self.validate_timing_config(candidate, baseline, run)
        return run

    def validate_timing_config(
        self, candidate: dict[str, Any], baseline: dict[str, Any], run: dict[str, Any]
    ) -> None:
        """Reject changes to the timing budget or the candidate's frozen settings."""
        require(run["experiment_id"] == self.candidate_id, "Unexpected timing candidate")
        require(run["phase"] == 11, "Timing phase changed")
        for key in ("weights", "environment", "evaluation", "final_event_seal", "protocol_id"):
            require(run[key] == baseline[key], f"Frozen setting changed: {key}")
        require(run["expected_counts"] == candidate["dataset"]["expected_counts"], "Population changed")
        training = run["training"]
        require(training["epochs"] == 1, "Timing must run exactly one epoch")
        require(training["imgsz"] == 160, "R160 input size changed")
        require(training["batch"] == 16, "Batch changed")
        require(training["seed"] == 17, "Timing seed changed")
        require(training["workers"] == 0, "Worker policy changed")
        require(training["amp"] is False, "AMP changed")
        require(training["deterministic"] is True, "Determinism changed")
        require(training["patience"] == 0, "Early stopping entered timing")
        require(training["save_period"] == 1, "Checkpoint policy changed")
        require(
            all(float(value) == 0.0 for value in training["augmentation"].values()),
            "An unregistered Ultralytics augmentation entered timing",
        )
        require(run["phase11_augmentation"] == candidate["profile"], f"{self.name} profile changed")
        require(shared.augmentation_profile(run) == candidate["profile"], f"Shared runner rejected {self.name}")
        require(
            shared.trainer_class_for_config(run).augmentation_profile == candidate["profile"],
            f"Trainer did not bind the {self.name} profile",
        )
        require(run["phase11_candidate"]["model_metrics_prohibited"] is True, "Metrics unlocked")
        require(
            run["phase11_candidate"]["scientific_training_authorized"] is False,
            "Scientific training unlocked",
        )

    def run_timing(self, config_path, candidate, validate_only, update_authorization_state) -> dict[str, Any]:
        """Measure one authorized epoch and report the projected cost without model scores."""
        require(
            not self.sanitized_report.exists(), f"Refusing to overwrite timing report: {self.sanitized_report}"
        )
        require(
            not self.failure_report.exists(), f"A prior timing attempt already exists: {self.failure_report}"
        )
        require(not self.timing_root.exists(), f"Refusing to overwrite or repeat timing: {self.timing_root}")

        validated = validate_only(candidate)
        run = validated["run_config"]
        input_audit = validated["input_audit"]
        environment = validated["environment"]
        self.timing_root.mkdir(parents=True, exist_ok=False)
        write_json(
            self.timing_root / "authorization_snapshot.json",
            {
                **candidate["timing_authorization"],
                "candidate_id": self.candidate_id,
                "scientific_metrics_may_be_read": False,
            },
        )
        write_json(self.timing_root / "input_audit.json", input_audit)
        write_json(self.timing_root / "resolved_timing_config.json", run)
        write_json(self.timing_root / "environment.json", environment)

        update_authorization_state(config_path, candidate, "TIMING_ATTEMPT_IN_PROGRESS", False)
        training = shared.run_training(run, self.timing_root, input_audit)
        require(training["model_metrics_extracted"] is False, "Shared runner extracted prohibited metrics")
        epoch_seconds = read_epoch_seconds_without_model_metrics(Path(training["results_csv"]))
        projected_minutes = epoch_seconds * 30.0 / 60.0
        band = timing_band(projected_minutes, candidate)
        next_gate = (
            f"HARD_STOP_DO_NOT_AUTHORIZE_{self.name.upper()}_SCIENTIFIC_RUN"
            if band == "HARD_STOP_ABOVE_FOUR_HOURS"
            else (
                f"MIGUEL_REVIEWS_TIME_AND_SEPARATELY_AUTHORIZES_OR_REJECTS_THE_30_EPOCH_SEED17_"
                f"{self.name.upper()}_SCIENTIFIC_RUN"
            )
        )
        timing_result = {
            "status": "PASS",
            "report": self.sanitized_report.relative_to(ROOT).as_posix(),
            "complete_timing_epochs": 1,
            "measured_epoch_seconds": epoch_seconds,
            "observed_total_wall_seconds": training["timing"]["total_wall_seconds"],
            "projected_30_epoch_minutes": projected_minutes,
            "time_band": band,
            "metrics_extracted_or_interpreted": False,
            "scientific_training_completed": False,
            "other_seed_run": False,
            "other_candidate_run": False,
            "laura_references": 0,
            "laura_source_reads": 0,
            "next_gate": next_gate,
        }
        result = {
            "status": "PASS",
            "candidate_id": self.candidate_id,
            "transform_protocol_version": PROTOCOL_VERSION,
            "control": "Y8-UAV-R160",
            "purpose": "one temporary timing epoch only",
            "seed": 17,
            "train_samples": 2270,
            "validation_samples": 972,
            "complete_timing_epochs": 1,
            "measured_epoch_seconds_including_validation_and_checkpoint": epoch_seconds,
            "observed_one_epoch_total_wall_seconds": training["timing"]["total_wall_seconds"],
            "projected_30_epoch_minutes": projected_minutes,
            "time_band": band,
            "model_metrics_prohibited": True,
            "trainer_console_auto_emitted_metrics": True,
            "metrics_extracted_to_timing_report": False,
            "metrics_interpreted": False,
            "metrics_used_for_scientific_selection": False,
            "scientific_training_completed": False,
            "other_seed_run": False,
            "other_candidate_run": False,
            "preparation_config_sha256": candidate["expected_preparation_config_sha256"],
            "static_report_sha256": candidate["preparation_evidence"]["expected_sanitized_report_sha256"],
            "loader_report_sha256": candidate["preparation_evidence"][
                "expected_sanitized_loader_report_sha256"
            ],
            "split_interpretation_boundary": candidate["dataset"]["interpretation_boundary"],
            "checks": {
                "same_initial_weights": True,
                "same_seed_17": True,
                "same_full_population": input_audit["total"] == 3242,
                "same_frozen_train_validation_roles": input_audit["counts"]
                == {"TRAIN": 2270, "VALIDATION": 972},
                "one_epoch_only": training["epochs_completed"] == 1,
                "one_epoch_checkpoint_written": training["epoch_checkpoint_count"] == 1,
                self.profile_key: training["registered_augmentation_profile"] == candidate["profile"],
                "validation_augmentation_none": candidate["profile"]["validation_augmentation"] == "none",
                "model_metrics_not_extracted": training["model_metrics_extracted"] is False,
                "metrics_not_used_for_selection": True,
                "zero_final_event_references": input_audit["final_event_audit"]["sealed_references"] == 0,
                "zero_final_event_source_reads": input_audit["source_data_reads_from_final_event"] == 0,
                "scientific_training_not_run": True,
                "other_seed_not_run": True,
                "other_candidate_not_run": True,
                "split_not_rebuilt_or_remapped": True,
            },
            "next_gate": next_gate,
        }
        require(all(result["checks"].values()), f"A {self.name} timing safety check failed")
        write_json(self.timing_root / "result.json", {**result, "training_completion": training})
        write_json(self.sanitized_report, result)
        timing_result["report_sha256"] = sha256_file(self.sanitized_report)
        update_authorization_state(
            config_path,
            candidate,
            "TIMING_EPOCH_COMPLETE_WAITING_MIGUEL_TIME_REVIEW",
            True,
            timing_result,
        )
        return result
