#!/usr/bin/env python3

"""Build and audit five leave-one-orthomosaic-out R160 manifests.

Only existing CSV/JSON metadata are read. The script does not open imagery,
annotations, model weights, predictions, or the sealed final-event sources.
It writes local manifests that are not directly executable training datasets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_orthomosaic_looo.json"

R160_REQUIRED_COLUMNS = {
    "sample_id",
    "future_split",
    "dataset_role",
    "source_file",
    "event",
    "label",
    "class_id",
    "building_id",
    "building_group_id",
    "split_group_id",
    "image_path",
    "label_path",
    "validity_path",
    "image_file_sha256",
    "label_sha256",
    "validity_sha256",
    "width",
    "height",
    "augmentation_applied",
    "dark_rgb_validity_used",
    "global_auto_contrast_applied",
    "median_3x3_applied",
    "variant_id",
    "geometry_variant",
    "context_margin_fraction",
    "oracle_treatment_applied",
}
MASTER_REQUIRED_COLUMNS = {
    "sample_id",
    "source_file",
    "event",
    "label",
    "class_id",
    "building_id",
    "building_group_id",
    "orthomosaic_group",
    "flight_group",
    "sequence_group",
    "exact_duplicate_group",
    "perceptual_duplicate_group",
    "eligibility_status",
    "publisher_partition",
    "project_development_override",
}
MERGED_MASTER_FIELDS = (
    "orthomosaic_group",
    "flight_group",
    "sequence_group",
    "exact_duplicate_group",
    "perceptual_duplicate_group",
    "eligibility_status",
    "publisher_partition",
    "project_development_override",
)
MATCHED_FIELDS = (
    "source_file",
    "event",
    "label",
    "class_id",
    "building_id",
    "building_group_id",
)
OUTPUT_FIELDS = (
    "protocol_id",
    "fold_id",
    "held_out_source",
    "fold_role",
    "augmentation_allowed",
    "sample_id",
    "source_file",
    "event",
    "label",
    "class_id",
    "building_id",
    "building_group_id",
    "split_group_id",
    "orthomosaic_group",
    "flight_group",
    "sequence_group",
    "exact_duplicate_group",
    "perceptual_duplicate_group",
    "legacy_future_split",
    "legacy_dataset_role",
    "image_path",
    "label_path",
    "validity_path",
    "image_file_sha256",
    "label_sha256",
    "validity_sha256",
    "width",
    "height",
    "variant_id",
    "geometry_variant",
    "context_margin_fraction",
    "augmentation_applied",
    "dark_rgb_validity_used",
    "global_auto_contrast_applied",
    "median_3x3_applied",
    "oracle_treatment_applied",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare and audit metadata-only orthomosaic folds."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--require-pass",
        action="store_true",
        help="Return a non-zero status if split-integrity checks fail.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def resolve_path(value: str, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        rows = [
            {key: str(value).strip() for key, value in row.items()}
            for row in reader
        ]
        return rows, list(reader.fieldnames or [])


def require_columns(
    fieldnames: Iterable[str], required: set[str], name: str
) -> None:
    missing = sorted(required.difference(fieldnames))
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(missing)}")


def duplicate_values(rows: Iterable[dict[str, str]], field: str) -> list[str]:
    counts = Counter(row[field] for row in rows)
    return sorted(value for value, count in counts.items() if count > 1)


def normalized_token(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    return " ".join(value.casefold().strip().split())


def class_counts(
    rows: Iterable[dict[str, str]], labels: Iterable[str]
) -> dict[str, int]:
    counts = Counter(row["label"] for row in rows)
    return {label: counts.get(label, 0) for label in labels}


def values_crossing_sources(
    rows: Iterable[dict[str, str]], field: str
) -> dict[str, list[str]]:
    membership: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        membership[row[field]].add(row["source_file"])
    return {
        value: sorted(sources)
        for value, sources in sorted(membership.items())
        if len(sources) > 1
    }


def forbidden_final_event_references(
    rows: Iterable[dict[str, str]], seal: dict[str, Any]
) -> list[dict[str, str]]:
    aliases = [
        normalized_token(value)
        for value in seal.get("event_aliases", [])
        if normalized_token(value)
    ]
    sources = [
        normalized_token(value)
        for value in seal.get("sealed_source_identifiers", [])
        if normalized_token(value)
    ]
    findings: list[dict[str, str]] = []
    for row in rows:
        for field, raw_value in row.items():
            value = normalized_token(raw_value)
            matched = next(
                (
                    token
                    for token in aliases + sources
                    if token and token in value
                ),
                None,
            )
            if matched:
                findings.append(
                    {
                        "sample_id": row.get("sample_id", ""),
                        "field": field,
                        "matched_token": matched,
                    }
                )
    return findings


def merged_rows(
    r160_rows: list[dict[str, str]], master_rows: list[dict[str, str]]
) -> tuple[list[dict[str, str]], list[str]]:
    master_by_id = {row["sample_id"]: row for row in master_rows}
    rows: list[dict[str, str]] = []
    mismatches: list[str] = []
    for row in r160_rows:
        master = master_by_id.get(row["sample_id"])
        if master is None:
            mismatches.append(f"missing_master::{row['sample_id']}")
            continue
        for field in MATCHED_FIELDS:
            if row[field] != master[field]:
                mismatches.append(f"{field}::{row['sample_id']}")
        result = dict(row)
        for field in MERGED_MASTER_FIELDS:
            result[field] = master[field]
        rows.append(result)
    return rows, mismatches


def output_row(
    row: dict[str, str], protocol_id: str, fold_id: str, held_out: str
) -> dict[str, str]:
    is_validation = row["source_file"] == held_out
    role = "validation" if is_validation else "train"
    result = {
        "protocol_id": protocol_id,
        "fold_id": fold_id,
        "held_out_source": held_out,
        "fold_role": role,
        "augmentation_allowed": "False" if is_validation else "True",
        "legacy_future_split": row["future_split"],
        "legacy_dataset_role": row["dataset_role"],
    }
    for field in OUTPUT_FIELDS:
        if field not in result:
            result[field] = row.get(field, "")
    return result


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def fold_group_overlaps(
    rows: list[dict[str, str]], fields: Iterable[str]
) -> dict[str, list[str]]:
    train = [row for row in rows if row["fold_role"] == "train"]
    validation = [row for row in rows if row["fold_role"] == "validation"]
    overlaps: dict[str, list[str]] = {}
    for field in fields:
        shared = sorted(
            {row[field] for row in train}
            & {row[field] for row in validation}
        )
        if shared:
            overlaps[field] = shared
    return overlaps


def _audit_source_rows(input_path, master_path, seal_path, config):
    """Check manifest identities, source isolation and the frozen input hashes before building folds."""
    input_hash = sha256_file(input_path)
    master_hash = sha256_file(master_path)
    seal_hash = sha256_file(seal_path)
    r160_rows, r160_fields = read_csv(input_path)
    master_rows, master_fields = read_csv(master_path)
    require_columns(r160_fields, R160_REQUIRED_COLUMNS, "R160 manifest")
    require_columns(master_fields, MASTER_REQUIRED_COLUMNS, "master manifest")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))

    labels = list(config["expected_labels"])
    expected_sources = [fold["held_out_source"] for fold in config["folds"]]
    eligible_master = [
        row
        for row in master_rows
        if row["eligibility_status"] == config["eligible_status"]
    ]
    rows, metadata_mismatches = merged_rows(r160_rows, master_rows)

    repeated_r160_ids = duplicate_values(r160_rows, "sample_id")
    repeated_master_ids = duplicate_values(master_rows, "sample_id")
    r160_ids = {row["sample_id"] for row in r160_rows}
    eligible_ids = {row["sample_id"] for row in eligible_master}
    materialization_exclusions = sorted(eligible_ids - r160_ids)
    materialization_exclusion_ids_hash = sha256_text(
        "\n".join(materialization_exclusions)
    )
    unexpected_r160_ids = sorted(r160_ids - eligible_ids)

    invalid_labels = sorted(
        row["sample_id"]
        for row in rows
        if row["label"] not in config["expected_labels"]
    )
    label_id_mismatches = sorted(
        row["sample_id"]
        for row in rows
        if row["label"] in config["expected_labels"]
        and row["class_id"] != config["expected_labels"][row["label"]]
    )
    ineligible_rows = sorted(
        row["sample_id"]
        for row in rows
        if row["eligibility_status"] != config["eligible_status"]
    )
    unapproved_test_rows = sorted(
        row["sample_id"]
        for row in rows
        if row["publisher_partition"].casefold() == "test"
        and row["project_development_override"].casefold() != "true"
    )
    fixed_profile_mismatches: dict[str, list[str]] = {}
    for field, expected in config["fixed_pipeline"].items():
        bad = sorted(row["sample_id"] for row in rows if row[field] != expected)
        if bad:
            fixed_profile_mismatches[field] = bad

    cross_source_groups = {
        field: values_crossing_sources(rows, field)
        for field in config["isolation_fields"]
        if field != "source_file"
    }
    cross_source_groups = {
        field: values
        for field, values in cross_source_groups.items()
        if values
    }
    sealed_references = forbidden_final_event_references(rows, seal)

    checks = {
        "input_sha256_matches": input_hash == config["expected_input_sha256"],
        "master_sha256_matches": master_hash == config["expected_master_sha256"],
        "final_event_seal_sha256_matches": (
            seal_hash == config["expected_final_event_seal_sha256"]
        ),
        "final_event_seal_active": seal.get("status") == "DECLARED_AND_SEALED",
        "r160_sample_ids_unique": not repeated_r160_ids,
        "master_sample_ids_unique": not repeated_master_ids,
        "expected_materialized_row_count": (
            len(r160_rows) == config["expected_materialized_rows"]
        ),
        "expected_master_eligible_row_count": (
            len(eligible_master) == config["expected_master_eligible_rows"]
        ),
        "expected_materialization_exclusion_count": (
            len(materialization_exclusions)
            == config["expected_materialization_exclusions"]
        ),
        "expected_materialization_exclusion_ids": (
            materialization_exclusion_ids_hash
            == config["expected_materialization_exclusion_ids_sha256"]
        ),
        "no_unexpected_materialized_rows": not unexpected_r160_ids,
        "r160_master_metadata_match": not metadata_mismatches,
        "labels_valid": not invalid_labels,
        "label_class_ids_match": not label_id_mismatches,
        "all_rows_eligible": not ineligible_rows,
        "official_test_overrides_approved": not unapproved_test_rows,
        "expected_sources_exact": (
            sorted({row["source_file"] for row in rows})
            == sorted(expected_sources)
        ),
        "five_unique_fold_definitions": (
            len(config["folds"]) == 5
            and len({fold["fold_id"] for fold in config["folds"]}) == 5
            and len(set(expected_sources)) == 5
        ),
        "authorization_is_metadata_only": (
            config["authorization"]["split_manifest_preparation"] is True
            and config["authorization"]["metadata_audit"] is True
            and config["authorization"]["image_materialization"] is False
            and config["authorization"]["model_loading"] is False
            and config["authorization"]["timing_epochs"] == 0
            and config["authorization"]["scientific_epochs"] == 0
            and config["authorization"]["training_authorized"] is False
            and config["authorization"]["final_event_access"] is False
            and config["authorization"]["external_access"] is False
        ),
        "fixed_r160_pipeline_exact": not fixed_profile_mismatches,
        "mandatory_groups_do_not_cross_sources": not cross_source_groups,
        "sealed_final_event_absent": not sealed_references,
    }
    blocking_reasons = [name for name, passed in checks.items() if not passed]
    audit_details = {
        "repeated_r160_sample_ids": repeated_r160_ids,
        "repeated_master_sample_ids": repeated_master_ids,
        "unexpected_r160_sample_ids": unexpected_r160_ids,
        "r160_master_metadata_mismatches": metadata_mismatches,
        "invalid_labels": invalid_labels,
        "label_class_id_mismatches": label_id_mismatches,
        "ineligible_rows": ineligible_rows,
        "unapproved_official_test_rows": unapproved_test_rows,
        "fixed_profile_mismatches": fixed_profile_mismatches,
        "cross_source_groups": cross_source_groups,
        "sealed_final_event_references": sealed_references,
    }
    return (
        blocking_reasons, checks, expected_sources, input_hash,
        labels, master_hash, materialization_exclusion_ids_hash,
        materialization_exclusions, rows, seal_hash, audit_details,
    )


def _audit_folds(blocking_reasons, rows, config, labels, output_dir, repository_root):
    """Collect fold files and occurrence counts only if input validation permits it."""
    fold_reports: list[dict[str, Any]] = []
    output_files: list[dict[str, Any]] = []
    validation_occurrences: Counter[str] = Counter()
    train_occurrences: Counter[str] = Counter()
    under_supported: dict[str, dict[str, int]] = {}

    if not blocking_reasons:
        sorted_rows = sorted(rows, key=lambda row: row["sample_id"])
        for fold in config["folds"]:
            fold_id = fold["fold_id"]
            held_out = fold["held_out_source"]
            prepared = [
                output_row(row, config["protocol_id"], fold_id, held_out)
                for row in sorted_rows
            ]
            train = [row for row in prepared if row["fold_role"] == "train"]
            validation = [
                row for row in prepared if row["fold_role"] == "validation"
            ]
            for row in train:
                train_occurrences[row["sample_id"]] += 1
            for row in validation:
                validation_occurrences[row["sample_id"]] += 1

            train_counts = class_counts(train, labels)
            validation_counts = class_counts(validation, labels)
            weak_cells = {
                label: count
                for label, count in validation_counts.items()
                if count < config["minimum_supported_validation_cell"]
            }
            if weak_cells:
                under_supported[fold_id] = weak_cells
            group_overlaps = fold_group_overlaps(
                prepared, config["isolation_fields"]
            )
            fold_checks = {
                "all_rows_assigned_once": len(prepared) == len(rows),
                "held_out_source_only_in_validation": (
                    {row["source_file"] for row in validation} == {held_out}
                ),
                "held_out_source_absent_from_train": held_out
                not in {row["source_file"] for row in train},
                "four_training_sources": (
                    len({row["source_file"] for row in train}) == 4
                ),
                "expected_validation_rows": (
                    len(validation) == fold["expected_validation_rows"]
                ),
                "expected_validation_class_counts": (
                    validation_counts
                    == fold["expected_validation_class_counts"]
                ),
                "all_classes_in_train": all(train_counts.values()),
                "all_classes_in_validation": all(validation_counts.values()),
                "no_group_leakage": not group_overlaps,
                "validation_augmentation_disabled": all(
                    row["augmentation_allowed"] == "False"
                    for row in validation
                ),
            }
            if not all(fold_checks.values()):
                blocking_reasons.append(f"{fold_id}::fold_integrity")

            fold_dir = output_dir / fold_id
            file_specs = (
                ("manifest.csv", prepared),
                ("train_manifest.csv", train),
                ("validation_manifest.csv", validation),
            )
            fold_files: dict[str, dict[str, Any]] = {}
            for filename, file_rows in file_specs:
                path = fold_dir / filename
                write_csv(path, file_rows)
                record = {
                    "path": path.relative_to(repository_root).as_posix()
                    if path.is_relative_to(repository_root)
                    else str(path),
                    "rows": len(file_rows),
                    "sha256": sha256_file(path),
                }
                output_files.append(record)
                fold_files[filename] = record

            fold_reports.append(
                {
                    "fold_id": fold_id,
                    "held_out_source": held_out,
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    "train_sources": sorted(
                        {row["source_file"] for row in train}
                    ),
                    "train_class_counts": train_counts,
                    "validation_class_counts": validation_counts,
                    "under_supported_validation_classes": weak_cells,
                    "group_overlaps": group_overlaps,
                    "checks": fold_checks,
                    "files": fold_files,
                }
            )
    return (
        fold_reports, output_files, train_occurrences,
        under_supported, validation_occurrences,
    )


def _assess_fold_coverage(
    fold_reports, rows, blocking_reasons, under_supported, validation_occurrences,
    train_occurrences,
):
    """Check the train and validation counts across folds before assigning the overall status."""
    cross_fold_checks = {
        "five_folds_created": len(fold_reports) == 5,
        "each_sample_is_validation_once": bool(rows)
        and all(validation_occurrences[row["sample_id"]] == 1 for row in rows),
        "each_sample_is_train_four_times": bool(rows)
        and all(train_occurrences[row["sample_id"]] == 4 for row in rows),
        "each_source_is_held_out_once": len(
            {fold["held_out_source"] for fold in fold_reports}
        )
        == 5,
    }
    if not blocking_reasons:
        blocking_reasons.extend(
            name for name, passed in cross_fold_checks.items() if not passed
        )

    split_integrity_pass = not blocking_reasons
    status = (
        "PASS_WITH_LIMITATIONS"
        if split_integrity_pass and under_supported
        else "PASS"
        if split_integrity_pass
        else "BLOCKED"
    )
    return (
        cross_fold_checks, split_integrity_pass, status,
    )


def build_and_audit(
    config_path: Path, *, repository_root: Path = ROOT
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_hash = sha256_file(config_path)
    input_path = resolve_path(config["input_manifest"], repository_root)
    master_path = resolve_path(config["master_manifest"], repository_root)
    seal_path = resolve_path(config["final_event_seal"], repository_root)
    output_dir = resolve_path(config["output_dir"], repository_root)

    (
        blocking_reasons, checks, expected_sources, input_hash,
        labels, master_hash, materialization_exclusion_ids_hash,
        materialization_exclusions, rows, seal_hash, audit_details,
    ) = _audit_source_rows(input_path, master_path, seal_path, config)

    (
        fold_reports, output_files, train_occurrences,
        under_supported, validation_occurrences,
    ) = _audit_folds(blocking_reasons, rows, config, labels, output_dir, repository_root)

    (
        cross_fold_checks, split_integrity_pass, status,
    ) = _assess_fold_coverage(
        fold_reports, rows, blocking_reasons, under_supported, validation_occurrences,
        train_occurrences,
    )
    assignment_lines = [
        f"{fold['fold_id']}|{fold['held_out_source']}|"
        f"{fold['files']['manifest.csv']['sha256']}"
        for fold in fold_reports
    ]
    report = {
        "protocol_id": config["protocol_id"],
        "decision_date": config["decision_date"],
        "status": status,
        "split_integrity_pass": split_integrity_pass,
        "training_authorized": False,
        "image_materialization_performed": False,
        "models_loaded": 0,
        "epochs_started": 0,
        "model_metrics_computed": 0,
        "external_accesses": 0,
        "final_event_source_reads": 0,
        "sample_count": len(rows),
        "fold_count": len(fold_reports),
        "config_sha256": config_hash,
        "input_manifest_sha256": input_hash,
        "master_manifest_sha256": master_hash,
        "final_event_seal_sha256": seal_hash,
        "assignment_fingerprint_sha256": sha256_text(
            "\n".join(assignment_lines)
        )
        if assignment_lines
        else None,
        "checks": checks,
        "cross_fold_checks": cross_fold_checks,
        "blocking_reasons": blocking_reasons,
        "warnings": [
            "Idalia has one destroyed validation building; its fold-level "
            "destroyed recall is descriptive and cannot enforce the 0.05 "
            "guardrail by itself."
        ]
        if under_supported
        else [],
        "under_supported_validation_cells": under_supported,
        "materialization_exclusion_count": len(materialization_exclusions),
        "materialization_exclusion_ids_sha256": (
            materialization_exclusion_ids_hash
        ),
        "source_summary": {
            source: {
                "rows": sum(row["source_file"] == source for row in rows),
                "class_counts": class_counts(
                    (row for row in rows if row["source_file"] == source),
                    labels,
                ),
            }
            for source in expected_sources
        },
        "folds": fold_reports,
        "output_files": output_files,
        "future_experiment": config["future_experiment"],
        "authorization": config["authorization"],
        "claim_boundary": config["claim_boundary"],
        "audit_details": audit_details,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = output_dir / "split_audit.json"
    audit_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    args = parse_args()
    report = build_and_audit(args.config)
    logger.info(f"Protocol: {report['protocol_id']}")
    logger.info(f"Status: {report['status']}")
    logger.info(f"Samples: {report['sample_count']}")
    logger.info(f"Folds: {report['fold_count']}")
    logger.info("Training authorized: no")
    if args.require_pass and not report["split_integrity_pass"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
