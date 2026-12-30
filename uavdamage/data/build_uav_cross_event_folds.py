#!/usr/bin/env python3

"""Build and audit leave-one-development-event-out UAV folds.

The script operates only on an existing building-level development manifest.
It never opens imagery, annotations, official-Test data, or the reserved final
event.  Each development event becomes the clean evaluation event once, while
all other development events form that fold's training pool.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from uavdamage._logging import get_logger

logger = get_logger(__name__)


PROTOCOL_ID = "UAV-XE-01"
EXPECTED_LABELS = (
    "no damage",
    "minor damage",
    "major damage",
    "destroyed",
)
EXPECTED_CLASS_IDS = {
    "no damage": "0",
    "minor damage": "1",
    "major damage": "2",
    "destroyed": "3",
}
REQUIRED_COLUMNS = {
    "sample_id",
    "building_id",
    "event",
    "orthomosaic",
    "label",
    "class_id",
    "orthomosaic_group",
    "flight_group",
    "sequence_group",
    "exact_duplicate_group",
    "perceptual_duplicate_group",
}
ISOLATION_GROUP_COLUMNS = (
    "building_id",
    "orthomosaic_group",
    "flight_group",
    "sequence_group",
    "exact_duplicate_group",
    "perceptual_duplicate_group",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit a UAV development manifest and build leave-one-event-out "
            "folds without reading the reserved final event."
        )
    )
    parser.add_argument(
        "--input-manifest",
        type=Path,
        required=True,
        help="Building-level manifest containing development events only.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for the audit JSON and optional fold manifests.",
    )
    parser.add_argument(
        "--reserved-final-event",
        help=(
            "Name of the sealed final-test event. It must not occur in the "
            "input manifest. Omit it while the event is still undeclared."
        ),
    )
    parser.add_argument(
        "--development-event-override",
        action="append",
        default=[],
        help=(
            "Explicitly approved event that may move from the publisher's "
            "official Test split into this project's development pool. "
            "Repeat only for preregistered events."
        ),
    )
    parser.add_argument(
        "--minimum-development-events",
        type=int,
        default=3,
        help="Minimum independent development events required for selection.",
    )
    parser.add_argument(
        "--minimum-evaluation-samples-per-class",
        type=int,
        default=20,
        help=(
            "Minimum held-out samples required in every event/class cell. "
            "The default matches the 0.05 minority-recall guardrail: with "
            "fewer than 20 samples, one error changes recall by more than 0.05."
        ),
    )
    parser.add_argument(
        "--write-fold-manifests",
        action="store_true",
        help="Write one row-level CSV for each diagnostic/selection fold.",
    )
    parser.add_argument(
        "--require-ready",
        action="store_true",
        help="Return a non-zero exit status unless the audit status is READY.",
    )
    return parser.parse_args()


def read_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    return rows, fieldnames


def validate_columns(fieldnames: Iterable[str]) -> None:
    missing = sorted(REQUIRED_COLUMNS.difference(fieldnames))
    if missing:
        raise ValueError(
            "Input manifest is missing required columns: " + ", ".join(missing)
        )


def normalized_rows(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for index, source_row in enumerate(rows, start=2):
        row = {key: str(value).strip() for key, value in source_row.items()}
        for field in REQUIRED_COLUMNS:
            if not row.get(field):
                raise ValueError(f"Row {index} has an empty {field!r} value.")
        normalized.append(row)
    return normalized


def duplicates(values: Iterable[str]) -> list[str]:
    counts = Counter(values)
    return sorted(value for value, count in counts.items() if count > 1)


def values_crossing_events(
    rows: Iterable[dict[str, str]], field: str
) -> dict[str, list[str]]:
    membership: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        membership[row[field]].add(row["event"])
    return {
        value: sorted(events)
        for value, events in sorted(membership.items())
        if len(events) > 1
    }


def class_counts(rows: Iterable[dict[str, str]]) -> dict[str, int]:
    counts = Counter(row["label"] for row in rows)
    return {label: counts.get(label, 0) for label in EXPECTED_LABELS}


def event_summary(rows: Iterable[dict[str, str]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["event"]].append(row)
    return {
        event: {
            "sample_count": len(event_rows),
            "orthomosaic_count": len(
                {row["orthomosaic"] for row in event_rows}
            ),
            "orthomosaics": sorted(
                {row["orthomosaic"] for row in event_rows}
            ),
            "class_counts": class_counts(event_rows),
        }
        for event, event_rows in sorted(grouped.items())
    }


def missing_expected_classes(rows: Iterable[dict[str, str]]) -> list[str]:
    present = {row["label"] for row in rows}
    return [label for label in EXPECTED_LABELS if label not in present]


def build_fold_summaries(
    rows: list[dict[str, str]],
    minimum_evaluation_samples_per_class: int,
) -> list[dict[str, Any]]:
    events = sorted({row["event"] for row in rows})
    folds: list[dict[str, Any]] = []
    for fold_number, held_out_event in enumerate(events, start=1):
        train_rows = [row for row in rows if row["event"] != held_out_event]
        evaluation_rows = [
            row for row in rows if row["event"] == held_out_event
        ]
        evaluation_counts = class_counts(evaluation_rows)
        folds.append(
            {
                "fold_id": f"fold_{fold_number:02d}_{slug(held_out_event)}",
                "held_out_event": held_out_event,
                "train_events": sorted({row["event"] for row in train_rows}),
                "train_sample_count": len(train_rows),
                "evaluation_sample_count": len(evaluation_rows),
                "train_orthomosaic_count": len(
                    {row["orthomosaic"] for row in train_rows}
                ),
                "evaluation_orthomosaic_count": len(
                    {row["orthomosaic"] for row in evaluation_rows}
                ),
                "train_class_counts": class_counts(train_rows),
                "evaluation_class_counts": evaluation_counts,
                "train_missing_classes": missing_expected_classes(train_rows),
                "evaluation_missing_classes": missing_expected_classes(
                    evaluation_rows
                ),
                "evaluation_under_supported_classes": {
                    label: count
                    for label, count in evaluation_counts.items()
                    if count < minimum_evaluation_samples_per_class
                },
                "augmentation_allowed_roles": ["train"],
            }
        )
    return folds


def slug(value: str) -> str:
    characters = [character.lower() if character.isalnum() else "_" for character in value]
    return "_".join(part for part in "".join(characters).split("_") if part)


def _find_invalid_rows(checked_rows, approved_overrides):
    """Identify label mismatches and records that lack a development override."""
    invalid_label_rows = [
        row["sample_id"]
        for row in checked_rows
        if row["label"] not in EXPECTED_CLASS_IDS
    ]
    label_class_mismatches = [
        row["sample_id"]
        for row in checked_rows
        if row["label"] in EXPECTED_CLASS_IDS
        and row["class_id"] != EXPECTED_CLASS_IDS[row["label"]]
    ]
    official_test_rows = [
        row["sample_id"]
        for row in checked_rows
        if "official_source_split" in row
        and row["official_source_split"].casefold() == "test"
    ]
    unapproved_official_test_manifest_rows = [
        row["sample_id"]
        for row in checked_rows
        if "official_source_split" in row
        and row["official_source_split"].casefold() == "test"
        and row["event"].casefold() not in approved_overrides
    ]
    used_override_events = sorted(
        {
            row["event"]
            for row in checked_rows
            if "official_source_split" in row
            and row["official_source_split"].casefold() == "test"
            and row["event"].casefold() in approved_overrides
        }
    )
    return (
        invalid_label_rows, label_class_mismatches,
        official_test_rows, unapproved_official_test_manifest_rows,
        used_override_events,
    )


def _assess_fold_readiness(
    *,
    checked_rows, repeated_sample_ids, invalid_label_rows, label_class_mismatches,
    unapproved_official_test_manifest_rows, cross_event_groups, final_event_present, events,
    final_event, minimum_development_events, folds_missing_classes,
    folds_with_insufficient_class_support, minimum_evaluation_samples_per_class,
):
    """Separate integrity failures from evidence gaps that prevent a cross-event evaluation."""
    blocking_reasons: list[str] = []
    readiness_reasons: list[str] = []
    if not checked_rows:
        blocking_reasons.append("The input manifest contains no rows.")
    if repeated_sample_ids:
        blocking_reasons.append("Sample IDs are not unique.")
    if invalid_label_rows:
        blocking_reasons.append(
            "At least one row has a label outside the four-class protocol."
        )
    if label_class_mismatches:
        blocking_reasons.append(
            "At least one row has a label/class_id mismatch."
        )
    if unapproved_official_test_manifest_rows:
        blocking_reasons.append(
            "Unapproved official-Test rows occur in the development manifest."
        )
    if cross_event_groups:
        blocking_reasons.append(
            "At least one mandatory isolation group crosses development events."
        )
    if final_event_present:
        blocking_reasons.append(
            "The reserved final event occurs in the development manifest."
        )
    if len(events) < 2:
        blocking_reasons.append(
            "At least two development events are required to build folds."
        )

    if not final_event:
        readiness_reasons.append("The reserved final-test event is undeclared.")
    if len(events) < minimum_development_events:
        readiness_reasons.append(
            f"Only {len(events)} development events are available; "
            f"selection requires at least {minimum_development_events}."
        )
    if folds_missing_classes:
        readiness_reasons.append(
            "One or more folds cannot evaluate every required damage class."
        )
    if folds_with_insufficient_class_support:
        readiness_reasons.append(
            "One or more held-out event/class cells have fewer than "
            f"{minimum_evaluation_samples_per_class} samples, so the 0.05 "
            "minority-recall guardrail is not resolvable."
        )

    if blocking_reasons:
        status = "BLOCKED"
    elif readiness_reasons:
        status = "NEEDS_FULL_DATA"
    else:
        status = "READY"
    return (
        blocking_reasons, readiness_reasons, status,
    )


def audit_manifest(
    rows: Iterable[dict[str, str]],
    *,
    reserved_final_event: str | None,
    minimum_development_events: int = 3,
    minimum_evaluation_samples_per_class: int = 20,
    development_event_overrides: Iterable[str] = (),
) -> dict[str, Any]:
    if minimum_development_events < 2:
        raise ValueError("minimum_development_events must be at least 2.")
    if minimum_evaluation_samples_per_class < 1:
        raise ValueError(
            "minimum_evaluation_samples_per_class must be at least 1."
        )

    checked_rows = normalized_rows(rows)
    events = sorted({row["event"] for row in checked_rows})
    repeated_sample_ids = duplicates(row["sample_id"] for row in checked_rows)
    cross_event_groups = {
        field: values_crossing_events(checked_rows, field)
        for field in ISOLATION_GROUP_COLUMNS
    }
    cross_event_groups = {
        field: values for field, values in cross_event_groups.items() if values
    }
    final_event = (reserved_final_event or "").strip()
    approved_overrides = {
        event.strip().casefold(): event.strip()
        for event in development_event_overrides
        if event.strip()
    }
    final_event_present = bool(
        final_event
        and any(event.casefold() == final_event.casefold() for event in events)
    )
    (
        invalid_label_rows, label_class_mismatches,
        official_test_rows, unapproved_official_test_manifest_rows,
        used_override_events,
    ) = _find_invalid_rows(checked_rows, approved_overrides)
    folds = (
        build_fold_summaries(
            checked_rows,
            minimum_evaluation_samples_per_class,
        )
        if len(events) >= 2
        else []
    )
    folds_missing_classes = [
        fold["fold_id"]
        for fold in folds
        if fold["train_missing_classes"]
        or fold["evaluation_missing_classes"]
    ]
    folds_with_insufficient_class_support = {
        fold["fold_id"]: fold["evaluation_under_supported_classes"]
        for fold in folds
        if fold["evaluation_under_supported_classes"]
    }

    (
        blocking_reasons, readiness_reasons, status,
    ) = _assess_fold_readiness(
        checked_rows=checked_rows,
        repeated_sample_ids=repeated_sample_ids,
        invalid_label_rows=invalid_label_rows,
        label_class_mismatches=label_class_mismatches,
        unapproved_official_test_manifest_rows=unapproved_official_test_manifest_rows,
        cross_event_groups=cross_event_groups,
        final_event_present=final_event_present,
        events=events,
        final_event=final_event,
        minimum_development_events=minimum_development_events,
        folds_missing_classes=folds_missing_classes,
        folds_with_insufficient_class_support=folds_with_insufficient_class_support,
        minimum_evaluation_samples_per_class=minimum_evaluation_samples_per_class,
    )

    return {
        "protocol_id": PROTOCOL_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "selection_ready": status == "READY",
        "allowed_use": (
            "cross_event_preprocessing_selection"
            if status == "READY"
            else "diagnostic_only"
        ),
        "sample_count": len(checked_rows),
        "development_event_count": len(events),
        "minimum_development_events": minimum_development_events,
        "minimum_evaluation_samples_per_class": (
            minimum_evaluation_samples_per_class
        ),
        "development_events": events,
        "reserved_final_event_declared": bool(final_event),
        "reserved_final_event": final_event or None,
        "reserved_final_event_present_in_manifest": final_event_present,
        "event_summary": event_summary(checked_rows),
        "folds": folds,
        "checks": {
            "unique_sample_ids": not repeated_sample_ids,
            "valid_four_class_labels": not invalid_label_rows,
            "label_class_ids_match": not label_class_mismatches,
            "official_test_rows_absent_or_explicitly_overridden": not (
                unapproved_official_test_manifest_rows
            ),
            "reserved_final_event_absent": bool(final_event) and not final_event_present,
            "minimum_development_events_met": (
                len(events) >= minimum_development_events
            ),
            "mandatory_groups_event_isolated": not cross_event_groups,
            "all_folds_have_all_classes": not folds_missing_classes,
            "all_folds_have_minimum_class_support": not (
                folds_with_insufficient_class_support
            ),
        },
        "blocking_reasons": blocking_reasons,
        "readiness_reasons": readiness_reasons,
        "repeated_sample_ids": repeated_sample_ids,
        "invalid_label_rows": invalid_label_rows,
        "label_class_mismatches": label_class_mismatches,
        "official_test_manifest_rows": official_test_rows,
        "unapproved_official_test_manifest_rows": (
            unapproved_official_test_manifest_rows
        ),
        "approved_development_event_overrides": sorted(
            approved_overrides.values()
        ),
        "used_development_event_overrides": used_override_events,
        "cross_event_groups": cross_event_groups,
        "folds_missing_classes": folds_missing_classes,
        "folds_with_insufficient_class_support": (
            folds_with_insufficient_class_support
        ),
        "source_data_reads": {
            "imagery": 0,
            "annotations": 0,
        },
    }


def fold_rows(
    rows: Iterable[dict[str, str]], held_out_event: str, fold_id: str
) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for source_row in rows:
        row = dict(source_row)
        is_evaluation = row["event"] == held_out_event
        row["cross_event_fold"] = fold_id
        row["cross_event_role"] = "evaluation" if is_evaluation else "train"
        row["augmentation_allowed"] = "False" if is_evaluation else "True"
        output.append(row)
    return output


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty fold manifest.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    rows, fieldnames = read_manifest(args.input_manifest)
    validate_columns(fieldnames)
    rows = normalized_rows(rows)
    report = audit_manifest(
        rows,
        reserved_final_event=args.reserved_final_event,
        minimum_development_events=args.minimum_development_events,
        minimum_evaluation_samples_per_class=(
            args.minimum_evaluation_samples_per_class
        ),
        development_event_overrides=args.development_event_override,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / "cross_event_audit.json"
    with audit_path.open("w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, sort_keys=True)
        destination.write("\n")

    if args.write_fold_manifests and report["folds"]:
        for fold in report["folds"]:
            rows_for_fold = fold_rows(
                rows,
                held_out_event=fold["held_out_event"],
                fold_id=fold["fold_id"],
            )
            write_csv(
                args.output_dir / f"{fold['fold_id']}.csv",
                rows_for_fold,
            )

    logger.info(f"Cross-event audit status: {report['status']}")
    logger.info(
        "Development events: "
        f"{report['development_event_count']} / "
        f"{report['minimum_development_events']} required"
    )
    logger.info(f"Allowed use: {report['allowed_use']}")
    logger.info(f"Audit written to: {audit_path}")

    if args.require_ready and report["status"] != "READY":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
