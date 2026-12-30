#!/usr/bin/env python3

"""Validate the frozen UAV development manifest against its source files.

The validator is read-only with respect to the source GeoTIFF and annotation
files. It checks reproducibility, data quality, split integrity, and whether
the manifest satisfies the project's current leakage-prevention rules.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from uavdamage._logging import get_logger

logger = get_logger(__name__)


DATASET_NAME = "crasar_uas_preprocessing_dev_v1"
ALLOWED_LABELS = {
    "no damage": 1,
    "minor damage": 2,
    "major damage": 3,
    "destroyed": 4,
}
EXPECTED_TOTAL = 690
EXPECTED_SPLIT_COUNTS = {"train": 414, "val": 138, "test": 138}
EXPECTED_SUBSET_COUNTS = {
    "in_train_10pct": 69,
    "in_train_20pct": 138,
    "in_train_30pct": 207,
}
REQUIRED_COLUMNS = {
    "event",
    "imagery_source",
    "orthomosaic",
    "imagery_path",
    "annotation_path",
    "record_index",
    "id",
    "building_id",
    "view_id",
    "label",
    "class_id",
    "annotation_source",
    "stratum",
    "polygon_point_count",
    "polygon_min_x",
    "polygon_min_y",
    "polygon_max_x",
    "polygon_max_y",
    "polygon_bbox_width",
    "polygon_bbox_height",
    "split",
    "in_train_10pct",
    "in_train_20pct",
    "in_train_30pct",
}


@dataclass
class ValidationCheck:
    check_id: str
    passed: bool
    severity: str
    message: str
    evidence: dict[str, Any]


def parse_args() -> argparse.Namespace:
    """Read input paths, hashing preferences and report options from the command line."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate the UAV development manifest against its local source "
            "GeoTIFF and annotation files."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help=f"Path to the local {DATASET_NAME} data directory.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to formal_manifest.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON path for the validation report.",
    )
    parser.add_argument(
        "--hash-source-files",
        action="store_true",
        help="Calculate SHA-256 for the two GeoTIFF and annotation files.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Write the report without printing the full JSON to stdout.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    """Stream a source file and return its hexadecimal SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bool_value(value: str) -> bool:
    """Parse an explicit true or false field and reject ambiguous values."""
    normalized = value.strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"Expected True or False, got {value!r}")
    return normalized == "true"


def load_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read CSV records and their column names in file order."""
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        return list(reader), list(reader.fieldnames or [])


def resolve_source_path(data_root: Path, manifest_path: str) -> Path:
    """Map a stored dataset path to the corresponding file under the local data root."""
    parts = Path(manifest_path).parts
    if DATASET_NAME not in parts:
        raise ValueError(
            f"Manifest path does not contain {DATASET_NAME}: {manifest_path}"
        )
    dataset_index = parts.index(DATASET_NAME)
    return data_root.joinpath(*parts[dataset_index + 1 :])


def annotation_projection(
    event: str,
    orthomosaic: str,
    record_index: int,
    record: dict[str, Any],
    raster_dimensions: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Extract comparable annotation fields and check geometry against known raster dimensions."""
    points = record.get("pixels")
    if not isinstance(points, list) or not points:
        raise ValueError(
            f"{orthomosaic} record {record_index} has no pixel polygon."
        )

    xs = [int(point["x"]) for point in points]
    ys = [int(point["y"]) for point in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if raster_dimensions is not None:
        width, height = raster_dimensions
        min_x = max(0, min_x)
        min_y = max(0, min_y)
        max_x = min(width - 1, max_x)
        max_y = min(height - 1, max_y)
        if min_x > max_x or min_y > max_y:
            raise ValueError(
                f"{orthomosaic} record {record_index} lies outside the raster."
            )
    label = str(record.get("label", "")).strip()

    return {
        "event": event,
        "orthomosaic": orthomosaic,
        "record_index": record_index,
        "id": str(record.get("id", "")),
        "building_id": str(record.get("building_id", "")),
        "view_id": str(record.get("view_id", "")),
        "label": label,
        "class_id": ALLOWED_LABELS[label],
        "annotation_source": str(record.get("source", "")),
        "stratum": f"{event}||{label}",
        "polygon_point_count": len(points),
        "polygon_min_x": min_x,
        "polygon_min_y": min_y,
        "polygon_max_x": max_x,
        "polygon_max_y": max_y,
        "polygon_bbox_width": max_x - min_x + 1,
        "polygon_bbox_height": max_y - min_y + 1,
    }


def manifest_projection(row: dict[str, str]) -> dict[str, Any]:
    """Convert CSV strings to the types used in the source annotation comparison."""
    integer_fields = {
        "record_index",
        "class_id",
        "polygon_point_count",
        "polygon_min_x",
        "polygon_min_y",
        "polygon_max_x",
        "polygon_max_y",
        "polygon_bbox_width",
        "polygon_bbox_height",
    }
    projected: dict[str, Any] = {}
    for field in (
        "event",
        "orthomosaic",
        "record_index",
        "id",
        "building_id",
        "view_id",
        "label",
        "class_id",
        "annotation_source",
        "stratum",
        "polygon_point_count",
        "polygon_min_x",
        "polygon_min_y",
        "polygon_max_x",
        "polygon_max_y",
        "polygon_bbox_width",
        "polygon_bbox_height",
    ):
        projected[field] = int(row[field]) if field in integer_fields else row[field]
    return projected


def duplicate_values(rows: Iterable[dict[str, str]], field: str) -> list[str]:
    """Return sorted, nonempty field values that occur more than once."""
    counts = Counter(row[field] for row in rows)
    return sorted(value for value, count in counts.items() if value and count > 1)


def split_membership(
    rows: Iterable[dict[str, str]], group_field: str
) -> dict[str, list[str]]:
    """Group split names by the specified identity field."""
    memberships: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        memberships[row[group_field]].add(row["split"])
    return {
        group: sorted(splits)
        for group, splits in sorted(memberships.items())
    }


def add_check(
    checks: list[ValidationCheck],
    check_id: str,
    passed: bool,
    severity: str,
    message: str,
    **evidence: Any,
) -> None:
    """Append a validation result and its diagnostic details to the report checks."""
    checks.append(
        ValidationCheck(
            check_id=check_id,
            passed=passed,
            severity=severity,
            message=message,
            evidence=evidence,
        )
    )


def _index_source_files(rows, data_root, hash_source_files, checks):
    """Pair annotations with imagery and return the paths, missing files and source metadata."""
    file_pairs: dict[str, dict[str, Any]] = {}
    for row in rows:
        orthomosaic = row["orthomosaic"]
        pair = file_pairs.setdefault(
            orthomosaic,
            {
                "event": row["event"],
                "imagery_path": resolve_source_path(
                    data_root, row["imagery_path"]
                ),
                "annotation_path": resolve_source_path(
                    data_root, row["annotation_path"]
                ),
            },
        )
        if pair["event"] != row["event"]:
            pair["event_conflict"] = True

    missing_files: list[str] = []
    source_files: dict[str, Any] = {}
    for orthomosaic, pair in sorted(file_pairs.items()):
        source_files[orthomosaic] = {"event": pair["event"]}
        for kind in ("imagery_path", "annotation_path"):
            path = pair[kind]
            if not path.is_file():
                missing_files.append(str(path))
                continue
            details: dict[str, Any] = {
                "path": str(path),
                "size_bytes": path.stat().st_size,
            }
            if hash_source_files:
                details["sha256"] = sha256_file(path)
            source_files[orthomosaic][kind.removesuffix("_path")] = details

    add_check(
        checks,
        "source_files_present",
        not missing_files and len(file_pairs) == 2,
        "critical",
        "Both GeoTIFF and annotation pairs are present.",
        pair_count=len(file_pairs),
        missing_files=missing_files,
    )
    return file_pairs, missing_files, source_files


def _check_raster_dimensions(file_pairs, source_files, checks):
    """Record raster metadata and read failures, returning known dimensions by orthomosaic."""
    raster_dimensions: dict[str, tuple[int, int]] = {}
    raster_errors: list[str] = []
    try:
        import rasterio

        for orthomosaic, pair in sorted(file_pairs.items()):
            with rasterio.open(pair["imagery_path"]) as raster:
                raster_dimensions[orthomosaic] = (
                    int(raster.width),
                    int(raster.height),
                )
                source_files[orthomosaic]["raster"] = {
                    "width": int(raster.width),
                    "height": int(raster.height),
                    "bands": int(raster.count),
                    "dtypes": list(raster.dtypes),
                    "crs": str(raster.crs),
                    "resolution_x": abs(float(raster.transform.a)),
                    "resolution_y": abs(float(raster.transform.e)),
                    "colorinterp": [str(item) for item in raster.colorinterp],
                }
    except Exception as exc:  # pragma: no cover - environment dependent
        raster_errors.append(f"{type(exc).__name__}: {exc}")

    add_check(
        checks,
        "raster_metadata_readable",
        not raster_errors and len(raster_dimensions) == len(file_pairs),
        "high",
        "Every GeoTIFF opens and exposes raster metadata.",
        errors=raster_errors,
        raster_count=len(raster_dimensions),
    )
    return raster_dimensions


def _read_source_annotations(file_pairs, source_files, raster_dimensions, checks):
    """Record geometry issues and return label counts and eligible records keyed by source and index."""
    source_records: dict[tuple[str, int], dict[str, Any]] = {}
    annotation_issues: list[str] = []
    excluded_labels: Counter[str] = Counter()
    source_label_counts: Counter[str] = Counter()
    polygon_out_of_bounds = 0

    for orthomosaic, pair in sorted(file_pairs.items()):
        with pair["annotation_path"].open(encoding="utf-8") as source:
            annotations = json.load(source)
        if not isinstance(annotations, list):
            annotation_issues.append(
                f"{orthomosaic}: annotation root is not a list"
            )
            continue

        source_files[orthomosaic]["annotation_record_count"] = len(annotations)
        eligible_count = 0
        for index, record in enumerate(annotations):
            if not isinstance(record, dict):
                annotation_issues.append(
                    f"{orthomosaic} record {index}: not an object"
                )
                continue
            label = str(record.get("label", "")).strip()
            if label not in ALLOWED_LABELS:
                excluded_labels[label or "<missing>"] += 1
                continue
            eligible_count += 1
            source_label_counts[label] += 1
            try:
                raw_projection = annotation_projection(
                    pair["event"], orthomosaic, index, record
                )
            except (KeyError, TypeError, ValueError) as exc:
                annotation_issues.append(str(exc))
                continue

            if orthomosaic in raster_dimensions:
                width, height = raster_dimensions[orthomosaic]
                if (
                    raw_projection["polygon_min_x"] < 0
                    or raw_projection["polygon_min_y"] < 0
                    or raw_projection["polygon_max_x"] >= width
                    or raw_projection["polygon_max_y"] >= height
                ):
                    polygon_out_of_bounds += 1
            try:
                projected = annotation_projection(
                    pair["event"],
                    orthomosaic,
                    index,
                    record,
                    raster_dimensions.get(orthomosaic),
                )
            except (KeyError, TypeError, ValueError) as exc:
                annotation_issues.append(str(exc))
                continue
            source_records[(orthomosaic, index)] = projected
        source_files[orthomosaic]["eligible_annotation_count"] = eligible_count

    add_check(
        checks,
        "annotation_quality",
        not annotation_issues,
        "high",
        (
            "Eligible annotations have usable polygons; boundary-crossing "
            "bounds are clipped deterministically to the source raster."
        ),
        issue_count=len(annotation_issues),
        first_issues=annotation_issues[:10],
        boundary_crossing_polygon_count=polygon_out_of_bounds,
        excluded_label_counts=dict(sorted(excluded_labels.items())),
    )
    return source_label_counts, source_records


def _compare_manifest_records(rows, source_records, checks):
    """Report duplicate keys, missing records and differences from the source annotations."""
    manifest_records: dict[tuple[str, int], dict[str, Any]] = {}
    duplicate_manifest_keys: list[str] = []
    for row in rows:
        key = (row["orthomosaic"], int(row["record_index"]))
        if key in manifest_records:
            duplicate_manifest_keys.append(f"{key[0]}::{key[1]}")
        manifest_records[key] = manifest_projection(row)

    missing_from_manifest = sorted(set(source_records) - set(manifest_records))
    absent_from_source = sorted(set(manifest_records) - set(source_records))
    mismatches: list[dict[str, Any]] = []
    for key in sorted(set(source_records) & set(manifest_records)):
        if source_records[key] != manifest_records[key]:
            differences = {
                field: {
                    "source": source_records[key].get(field),
                    "manifest": manifest_records[key].get(field),
                }
                for field in source_records[key]
                if source_records[key].get(field)
                != manifest_records[key].get(field)
            }
            mismatches.append(
                {"orthomosaic": key[0], "record_index": key[1], **differences}
            )

    annotation_match_passed = (
        not duplicate_manifest_keys
        and not missing_from_manifest
        and not absent_from_source
        and not mismatches
    )
    add_check(
        checks,
        "manifest_matches_annotations",
        annotation_match_passed,
        "critical",
        "Manifest records reproduce the eligible source annotations exactly.",
        source_eligible_records=len(source_records),
        manifest_records=len(manifest_records),
        duplicate_manifest_keys=duplicate_manifest_keys[:10],
        missing_from_manifest_count=len(missing_from_manifest),
        absent_from_source_count=len(absent_from_source),
        mismatch_count=len(mismatches),
        first_mismatches=mismatches[:5],
    )


def _check_subset_membership(rows, checks):
    """Check the expected subset sizes and whether smaller subsets are nested in larger ones."""
    subset_counts: dict[str, int] = {}
    subset_errors: list[str] = []
    subset_sets: dict[str, set[str]] = {}
    for column, expected_count in EXPECTED_SUBSET_COUNTS.items():
        try:
            selected = {
                row["building_id"] for row in rows if bool_value(row[column])
            }
        except ValueError as exc:
            subset_errors.append(str(exc))
            selected = set()
        subset_sets[column] = selected
        subset_counts[column] = len(selected)
        if len(selected) != expected_count:
            subset_errors.append(
                f"{column}: expected {expected_count}, got {len(selected)}"
            )
        outside_train = [
            row["building_id"]
            for row in rows
            if row["building_id"] in selected and row["split"] != "train"
        ]
        if outside_train:
            subset_errors.append(
                f"{column}: {len(outside_train)} records are outside train"
            )

    nested = (
        subset_sets["in_train_10pct"]
        <= subset_sets["in_train_20pct"]
        <= subset_sets["in_train_30pct"]
    )
    if not nested:
        subset_errors.append("The 10/20/30% subsets are not nested.")

    add_check(
        checks,
        "nested_training_subsets",
        not subset_errors,
        "critical",
        "The 10%, 20%, and 30% training subsets are nested and reproducible.",
        subset_counts=subset_counts,
        expected_subset_counts=EXPECTED_SUBSET_COUNTS,
        errors=subset_errors,
    )


def _check_source_isolation(rows, checks, columns, event_counts):
    """Report shared orthomosaics and the available evidence for duplicate and event isolation."""
    orthomosaic_splits = split_membership(rows, "orthomosaic")
    orthomosaic_overlap = {
        key: splits
        for key, splits in orthomosaic_splits.items()
        if len(splits) > 1
    }
    orthomosaic_counts_by_split = {
        orthomosaic: dict(
            sorted(
                Counter(
                    row["split"]
                    for row in rows
                    if row["orthomosaic"] == orthomosaic
                ).items()
            )
        )
        for orthomosaic in sorted(orthomosaic_splits)
    }
    add_check(
        checks,
        "orthomosaic_split_isolation",
        not orthomosaic_overlap,
        "critical",
        "Each source orthomosaic belongs to exactly one split.",
        overlapping_orthomosaic_count=len(orthomosaic_overlap),
        overlap=orthomosaic_overlap,
        counts_by_split=orthomosaic_counts_by_split,
    )

    duplicate_group_columns = sorted(
        {
            "flight_id",
            "sequence_id",
            "duplicate_group",
            "near_duplicate_group",
        }
        & set(columns)
    )
    add_check(
        checks,
        "sequence_and_duplicate_group_evidence",
        bool(duplicate_group_columns),
        "high",
        (
            "The manifest records flight, sequence, and duplicate-group "
            "evidence needed to verify those leakage controls."
        ),
        available_group_columns=duplicate_group_columns,
        required_evidence=[
            "flight or sequence grouping",
            "exact duplicate grouping",
            "perceptual near-duplicate grouping",
        ],
    )

    final_test_columns = sorted(
        {"dataset_role", "is_final_test_event", "event_role"} & set(columns)
    )
    add_check(
        checks,
        "final_test_event_declaration",
        bool(final_test_columns),
        "high",
        (
            "The manifest explicitly distinguishes development events from "
            "the untouched final-test event."
        ),
        available_role_columns=final_test_columns,
        development_events=sorted(event_counts),
    )


def validate(
    data_root: Path,
    manifest_path: Path,
    hash_source_files: bool = False,
) -> dict[str, Any]:
    """Compare a development CSV with its sources and return the freeze-readiness report.

    Stop at missing columns or files so that later checks never assume absent inputs.
    Set hash_source_files to include file digests in the source metadata."""
    rows, columns = load_manifest(manifest_path)
    checks: list[ValidationCheck] = []
    missing_columns = sorted(REQUIRED_COLUMNS - set(columns))
    add_check(
        checks,
        "manifest_schema",
        not missing_columns,
        "critical",
        "The manifest contains every required column.",
        missing_columns=missing_columns,
        column_count=len(columns),
    )
    if missing_columns:
        return build_report(data_root, manifest_path, rows, checks, {})

    file_pairs, missing_files, source_files = _index_source_files(
        rows, data_root, hash_source_files, checks
    )
    if missing_files:
        return build_report(
            data_root, manifest_path, rows, checks, source_files
        )

    raster_dimensions = _check_raster_dimensions(file_pairs, source_files, checks)

    source_label_counts, source_records = _read_source_annotations(
        file_pairs, source_files, raster_dimensions, checks
    )

    _compare_manifest_records(rows, source_records, checks)

    split_counts = Counter(row["split"] for row in rows)
    label_counts = Counter(row["label"] for row in rows)
    event_counts = Counter(row["event"] for row in rows)
    add_check(
        checks,
        "expected_population",
        len(rows) == EXPECTED_TOTAL
        and dict(split_counts) == EXPECTED_SPLIT_COUNTS
        and label_counts == source_label_counts,
        "critical",
        "Population, split counts, and class counts match the frozen record.",
        row_count=len(rows),
        expected_row_count=EXPECTED_TOTAL,
        split_counts=dict(sorted(split_counts.items())),
        expected_split_counts=EXPECTED_SPLIT_COUNTS,
        label_counts=dict(sorted(label_counts.items())),
        event_counts=dict(sorted(event_counts.items())),
    )

    duplicate_ids = {
        field: duplicate_values(rows, field)
        for field in ("id", "building_id", "view_id")
    }
    add_check(
        checks,
        "entity_uniqueness",
        not any(duplicate_ids.values()),
        "critical",
        "IDs, building IDs, and view IDs are unique at manifest grain.",
        duplicate_counts={
            field: len(values) for field, values in duplicate_ids.items()
        },
        first_duplicate_values={
            field: values[:10] for field, values in duplicate_ids.items()
        },
    )

    _check_subset_membership(rows, checks)

    building_splits = split_membership(rows, "building_id")
    building_overlap = {
        key: splits for key, splits in building_splits.items() if len(splits) > 1
    }
    add_check(
        checks,
        "building_split_isolation",
        not building_overlap,
        "critical",
        "Each building identity belongs to exactly one split.",
        overlapping_building_count=len(building_overlap),
        first_overlaps=dict(list(building_overlap.items())[:10]),
    )

    _check_source_isolation(rows, checks, columns, event_counts)

    return build_report(data_root, manifest_path, rows, checks, source_files)


def build_report(
    data_root: Path,
    manifest_path: Path,
    rows: list[dict[str, str]],
    checks: list[ValidationCheck],
    source_files: dict[str, Any],
) -> dict[str, Any]:
    """Combine checks, source metadata and manifest statistics into a readiness report."""
    failed = [check for check in checks if not check.passed]
    blocking = [
        check
        for check in failed
        if check.severity in {"critical", "high"}
    ]
    status = "ready_to_freeze" if not blocking else "needs_revision"
    return {
        "validation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": DATASET_NAME,
        "status": status,
        "intended_grain": "one eligible building annotation per row",
        "data_root": str(data_root),
        "manifest": {
            "path": str(manifest_path),
            "row_count": len(rows),
            "sha256": sha256_file(manifest_path),
        },
        "source_files": source_files,
        "summary": {
            "checks_total": len(checks),
            "checks_passed": sum(check.passed for check in checks),
            "checks_failed": len(failed),
            "blocking_checks_failed": len(blocking),
        },
        "checks": [asdict(check) for check in checks],
    }


def main() -> int:
    """Write the requested report and exit successfully only for a freeze-ready manifest."""
    args = parse_args()
    report = validate(
        data_root=args.data_root.resolve(),
        manifest_path=args.manifest.resolve(),
        hash_source_files=args.hash_source_files,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if not args.quiet:
        logger.info(rendered)
    else:
        logger.info(
            f"Validation status: {report['status']} "
            f"({report['summary']['checks_passed']}/"
            f"{report['summary']['checks_total']} checks passed)"
        )
    return 0 if report["status"] == "ready_to_freeze" else 1


if __name__ == "__main__":
    raise SystemExit(main())
