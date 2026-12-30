#!/usr/bin/env python3
"""Validate the YOLO UAV final-event seal and scan development manifests.

This guard reads only the seal configuration and CSV manifest text. It never
opens source imagery or annotation files. Every manifest column is scanned so
the guard still catches a sealed source when the event column is missing or
incorrect.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from uavdamage._logging import get_logger

logger = get_logger(__name__)


DEFAULT_SEAL = Path("configs/yolov8_uav_final_event_seal.json")
REQUIRED_PROHIBITIONS = {
    "development_manifest_inclusion",
    "preprocessing_selection",
    "augmentation_selection",
    "architecture_selection",
    "hyperparameter_selection",
    "checkpoint_selection",
    "threshold_selection",
    "early_stopping",
    "normalization_statistics",
}


class FinalEventSealError(ValueError):
    """Raised when the seal is invalid or a manifest references final data."""


@dataclass(frozen=True)
class SealRules:
    canonical_event_name: str
    normalized_event_aliases: frozenset[str]
    normalized_source_identifiers: frozenset[str]


def normalize(value: str) -> str:
    """Return the comparison form fixed by the seal policy."""

    normalized = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    return " ".join(normalized.split())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FinalEventSealError(message)


def load_seal(path: Path = DEFAULT_SEAL) -> tuple[dict[str, Any], SealRules]:
    """Load and fail-closed validate a final-event seal configuration."""

    with path.open(encoding="utf-8") as source:
        seal = json.load(source)

    _require(seal.get("status") == "DECLARED_AND_SEALED", "Final-event seal is not active")
    _require(seal.get("project_role") == "final_test_only", "Final event has the wrong role")
    _require(seal.get("sealed_until_phase") == 13, "Final event must remain sealed until phase 13")

    canonical_name = str(seal.get("canonical_event_name", "")).strip()
    _require(bool(canonical_name), "Final-event canonical name is missing")

    aliases = [str(value) for value in seal.get("event_aliases", [])]
    normalized_aliases = frozenset(normalize(value) for value in aliases if normalize(value))
    _require(normalize(canonical_name) in normalized_aliases, "Canonical final-event name is not guarded")

    source_ids = [str(value) for value in seal.get("sealed_source_identifiers", [])]
    normalized_source_ids = frozenset(normalize(value) for value in source_ids if normalize(value))
    _require(bool(normalized_source_ids), "No final-event source identifiers are guarded")

    access = seal.get("pre_phase_13_access", {})
    for field in (
        "imagery_reads",
        "annotation_reads",
        "source_example_file_reads",
        "class_distribution_reads",
        "metric_reads",
    ):
        _require(access.get(field) == 0, f"Final-event seal records non-zero {field}")
    _require(
        access.get("catalogue_documentation_example_exposures") == 1,
        "Official catalogue example exposure must remain documented",
    )
    _require(
        access.get("aggregate_event_summary_exposures") == 1,
        "Official aggregate metadata exposure must remain documented",
    )
    _require(access.get("permitted_uses") == [], "Final event has a permitted pre-freeze use")

    prohibited = set(seal.get("prohibited_uses", []))
    missing = sorted(REQUIRED_PROHIBITIONS - prohibited)
    _require(not missing, f"Final-event seal is missing prohibitions: {missing}")

    guard = seal.get("guard_policy", {})
    for field in (
        "reject_event_alias_substring",
        "reject_source_identifier_substring",
        "scan_all_manifest_columns",
        "fail_closed_on_invalid_seal",
    ):
        _require(guard.get(field) is True, f"Final-event guard policy disables {field}")

    return seal, SealRules(
        canonical_event_name=canonical_name,
        normalized_event_aliases=normalized_aliases,
        normalized_source_identifiers=normalized_source_ids,
    )


def prohibited_references(row: dict[str, str], rules: SealRules) -> list[dict[str, str]]:
    """Return every sealed-event reference found in one manifest row."""

    matches: list[dict[str, str]] = []
    for column, raw_value in row.items():
        value = normalize(raw_value or "")
        if not value:
            continue
        if any(alias in value for alias in rules.normalized_event_aliases):
            matches.append({"column": column, "match_type": "event_alias"})
        for source_id in rules.normalized_source_identifiers:
            if source_id in value:
                matches.append(
                    {
                        "column": column,
                        "match_type": "sealed_source_identifier",
                    }
                )
    return matches


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_manifest(path: Path, rules: SealRules) -> dict[str, Any]:
    """Scan one development CSV and raise if it references final-event data."""

    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        _require(bool(reader.fieldnames), f"Manifest has no CSV header: {path}")
        matches: list[dict[str, Any]] = []
        row_count = 0
        for row_number, row in enumerate(reader, start=2):
            row_count += 1
            for match in prohibited_references(row, rules):
                matches.append({"row": row_number, **match})

    if matches:
        raise FinalEventSealError(
            f"Development manifest references sealed final-event data: {path}; "
            f"first matches={matches[:10]}"
        )

    return {
        "path": str(path),
        "rows_scanned": row_count,
        "columns_scanned": len(reader.fieldnames or []),
        "sha256": sha256_file(path),
        "sealed_references": 0,
        "status": "PASS",
    }


def audit_manifests(paths: Iterable[Path], rules: SealRules) -> list[dict[str, Any]]:
    return [audit_manifest(path, rules) for path in paths]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", type=Path, default=DEFAULT_SEAL)
    parser.add_argument(
        "--manifest",
        type=Path,
        action="append",
        default=[],
        help="Development CSV to scan; repeat for multiple manifests.",
    )
    parser.add_argument("--output", type=Path, help="Optional local JSON audit output.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seal, rules = load_seal(args.seal)
    audits = audit_manifests(args.manifest, rules)
    report = {
        "seal_id": seal["seal_id"],
        "status": "PASS",
        "final_event": rules.canonical_event_name,
        "source_data_reads": 0,
        "manifests": audits,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    logger.info(rendered, extra={"end": ''})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
