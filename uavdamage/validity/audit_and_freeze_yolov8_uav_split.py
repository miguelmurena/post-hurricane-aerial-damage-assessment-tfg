#!/usr/bin/env python3
"""Independently audit and cryptographically freeze the phase-5 UAV split.

The audit reads only CSV manifests and the final-event seal. It never opens
source imagery or annotations. A passing freeze pins the exact bytes of the
split, train, and validation manifests so downstream phases fail closed if any
manifest changes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from uavdamage._logging import get_logger
from uavdamage.validity.validate_yolov8_uav_final_event_seal import (
    audit_manifest,
    load_seal,
    sha256_file,
)

logger = get_logger(__name__)


DEFAULT_CONFIG = Path("configs/yolov8_uav_split_freeze.json")
DEFAULT_OUTPUT_DIR = Path("outputs/local_context/yolov8_uav_phase6_split_freeze")
ROLES = ("TRAIN", "VALIDATION")
REQUIRED_COLUMNS = {
    "sample_id",
    "building_id",
    "building_group_id",
    "source_file",
    "event",
    "label",
    "eligibility_status",
    "future_split",
    "augmentation_applied",
    "exact_hash_sha256",
    "exact_duplicate_group",
    "perceptual_duplicate_group",
    "duplicate_review_status",
    "orthomosaic_group",
    "flight_group",
    "sequence_group",
    "split_id",
    "split_seed",
    "split_group_id",
    "derivation_group_id",
    "split_stratum",
    "split_stratum_group_count",
    "split_stratum_validation_group_target",
    "split_assignment_rule",
    "dark_rgb_validity_used",
    "global_auto_contrast_applied",
    "median_3x3_applied",
}


class SplitFreezeError(ValueError):
    """Raised when the split cannot be audited or frozen safely."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SplitFreezeError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        config = json.load(source)
    validate_config(config)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    _require(config.get("freeze_id") == "Y8-UAV-SPLIT-FREEZE-v1", "Wrong freeze ID")
    _require(config.get("protocol_id") == "Y8-UAV-PROTOCOL-v1", "Wrong protocol ID")
    _require(
        config.get("master_manifest_id") == "Y8-UAV-MASTER-MANIFEST-v1",
        "Wrong master-manifest ID",
    )
    _require(config.get("split_id") == "Y8-UAV-SPLIT-v1", "Wrong split ID")
    _require(config.get("phase") == 6, "Freeze configuration must belong to phase 6")
    _require(config.get("split_seed") == 17, "Split seed changed")
    _require(
        config.get("claim_boundary") == "within-source validation only",
        "Validation claim boundary changed",
    )
    manifests = config.get("manifests")
    _require(isinstance(manifests, dict), "Manifest fingerprints are missing")
    _require(set(manifests) == {"split", "train", "validation"}, "Wrong manifests")
    for name, spec in manifests.items():
        _require(bool(spec.get("path")), f"{name} manifest path is missing")
        _require(int(spec.get("rows", -1)) >= 0, f"{name} row count is invalid")
        digest = str(spec.get("sha256", ""))
        _require(len(digest) == 64, f"{name} SHA-256 is missing")
        _require(
            all(character in "0123456789abcdef" for character in digest),
            f"{name} SHA-256 is not lowercase hexadecimal",
        )
    combined_digest = str(config.get("expected_combined_manifest_fingerprint_sha256", ""))
    _require(len(combined_digest) == 64, "Combined manifest fingerprint is missing")
    _require(
        all(character in "0123456789abcdef" for character in combined_digest),
        "Combined manifest fingerprint is not lowercase hexadecimal",
    )
    _require(manifests["train"].get("role") == "TRAIN", "Wrong train role")
    _require(
        manifests["validation"].get("role") == "VALIDATION",
        "Wrong validation role",
    )
    _require(len(config.get("expected_sources", [])) == 5, "Exactly five sources required")
    _require(
        config.get("expected_labels")
        == ["no damage", "minor damage", "major damage", "destroyed"],
        "Four-class order changed",
    )
    _require(
        config.get("protected_overlap_fields")
        == [
            "building_id",
            "building_group_id",
            "derivation_group_id",
            "exact_hash_sha256",
            "exact_duplicate_group",
            "perceptual_duplicate_group",
            "split_group_id",
        ],
        "Protected overlap fields changed",
    )
    _require(
        config.get("intentionally_shared_source_fields")
        == ["source_file", "orthomosaic_group", "flight_group", "sequence_group"],
        "Intentional within-source boundary changed",
    )
    _require(config.get("validation_fraction") == 0.3, "Validation fraction changed")
    _require(
        config.get("rounding_rule") == "round_half_up_on_group_count",
        "Rounding rule changed",
    )
    _require(
        config.get("singleton_stratum_role") == "VALIDATION",
        "Singleton-stratum rule changed",
    )
    policy = config.get("freeze_policy", {})
    _require(policy.get("fingerprint_algorithm") == "sha256", "Wrong hash algorithm")
    _require(
        policy.get("downstream_use_requires_hash_match") is True,
        "Downstream hash verification must fail closed",
    )
    _require(
        policy.get("changes_require_new_freeze_id") is True,
        "Manifest changes must require a new freeze ID",
    )


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fields = list(reader.fieldnames or [])
        _require(bool(fields), f"Manifest has no header: {path}")
        return list(reader), fields


def false_flag(value: str, field: str) -> bool:
    normalized = value.strip().casefold()
    _require(normalized in {"true", "false"}, f"Ambiguous boolean in {field}: {value!r}")
    return normalized == "false"


def nonempty_values(rows: Iterable[dict[str, str]], field: str) -> set[str]:
    return {row[field].strip() for row in rows if row[field].strip()}


def overlap_values(
    train_rows: Iterable[dict[str, str]],
    validation_rows: Iterable[dict[str, str]],
    field: str,
) -> list[str]:
    return sorted(
        nonempty_values(train_rows, field)
        & nonempty_values(validation_rows, field)
    )


def rows_by_sample(rows: Sequence[dict[str, str]], name: str) -> dict[str, dict[str, str]]:
    sample_ids = [row["sample_id"].strip() for row in rows]
    _require(all(sample_ids), f"{name} contains an empty sample ID")
    _require(len(sample_ids) == len(set(sample_ids)), f"{name} contains duplicate sample IDs")
    return {row["sample_id"]: row for row in rows}


def validate_manifest_hashes(
    config: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, str]]], list[str], dict[str, Any]]:
    loaded: dict[str, list[dict[str, str]]] = {}
    common_fields: list[str] | None = None
    fingerprints: dict[str, Any] = {}
    for name in ("split", "train", "validation"):
        spec = config["manifests"][name]
        path = Path(spec["path"])
        _require(path.is_file(), f"Frozen manifest is missing: {path}")
        actual_hash = sha256_file(path)
        _require(
            actual_hash == spec["sha256"],
            f"{name} manifest changed after phase 5: expected {spec['sha256']}, got {actual_hash}",
        )
        rows, fields = read_csv(path)
        _require(len(rows) == int(spec["rows"]), f"{name} row count changed")
        missing = sorted(REQUIRED_COLUMNS - set(fields))
        _require(not missing, f"{name} manifest is missing columns: {missing}")
        if common_fields is None:
            common_fields = fields
        else:
            _require(fields == common_fields, "Manifest CSV schemas or column order differ")
        loaded[name] = rows
        fingerprints[name] = {
            "path": str(path),
            "rows": len(rows),
            "columns": len(fields),
            "sha256": actual_hash,
        }
    return loaded, list(common_fields or []), fingerprints


def round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def validation_group_target(group_count: int, fraction: float) -> int:
    _require(group_count >= 1, "Cannot audit an empty stratum")
    target = max(1, round_half_up(group_count * fraction))
    if group_count >= 2:
        target = min(target, group_count - 1)
    return target


def audit_strata(
    rows: Sequence[dict[str, str]], config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    strata: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        strata[(row["source_file"], row["label"])].append(row)
    expected = {
        (source, label)
        for source in config["expected_sources"]
        for label in config["expected_labels"]
    }
    _require(set(strata) == expected, "The 20 expected source/class strata changed")

    report: list[dict[str, Any]] = []
    for (source, label), members in sorted(strata.items()):
        roles_by_group: dict[str, set[str]] = defaultdict(set)
        for row in members:
            roles_by_group[row["split_group_id"]].add(row["future_split"])
        _require(
            all(len(roles) == 1 for roles in roles_by_group.values()),
            f"A split group crosses roles in {source} / {label}",
        )
        validation_groups = sum(
            next(iter(roles)) == "VALIDATION" for roles in roles_by_group.values()
        )
        train_groups = sum(next(iter(roles)) == "TRAIN" for roles in roles_by_group.values())
        target = validation_group_target(
            len(roles_by_group), float(config["validation_fraction"])
        )
        _require(
            validation_groups == target,
            f"Validation group target changed in {source} / {label}",
        )
        if len(roles_by_group) >= 2:
            _require(train_groups >= 1, f"Training support is missing in {source} / {label}")
        else:
            _require(
                validation_groups == 1 and train_groups == 0,
                f"Singleton rule changed in {source} / {label}",
            )
        row_counts = Counter(row["future_split"] for row in members)
        report.append(
            {
                "source": source,
                "label": label,
                "eligible_rows": len(members),
                "train_rows": row_counts["TRAIN"],
                "validation_rows": row_counts["VALIDATION"],
                "validation_row_fraction": row_counts["VALIDATION"] / len(members),
                "eligible_groups": len(roles_by_group),
                "train_groups": train_groups,
                "validation_groups": validation_groups,
                "validation_group_target": target,
                "ratio_interpretation": (
                    "SINGLETON_VALIDATION_EXCEPTION"
                    if len(roles_by_group) == 1
                    else "EXACT_ROUND_HALF_UP_GROUP_TARGET"
                ),
            }
        )
    return report


def combined_fingerprint(fingerprints: Mapping[str, Mapping[str, Any]]) -> str:
    payload = {
        name: {
            "path": fingerprints[name]["path"],
            "rows": int(fingerprints[name]["rows"]),
            "sha256": fingerprints[name]["sha256"],
        }
        for name in sorted(fingerprints)
    }
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _validate_split_rows(
    eligible, train_by_id, validation_by_id, train_rows, expected_counts, validation_rows,
    split_by_id, config,
):
    """Match train and validation identities against the eligible population and frozen assignments."""
    split_train = {row["sample_id"] for row in eligible if row["future_split"] == "TRAIN"}
    split_validation = {
        row["sample_id"] for row in eligible if row["future_split"] == "VALIDATION"
    }
    _require(not split_train & split_validation, "Sample IDs cross train and validation")
    _require(set(train_by_id) == split_train, "Train manifest is not the exact TRAIN projection")
    _require(
        set(validation_by_id) == split_validation,
        "Validation manifest is not the exact VALIDATION projection",
    )
    _require(len(train_rows) == expected_counts["train_rows"], "Train count changed")
    _require(
        len(validation_rows) == expected_counts["validation_rows"],
        "Validation count changed",
    )
    for sample_id, row in train_by_id.items():
        _require(row == split_by_id[sample_id], f"Train row content changed: {sample_id}")
        _require(row["future_split"] == "TRAIN", "Train manifest contains another role")
    for sample_id, row in validation_by_id.items():
        _require(
            row == split_by_id[sample_id],
            f"Validation row content changed: {sample_id}",
        )
        _require(
            row["future_split"] == "VALIDATION",
            "Validation manifest contains another role",
        )

    for row in eligible:
        _require(row["split_id"] == config["split_id"], "Split ID changed")
        _require(row["split_seed"] == str(config["split_seed"]), "Split seed changed")
        _require(row["building_id"].strip() != "", "Eligible building ID is empty")
        _require(
            row["derivation_group_id"] == row["building_group_id"],
            "Derived-sample group does not inherit the building group",
        )
        _require(row["split_group_id"].strip() != "", "Split group is empty")
        _require(row["exact_hash_sha256"].strip() != "", "Exact hash is empty")
        _require(row["exact_duplicate_group"].strip() != "", "Exact group is empty")
        _require(
            row["perceptual_duplicate_group"].strip() != "",
            "Perceptual duplicate group is empty",
        )
        _require(
            row["duplicate_review_status"] != "PENDING_VISUAL_REVIEW",
            "A perceptual-duplicate candidate remains unreviewed",
        )
        _require(
            row["split_assignment_rule"] == config["rounding_rule"],
            "Split assignment rule changed",
        )


def _check_protected_fields(config, train_rows, validation_rows, split_rows):
    """Reject overlap on protected fields or augmentation of validation samples."""
    protected_overlaps = {
        field: overlap_values(train_rows, validation_rows, field)
        for field in config["protected_overlap_fields"]
    }
    for field, values in protected_overlaps.items():
        _require(not values, f"Protected {field} values cross roles: {values[:10]}")

    validation_augmentations = [
        row["sample_id"]
        for row in validation_rows
        if not false_flag(row["augmentation_applied"], "augmentation_applied")
    ]
    _require(not validation_augmentations, "Validation contains augmentations")
    _require(
        all(false_flag(row["augmentation_applied"], "augmentation_applied") for row in train_rows),
        "The phase-6 frozen train manifest must precede augmentation",
    )
    for field in (
        "dark_rgb_validity_used",
        "global_auto_contrast_applied",
        "median_3x3_applied",
    ):
        _require(
            all(false_flag(row[field], field) for row in split_rows),
            f"Rejected processing was reintroduced: {field}",
        )
    return (
        protected_overlaps, validation_augmentations,
    )


def audit_split(config: Mapping[str, Any]) -> dict[str, Any]:
    loaded, _fields, fingerprints = validate_manifest_hashes(config)
    split_rows = loaded["split"]
    train_rows = loaded["train"]
    validation_rows = loaded["validation"]
    split_by_id = rows_by_sample(split_rows, "split manifest")
    train_by_id = rows_by_sample(train_rows, "train manifest")
    validation_by_id = rows_by_sample(validation_rows, "validation manifest")

    expected_counts = config["expected_counts"]
    _require(len(split_rows) == expected_counts["raw_rows"], "Raw row count changed")
    eligible = [row for row in split_rows if row["eligibility_status"] == "ELIGIBLE"]
    excluded = [row for row in split_rows if row["eligibility_status"] == "EXCLUDED"]
    _require(len(eligible) == expected_counts["eligible_rows"], "Eligible row count changed")
    _require(len(excluded) == expected_counts["excluded_rows"], "Excluded row count changed")
    _require(
        all(row["future_split"] == "EXCLUDED" for row in excluded),
        "An excluded row entered train or validation",
    )
    _require(
        all(row["future_split"] in ROLES for row in eligible),
        "An eligible row is not assigned to train or validation",
    )

    _validate_split_rows(
        eligible, train_by_id, validation_by_id, train_rows, expected_counts,
        validation_rows, split_by_id, config,
    )

    (
        protected_overlaps, validation_augmentations,
    ) = _check_protected_fields(config, train_rows, validation_rows, split_rows)

    strata = audit_strata(eligible, config)
    actual_sources = {row["source_file"] for row in eligible}
    actual_labels = {row["label"] for row in eligible}
    _require(actual_sources == set(config["expected_sources"]), "Source set changed")
    _require(actual_labels == set(config["expected_labels"]), "Label set changed")

    _, seal_rules = load_seal(Path(config["final_event_seal"]))
    final_event_audits = [
        audit_manifest(Path(config["manifests"][name]["path"]), seal_rules)
        for name in ("split", "train", "validation")
    ]
    allowed_source_overlaps = {
        field: {
            "count": len(overlap_values(train_rows, validation_rows, field)),
            "values": overlap_values(train_rows, validation_rows, field),
            "policy": "ALLOWED_BY_EXPLICIT_WITHIN_SOURCE_VALIDATION_DECISION",
        }
        for field in config["intentionally_shared_source_fields"]
    }
    combined_digest = combined_fingerprint(fingerprints)
    _require(
        combined_digest == config["expected_combined_manifest_fingerprint_sha256"],
        "Combined manifest fingerprint changed",
    )
    checks = {
        "manifest_hashes_match_phase5": True,
        "manifest_rows_and_schemas_match": True,
        "train_and_validation_are_exact_split_projections": True,
        "zero_sample_id_overlap": True,
        "zero_building_id_overlap": not protected_overlaps["building_id"],
        "zero_derived_building_overlap": not protected_overlaps["derivation_group_id"],
        "zero_exact_duplicate_overlap": (
            not protected_overlaps["exact_hash_sha256"]
            and not protected_overlaps["exact_duplicate_group"]
        ),
        "zero_confirmed_perceptual_duplicate_overlap": not protected_overlaps[
            "perceptual_duplicate_group"
        ],
        "zero_unreviewed_perceptual_candidates": all(
            row["duplicate_review_status"] != "PENDING_VISUAL_REVIEW" for row in eligible
        ),
        "zero_validation_augmentations": not validation_augmentations,
        "zero_train_augmentations_before_materialization": True,
        "zero_final_event_references": all(
            item["status"] == "PASS" and item["sealed_references"] == 0
            for item in final_event_audits
        ),
        "source_class_group_targets_match_70_30_rule": len(strata) == 20,
        "excluded_rows_remain_outside_model_roles": True,
        "rejected_preprocessing_remains_absent": True,
        "within_source_claim_boundary_recorded": True,
    }
    _require(all(checks.values()), "One or more phase-6 checks failed")
    return {
        "phase": 6,
        "status": "FROZEN",
        "freeze_id": config["freeze_id"],
        "protocol_id": config["protocol_id"],
        "master_manifest_id": config["master_manifest_id"],
        "split_id": config["split_id"],
        "split_seed": config["split_seed"],
        "claim_boundary": config["claim_boundary"],
        "manifest_fingerprints": fingerprints,
        "combined_manifest_fingerprint_sha256": combined_digest,
        "counts": {
            "raw_rows": len(split_rows),
            "eligible_rows": len(eligible),
            "excluded_rows": len(excluded),
            "train_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "train_fraction": len(train_rows) / len(eligible),
            "validation_fraction": len(validation_rows) / len(eligible),
        },
        "protected_overlap_counts": {
            field: len(values) for field, values in protected_overlaps.items()
        },
        "protected_overlap_examples": {
            field: values[:10] for field, values in protected_overlaps.items()
        },
        "intentionally_shared_source_groups": allowed_source_overlaps,
        "source_class_strata": strata,
        "final_event_audits": final_event_audits,
        "checks": checks,
        "limitations": [
            "Different buildings from the same source file, orthomosaic surrogate, flight surrogate, and "
            "sequence surrogate intentionally occur in both roles.",
            "The split supports within-source validation only and does not demonstrate transfer to an "
            "unseen file, region, or hurricane.",
            "The sole Hurricane Idalia destroyed building is validation-only, so that cell has no "
            "training support and is not a stable performance estimate.",
        ],
        "downstream_guard": {
            "required": True,
            "rule": (
                "Before materialization or training, recompute all three SHA-256 values and require "
                "exact matches to configs/yolov8_uav_split_freeze.json."
            ),
            "manifest_changes_require": "a new freeze ID and a complete phase-6 audit",
        },
    }


def write_outputs(report: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = output_dir / "leakage_audit.json"
    freeze_path = output_dir / "frozen_manifest_fingerprints.json"
    audit_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    freeze_payload = {
        "freeze_id": report["freeze_id"],
        "status": report["status"],
        "split_id": report["split_id"],
        "manifest_fingerprints": report["manifest_fingerprints"],
        "combined_manifest_fingerprint_sha256": report[
            "combined_manifest_fingerprint_sha256"
        ],
        "downstream_guard": report["downstream_guard"],
    }
    freeze_path.write_text(
        json.dumps(freeze_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    report = audit_split(config)
    write_outputs(report, args.output_dir)
    logger.info(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
