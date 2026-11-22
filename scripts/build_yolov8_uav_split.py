#!/usr/bin/env python3
"""Build the phase-5 grouped, source-wise 70/30 YOLO UAV split.

The builder reads only the phase-4 CSV manifest. It does not open imagery or
annotations. Eligible rows are connected through building, exact-duplicate,
and confirmed perceptual-duplicate groups before each source/class stratum is
split deterministically with seed 17.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    from scripts.validate_yolov8_uav_final_event_seal import (
        audit_manifest,
        load_seal,
        sha256_file,
    )
except ImportError:  # Support ``python scripts/...py``.
    from validate_yolov8_uav_final_event_seal import (
        audit_manifest,
        load_seal,
        sha256_file,
    )


DEFAULT_CONFIG = Path("configs/yolov8_uav_split.json")
DEFAULT_OUTPUT_DIR = Path("outputs/local_context/yolov8_uav_phase5_split")
SPLIT_ROLES = {"TRAIN", "VALIDATION"}
SPLIT_METADATA_FIELDS = (
    "split_id",
    "split_seed",
    "split_group_id",
    "derivation_group_id",
    "split_stratum",
    "split_rank_within_stratum",
    "split_stratum_group_count",
    "split_stratum_validation_group_target",
    "split_assignment_rule",
)


class SplitBuildError(ValueError):
    """Raised when a safe, protocol-compliant split cannot be built."""


class UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            self.parent[right_root] = left_root
        else:
            self.parent[left_root] = right_root


@dataclass(frozen=True)
class SplitGroup:
    split_group_id: str
    sample_ids: tuple[str, ...]
    source: str
    label: str

    @property
    def row_count(self) -> int:
        return len(self.sample_ids)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SplitBuildError(message)


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        config = json.load(source)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    _require(config.get("protocol_id") == "Y8-UAV-PROTOCOL-v1", "Wrong protocol")
    _require(
        config.get("master_manifest_id") == "Y8-UAV-MASTER-MANIFEST-v1",
        "Wrong master manifest",
    )
    _require(config.get("seed") == 17, "Split seed must remain 17")
    _require(config.get("train_fraction") == 0.7, "Train fraction must be 0.70")
    _require(
        config.get("validation_fraction") == 0.3,
        "Validation fraction must be 0.30",
    )
    _require(
        math.isclose(
            float(config["train_fraction"]) + float(config["validation_fraction"]),
            1.0,
        ),
        "Train and validation fractions must sum to one",
    )
    _require(
        config.get("rounding_rule") == "round_half_up_on_group_count",
        "Rounding rule must be round-half-up on group count",
    )
    _require(
        config.get("minimum_validation_groups_per_nonempty_stratum") == 1,
        "Every non-empty source/class stratum needs validation support",
    )
    _require(
        config.get("minimum_training_groups_when_stratum_has_at_least_two") == 1,
        "Every source/class stratum with at least two groups needs train support",
    )
    _require(
        config.get("singleton_stratum_role") == "VALIDATION",
        "Singleton strata must remain visible in validation",
    )
    _require(
        config.get("group_fields")
        == [
            "building_group_id",
            "exact_duplicate_group",
            "perceptual_duplicate_group",
        ],
        "Required leakage groups changed",
    )
    _require(
        config.get("derivation_group_source") == "building_group_id",
        "Derived samples must inherit the building assignment",
    )
    _require(config.get("excluded_row_role") == "EXCLUDED", "Wrong excluded role")
    _require(
        config.get("claim_boundary") == "within-source validation only",
        "Validation claim boundary changed",
    )
    _require(len(config.get("expected_sources", [])) == 5, "Exactly five sources required")
    _require(len(set(config["expected_sources"])) == 5, "Source names must be unique")
    _require(
        config.get("expected_labels")
        == ["no damage", "minor damage", "major damage", "destroyed"],
        "Four-class order changed",
    )
    digest = str(config.get("expected_input_sha256", ""))
    _require(len(digest) == 64, "Expected master-manifest SHA-256 is missing")


def read_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fieldnames = list(reader.fieldnames or [])
        _require(bool(fieldnames), "Master manifest has no CSV header")
        return list(reader), fieldnames


def validate_manifest_rows(
    config: dict[str, Any], rows: Sequence[dict[str, str]], fieldnames: Sequence[str]
) -> None:
    required = {
        "sample_id",
        "building_group_id",
        "source_file",
        "event",
        "label",
        "class_id",
        "exact_duplicate_group",
        "perceptual_duplicate_group",
        "eligibility_status",
        "future_split",
        "augmentation_applied",
        "dark_rgb_validity_used",
        "global_auto_contrast_applied",
        "median_3x3_applied",
    }
    missing = sorted(required - set(fieldnames))
    _require(not missing, f"Master manifest is missing columns: {missing}")
    sample_ids = [row["sample_id"] for row in rows]
    _require(all(sample_ids), "Every master-manifest row needs a sample ID")
    _require(len(sample_ids) == len(set(sample_ids)), "Sample IDs must be unique")
    _require(
        all(row["future_split"] == "UNASSIGNED" for row in rows),
        "Phase-4 master rows must still be UNASSIGNED",
    )
    _require(
        all(row["eligibility_status"] in {"ELIGIBLE", "EXCLUDED"} for row in rows),
        "Master manifest cannot contain pending or unknown eligibility states",
    )
    _require(
        all(row["augmentation_applied"].casefold() == "false" for row in rows),
        "Master manifest contains augmentation",
    )
    for field in (
        "dark_rgb_validity_used",
        "global_auto_contrast_applied",
        "median_3x3_applied",
    ):
        _require(
            all(row[field].casefold() == "false" for row in rows),
            f"Master manifest reintroduces prohibited processing: {field}",
        )
    eligible = [
        row for row in rows if row["eligibility_status"] == config["eligible_status"]
    ]
    _require(
        len(eligible) == int(config["expected_eligible_rows"]),
        "Eligible row count changed from the phase-4 master manifest",
    )
    _require(
        {row[config["source_field"]] for row in eligible}
        == set(config["expected_sources"]),
        "Eligible source boundary changed",
    )
    _require(
        {row[config["stratify_field"]] for row in eligible}
        == set(config["expected_labels"]),
        "Eligible class boundary changed",
    )


def round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def validation_group_target(group_count: int, fraction: float) -> int:
    if group_count < 1:
        raise SplitBuildError("Cannot split an empty stratum")
    target = max(1, round_half_up(group_count * fraction))
    if group_count >= 2:
        target = min(target, group_count - 1)
    return target


def stable_digest(*parts: object) -> str:
    payload = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_split_groups(
    config: dict[str, Any], eligible_rows: Sequence[dict[str, str]]
) -> tuple[list[SplitGroup], dict[str, str]]:
    sample_ids = [row["sample_id"] for row in eligible_rows]
    union_find = UnionFind(sample_ids)
    for field in config["group_fields"]:
        members: dict[str, list[str]] = defaultdict(list)
        for row in eligible_rows:
            value = row[field].strip()
            _require(bool(value), f"Eligible row has an empty {field}")
            members[value].append(row["sample_id"])
        for values in members.values():
            first = values[0]
            for other in values[1:]:
                union_find.union(first, other)

    components: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in eligible_rows:
        components[union_find.find(row["sample_id"])].append(row)

    groups: list[SplitGroup] = []
    group_by_sample: dict[str, str] = {}
    for component_rows in components.values():
        ordered_ids = tuple(sorted(row["sample_id"] for row in component_rows))
        sources = {row[config["source_field"]] for row in component_rows}
        labels = {row[config["stratify_field"]] for row in component_rows}
        _require(
            len(sources) == 1,
            "A protected identity or duplicate group spans multiple sources",
        )
        _require(
            len(labels) == 1,
            "A protected identity or duplicate group contains conflicting labels",
        )
        group_id = "split::" + stable_digest(
            config["split_group_namespace"], *ordered_ids
        )[:20]
        group = SplitGroup(
            split_group_id=group_id,
            sample_ids=ordered_ids,
            source=next(iter(sources)),
            label=next(iter(labels)),
        )
        groups.append(group)
        for sample_id in ordered_ids:
            group_by_sample[sample_id] = group_id
    return sorted(groups, key=lambda item: item.split_group_id), group_by_sample


def selection_score(config: dict[str, Any], group: SplitGroup) -> str:
    return stable_digest(
        config["selection_namespace"],
        config["seed"],
        group.source,
        group.label,
        group.split_group_id,
    )


def assign_split(
    config: dict[str, Any], rows: Sequence[dict[str, str]]
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    eligible_rows = [
        row for row in rows if row["eligibility_status"] == config["eligible_status"]
    ]
    groups, group_by_sample = build_split_groups(config, eligible_rows)
    groups_by_id = {group.split_group_id: group for group in groups}
    strata: dict[tuple[str, str], list[SplitGroup]] = defaultdict(list)
    for group in groups:
        strata[(group.source, group.label)].append(group)

    expected_strata = {
        (source, label)
        for source in config["expected_sources"]
        for label in config["expected_labels"]
    }
    _require(set(strata) == expected_strata, "Every source must contain all four classes")

    role_by_group: dict[str, str] = {}
    rank_by_group: dict[str, int] = {}
    stratum_metadata: dict[tuple[str, str], dict[str, Any]] = {}
    for key in sorted(strata):
        ordered = sorted(
            strata[key],
            key=lambda group: (selection_score(config, group), group.split_group_id),
        )
        validation_target = validation_group_target(
            len(ordered), float(config["validation_fraction"])
        )
        for rank, group in enumerate(ordered, start=1):
            role_by_group[group.split_group_id] = (
                "VALIDATION" if rank <= validation_target else "TRAIN"
            )
            rank_by_group[group.split_group_id] = rank
        stratum_metadata[key] = {
            "eligible_groups": len(ordered),
            "eligible_rows": sum(group.row_count for group in ordered),
            "validation_group_target": validation_target,
            "singleton_validation_only": len(ordered) == 1,
        }

    assigned: list[dict[str, str]] = []
    for original in rows:
        row = dict(original)
        row["split_id"] = str(config["split_id"])
        row["split_seed"] = str(config["seed"])
        if row["eligibility_status"] != config["eligible_status"]:
            row["future_split"] = str(config["excluded_row_role"])
            for field in SPLIT_METADATA_FIELDS[2:]:
                row[field] = ""
            assigned.append(row)
            continue

        group_id = group_by_sample[row["sample_id"]]
        group = groups_by_id[group_id]
        key = (group.source, group.label)
        metadata = stratum_metadata[key]
        row["future_split"] = role_by_group[group_id]
        row["split_group_id"] = group_id
        row["derivation_group_id"] = row[config["derivation_group_source"]]
        row["split_stratum"] = f"{group.source}::{group.label}"
        row["split_rank_within_stratum"] = str(rank_by_group[group_id])
        row["split_stratum_group_count"] = str(metadata["eligible_groups"])
        row["split_stratum_validation_group_target"] = str(
            metadata["validation_group_target"]
        )
        row["split_assignment_rule"] = str(config["rounding_rule"])
        assigned.append(row)

    return assigned, {
        "groups": groups,
        "role_by_group": role_by_group,
        "stratum_metadata": stratum_metadata,
    }


def nested_distribution(
    rows: Sequence[dict[str, str]], config: dict[str, Any]
) -> dict[str, dict[str, dict[str, int]]]:
    counts: Counter[tuple[str, str, str]] = Counter(
        (
            row["future_split"],
            row[config["source_field"]],
            row[config["stratify_field"]],
        )
        for row in rows
        if row["future_split"] in SPLIT_ROLES
    )
    result: dict[str, dict[str, dict[str, int]]] = {}
    for role in ("TRAIN", "VALIDATION"):
        result[role] = {}
        for source in config["expected_sources"]:
            result[role][source] = {
                label: counts[(role, source, label)]
                for label in config["expected_labels"]
            }
    return result


def group_role_conflicts(rows: Sequence[dict[str, str]], field: str) -> list[str]:
    roles: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["future_split"] in SPLIT_ROLES:
            roles[row[field]].add(row["future_split"])
    return sorted(group for group, values in roles.items() if len(values) > 1)


def summarize(
    config: dict[str, Any],
    assigned_rows: Sequence[dict[str, str]],
    assignment: dict[str, Any],
    input_manifest: Path,
    input_audit: dict[str, Any],
) -> dict[str, Any]:
    eligible = [row for row in assigned_rows if row["future_split"] in SPLIT_ROLES]
    train = [row for row in eligible if row["future_split"] == "TRAIN"]
    validation = [row for row in eligible if row["future_split"] == "VALIDATION"]
    distribution = nested_distribution(eligible, config)
    singleton_strata = [
        {
            "source": source,
            "label": label,
            "eligible_groups": metadata["eligible_groups"],
            "assigned_role": "VALIDATION",
        }
        for (source, label), metadata in sorted(assignment["stratum_metadata"].items())
        if metadata["singleton_validation_only"]
    ]
    protected_fields = ["split_group_id", *config["group_fields"]]
    conflicts = {
        field: group_role_conflicts(eligible, field) for field in protected_fields
    }
    checks = {
        "input_master_manifest_hash_matches": (
            sha256_file(input_manifest) == config["expected_input_sha256"]
        ),
        "expected_eligible_row_count": len(eligible) == config["expected_eligible_rows"],
        "all_eligible_rows_assigned_once": len(train) + len(validation) == len(eligible),
        "all_excluded_rows_remain_outside_train_validation": all(
            row["future_split"] == "EXCLUDED"
            for row in assigned_rows
            if row["eligibility_status"] != config["eligible_status"]
        ),
        "every_source_class_has_validation_support": all(
            distribution["VALIDATION"][source][label] >= 1
            for source in config["expected_sources"]
            for label in config["expected_labels"]
        ),
        "every_non_singleton_source_class_has_training_support": all(
            distribution["TRAIN"][source][label] >= 1
            for (source, label), metadata in assignment["stratum_metadata"].items()
            if metadata["eligible_groups"] >= 2
        ),
        "protected_groups_have_one_role": all(not values for values in conflicts.values()),
        "source_identity_retained": all(row[config["source_field"]] for row in eligible),
        "no_augmentation": all(
            row["augmentation_applied"].casefold() == "false" for row in assigned_rows
        ),
        "final_event_absent_from_input": input_audit["status"] == "PASS",
    }
    return {
        "phase": 5,
        "status": "COMPLETE" if all(checks.values()) else "BLOCKED",
        "split_id": config["split_id"],
        "protocol_id": config["protocol_id"],
        "master_manifest_id": config["master_manifest_id"],
        "seed": config["seed"],
        "train_fraction_target": config["train_fraction"],
        "validation_fraction_target": config["validation_fraction"],
        "rounding_rule": config["rounding_rule"],
        "claim_boundary": config["claim_boundary"],
        "input_manifest": str(input_manifest),
        "input_manifest_sha256": sha256_file(input_manifest),
        "input_final_event_audit": input_audit,
        "raw_row_count": len(assigned_rows),
        "eligible_row_count": len(eligible),
        "excluded_row_count": len(assigned_rows) - len(eligible),
        "train_row_count": len(train),
        "validation_row_count": len(validation),
        "train_fraction_actual": len(train) / len(eligible),
        "validation_fraction_actual": len(validation) / len(eligible),
        "split_group_count": len(assignment["groups"]),
        "singleton_validation_only_strata": singleton_strata,
        "distribution_by_role_source_label": distribution,
        "protected_group_role_conflicts": conflicts,
        "checks": checks,
    }


def write_csv(
    path: Path, rows: Sequence[dict[str, str]], fieldnames: Sequence[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    input_manifest = args.input_manifest or Path(config["input_manifest"])
    _require(input_manifest.is_file(), f"Master manifest not found: {input_manifest}")
    _require(
        sha256_file(input_manifest) == config["expected_input_sha256"],
        "Master-manifest SHA-256 differs from the completed phase-4 artifact",
    )

    _, seal_rules = load_seal(Path(config["final_event_seal"]))
    input_audit = audit_manifest(input_manifest, seal_rules)
    rows, input_fields = read_manifest(input_manifest)
    validate_manifest_rows(config, rows, input_fields)
    assigned, assignment = assign_split(config, rows)
    summary = summarize(config, assigned, assignment, input_manifest, input_audit)
    _require(summary["status"] == "COMPLETE", "Phase-5 split checks did not pass")

    output_fields = [*input_fields, *SPLIT_METADATA_FIELDS]
    train = [row for row in assigned if row["future_split"] == "TRAIN"]
    validation = [row for row in assigned if row["future_split"] == "VALIDATION"]
    split_manifest = args.output_dir / "split_manifest.csv"
    train_manifest = args.output_dir / "train_manifest.csv"
    validation_manifest = args.output_dir / "validation_manifest.csv"
    write_csv(split_manifest, assigned, output_fields)
    write_csv(train_manifest, train, output_fields)
    write_csv(validation_manifest, validation, output_fields)

    output_audits = [
        audit_manifest(path, seal_rules)
        for path in (split_manifest, train_manifest, validation_manifest)
    ]
    summary["output_final_event_audits"] = output_audits
    summary["output_manifests"] = {
        "split": {
            "path": str(split_manifest),
            "rows": len(assigned),
            "sha256": sha256_file(split_manifest),
        },
        "train": {
            "path": str(train_manifest),
            "rows": len(train),
            "sha256": sha256_file(train_manifest),
        },
        "validation": {
            "path": str(validation_manifest),
            "rows": len(validation),
            "sha256": sha256_file(validation_manifest),
        },
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
