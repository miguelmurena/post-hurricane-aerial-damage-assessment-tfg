#!/usr/bin/env python3

"""Add approved development events to the UAV cross-event manifest.

The current Ian/Ida manifest already stores deterministic 96x96 exact and
perceptual hashes. This script renders only the explicitly approved additional
event, applies UAV-P01 alpha eligibility, recomputes duplicate groups across
the combined development pool, and writes metadata-only local artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import rasterio

try:
    from scripts import build_uav_cross_event_folds as cross_event
    from scripts import run_uav_p04_classifier_experiment as base
    from scripts import run_uav_p04_tiebreak_experiment as tiebreak
except ImportError:  # Support direct execution as ``python scripts/...py``.
    import build_uav_cross_event_folds as cross_event
    import run_uav_p04_classifier_experiment as base
    import run_uav_p04_tiebreak_experiment as tiebreak


EXPERIMENT_ID = "UAV-XE-01-MANIFEST-EXPANSION"
SOURCE_REVISION = "c3f5421e1167bb7e88a765e3afa38bebd9898479"
DEFAULT_EVENT = "Hurricane Idalia"
DEFAULT_OFFICIAL_SPLIT = "Test"
DEFAULT_ORTHOMOSAICS = (
    "20230830-SteinhatcheeRiver.geo.tif",
    "20230831-Jena-SteinhatcheeRiverSouth.geo.tif",
)
ALPHA_REJECTION_THRESHOLD = 0.50
SAMPLE_ID_NAMESPACE = "uav-sample-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Expand an existing UAV development manifest with one explicitly "
            "approved event and audit duplicates across the combined pool."
        )
    )
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--base-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--event", default=DEFAULT_EVENT)
    parser.add_argument("--official-split", default=DEFAULT_OFFICIAL_SPLIT)
    parser.add_argument(
        "--orthomosaic",
        action="append",
        dest="orthomosaics",
        help=(
            "Approved orthomosaic filename. Repeat for multiple sources. "
            "Defaults to the two Hurricane Idalia UAS sources."
        ),
    )
    parser.add_argument("--input-size", type=int, default=96)
    parser.add_argument("--phash-threshold", type=int, default=base.PHASH_THRESHOLD)
    parser.add_argument(
        "--phash-review",
        type=Path,
        help=(
            "Optional CSV of visually reviewed pHash candidates with columns "
            "sample_id_1, sample_id_2, and decision. Allowed decisions are "
            "confirmed_duplicate and not_duplicate."
        ),
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_sample_id(event: str, orthomosaic: str, annotation_id: str) -> str:
    """Return a source-scoped ID because CRASAR annotation IDs can repeat."""
    identity = json.dumps(
        [SAMPLE_ID_NAMESPACE, event, orthomosaic, annotation_id],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def source_paths(
    data_root: Path,
    official_split: str,
    orthomosaics: Iterable[str],
) -> dict[str, dict[str, Path]]:
    split_directory = official_split.casefold()
    return {
        orthomosaic: {
            "imagery": (
                data_root / split_directory / "imagery/UAS" / orthomosaic
            ),
            "annotation": (
                data_root
                / split_directory
                / "annotations/UAS/building_damage_assessment"
                / f"{orthomosaic}.json"
            ),
        }
        for orthomosaic in orthomosaics
    }


def validate_source_paths(paths: dict[str, dict[str, Path]]) -> None:
    missing = [
        str(path)
        for source in paths.values()
        for path in source.values()
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing approved source files: " + ", ".join(missing))


def load_event_samples(
    paths: dict[str, dict[str, Path]],
    event: str,
) -> tuple[
    list[base.Sample],
    dict[str, float],
    dict[str, dict[str, str]],
    list[dict[str, Any]],
]:
    eligible_samples: list[base.Sample] = []
    alpha_fractions: dict[str, float] = {}
    source_identifiers: dict[str, dict[str, str]] = {}
    rejected_rows: list[dict[str, Any]] = []

    for orthomosaic, source_paths_for_orthomosaic in sorted(paths.items()):
        records = tiebreak.load_json_records(
            source_paths_for_orthomosaic["annotation"]
        )
        with rasterio.open(source_paths_for_orthomosaic["imagery"]) as source:
            for record_index, record in enumerate(records):
                label = str(record.get("label", "")).strip()
                if label not in base.LABEL_TO_ID:
                    continue
                points = base.points_from_record(record)
                raw_bounds = tiebreak.bounds_from_points(points)
                clipped_bounds = base.Bounds(
                    max(0, raw_bounds.min_x),
                    max(0, raw_bounds.min_y),
                    min(source.width - 1, raw_bounds.max_x),
                    min(source.height - 1, raw_bounds.max_y),
                )
                if clipped_bounds.width < 1 or clipped_bounds.height < 1:
                    raise ValueError(
                        f"Annotation {record_index} is outside {orthomosaic}."
                    )
                sample = tiebreak.sample_from_record(
                    record,
                    record_index,
                    orthomosaic,
                    event,
                    "development_pool",
                    clipped_bounds,
                )
                annotation_id = sample.sample_id
                composite_sample_id = stable_sample_id(
                    event,
                    orthomosaic,
                    annotation_id,
                )
                if composite_sample_id in source_identifiers:
                    raise ValueError(
                        "Duplicate annotation ID within the same event and "
                        f"orthomosaic: {annotation_id}."
                    )
                sample = replace(sample, sample_id=composite_sample_id)
                source_identifiers[sample.sample_id] = {
                    "annotation_id": annotation_id,
                    "view_id": str(record.get("view_id", "")),
                }
                alpha_fraction = base.polygon_invalid_fraction(sample, source)
                alpha_fractions[sample.sample_id] = alpha_fraction
                if alpha_fraction > ALPHA_REJECTION_THRESHOLD:
                    rejected_rows.append(
                        {
                            "sample_id": sample.sample_id,
                            "building_id": sample.building_id,
                            "event": event,
                            "orthomosaic": orthomosaic,
                            "label": label,
                            "polygon_alpha_invalid_fraction": alpha_fraction,
                            "reason": "polygon_alpha_invalid_fraction_gt_0p50",
                        }
                    )
                    continue
                eligible_samples.append(sample)

    return (
        sorted(eligible_samples, key=lambda sample: sample.sample_id),
        alpha_fractions,
        source_identifiers,
        rejected_rows,
    )


def render_signatures(
    samples: Sequence[base.Sample],
    paths: dict[str, dict[str, Path]],
    input_size: int,
) -> dict[str, dict[str, str]]:
    if input_size < 1:
        raise ValueError("input_size must be positive.")
    sources = {
        orthomosaic: rasterio.open(source["imagery"])
        for orthomosaic, source in paths.items()
    }
    signatures: dict[str, dict[str, str]] = {}
    variant = base.margin_variant(0.0)
    try:
        for index, sample in enumerate(samples, start=1):
            image = base.render_model_input(
                sample,
                variant,
                sources[sample.orthomosaic],
                input_size,
            )
            signatures[sample.sample_id] = {
                "exact_hash_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "phash64": base.compute_phash_array(image),
            }
            if index % 100 == 0 or index == len(samples):
                print(f"Idalia signatures: {index}/{len(samples)}", flush=True)
    finally:
        for source in sources.values():
            source.close()
    return signatures


def new_manifest_rows(
    samples: Sequence[base.Sample],
    alpha_fractions: dict[str, float],
    source_identifiers: dict[str, dict[str, str]],
    signatures: dict[str, dict[str, str]],
    official_split: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample in samples:
        rows.append(
            {
                "sample_id": sample.sample_id,
                "sample_id_scheme": SAMPLE_ID_NAMESPACE,
                **source_identifiers[sample.sample_id],
                "building_id": sample.building_id,
                "record_index": sample.record_index,
                "role": "development_pool",
                "historical_role": "approved_additional_event",
                "official_source_split": official_split,
                "event": sample.event,
                "orthomosaic": sample.orthomosaic,
                "label": sample.label,
                "class_id": sample.class_id,
                "in_fixed_train_30pct": False,
                "in_fixed_evaluation_30pct": False,
                "polygon_min_x": sample.base_bounds.min_x,
                "polygon_min_y": sample.base_bounds.min_y,
                "polygon_max_x": sample.base_bounds.max_x,
                "polygon_max_y": sample.base_bounds.max_y,
                "orthomosaic_group": f"orthomosaic::{sample.orthomosaic}",
                "flight_group": f"orthomosaic_surrogate::{sample.orthomosaic}",
                "sequence_group": f"orthomosaic_surrogate::{sample.orthomosaic}",
                "exact_duplicate_group": "",
                "perceptual_duplicate_group": "",
                **signatures[sample.sample_id],
                "polygon_alpha_invalid_fraction": alpha_fractions[sample.sample_id],
                "selection_rank_within_orthomosaic_class": "",
                "eligible_count_within_orthomosaic_class": "",
                "selected_count_within_orthomosaic_class": "",
                "development_event_override": True,
            }
        )
    return rows


def normalize_base_rows(rows: Iterable[dict[str, str]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    required = {
        "sample_id",
        "building_id",
        "event",
        "orthomosaic",
        "label",
        "class_id",
        "exact_hash_sha256",
        "phash64",
    }
    for row_number, source_row in enumerate(rows, start=2):
        missing = sorted(field for field in required if not source_row.get(field))
        if missing:
            raise ValueError(
                f"Base manifest row {row_number} is missing {', '.join(missing)}."
            )
        row: dict[str, Any] = dict(source_row)
        row["sample_id_scheme"] = row.get(
            "sample_id_scheme", "legacy_annotation_id"
        )
        row["annotation_id"] = row.get("annotation_id", row["sample_id"])
        row["view_id"] = row.get("view_id", "")
        row["historical_role"] = row.get("role", "")
        row["role"] = "development_pool"
        row["development_event_override"] = False
        normalized.append(row)
    return normalized


def pair_key(left_id: str, right_id: str) -> tuple[str, str]:
    return tuple(sorted((left_id, right_id)))


def read_phash_reviews(path: Path | None) -> dict[tuple[str, str], str]:
    if path is None:
        return {}
    rows = read_csv(path)
    allowed_decisions = {"confirmed_duplicate", "not_duplicate"}
    reviews: dict[tuple[str, str], str] = {}
    for row_number, row in enumerate(rows, start=2):
        left_id = str(row.get("sample_id_1", "")).strip()
        right_id = str(row.get("sample_id_2", "")).strip()
        decision = str(row.get("decision", "")).strip()
        if not left_id or not right_id or left_id == right_id:
            raise ValueError(f"Invalid pHash review pair on row {row_number}.")
        if decision not in allowed_decisions:
            raise ValueError(
                f"Invalid pHash review decision on row {row_number}: {decision}."
            )
        key = pair_key(left_id, right_id)
        if key in reviews:
            raise ValueError(f"Duplicate pHash review pair on row {row_number}.")
        reviews[key] = decision
    return reviews


def assign_duplicate_groups(
    rows: Sequence[dict[str, Any]],
    phash_threshold: int,
    perceptual_reviews: dict[tuple[str, str], str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if phash_threshold < 0:
        raise ValueError("phash_threshold must be non-negative.")
    sample_ids = [str(row["sample_id"]) for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate sample IDs occur in the combined manifest.")

    union_find = tiebreak.UnionFind(sample_ids)
    duplicate_pairs: list[dict[str, Any]] = []
    reviews = dict(perceptual_reviews or {})
    used_review_keys: set[tuple[str, str]] = set()
    rows_by_id = {str(row["sample_id"]): row for row in rows}
    for left_index, left_id in enumerate(sample_ids):
        left = rows_by_id[left_id]
        for right_id in sample_ids[left_index + 1 :]:
            right = rows_by_id[right_id]
            exact = left["exact_hash_sha256"] == right["exact_hash_sha256"]
            distance = base.hamming_distance(left["phash64"], right["phash64"])
            perceptual = distance <= phash_threshold
            if not (exact or perceptual):
                continue
            key = pair_key(left_id, right_id)
            review_decision = reviews.get(key, "unreviewed")
            if exact and review_decision == "not_duplicate":
                raise ValueError(
                    "An exact pixel duplicate cannot be reviewed as not_duplicate: "
                    f"{left_id}, {right_id}."
                )
            if key in reviews:
                used_review_keys.add(key)
            confirmed_perceptual_duplicate = bool(
                exact or review_decision == "confirmed_duplicate"
            )
            if confirmed_perceptual_duplicate:
                union_find.union(left_id, right_id)
            duplicate_pairs.append(
                {
                    "sample_id_1": left_id,
                    "event_1": left["event"],
                    "orthomosaic_1": left["orthomosaic"],
                    "sample_id_2": right_id,
                    "event_2": right["event"],
                    "orthomosaic_2": right["orthomosaic"],
                    "exact_duplicate": exact,
                    "phash_distance": distance,
                    "perceptual_candidate": perceptual,
                    "perceptual_review_decision": (
                        "not_required_exact" if exact else review_decision
                    ),
                    "confirmed_perceptual_duplicate": (
                        confirmed_perceptual_duplicate
                    ),
                    "cross_event": left["event"] != right["event"],
                }
            )

    unused_review_keys = sorted(set(reviews).difference(used_review_keys))
    if unused_review_keys:
        raise ValueError(
            "pHash review contains pairs that are not current candidates: "
            + ", ".join(f"{left}/{right}" for left, right in unused_review_keys)
        )

    exact_groups = tiebreak.assign_groups(
        {
            sample_id: str(rows_by_id[sample_id]["exact_hash_sha256"])
            for sample_id in sample_ids
        },
        "exact_group",
    )
    perceptual_groups = tiebreak.assign_groups(
        {sample_id: union_find.find(sample_id) for sample_id in sample_ids},
        "phash_group",
    )
    updated_rows: list[dict[str, Any]] = []
    for source_row in rows:
        row = dict(source_row)
        sample_id = str(row["sample_id"])
        row["exact_duplicate_group"] = exact_groups[sample_id]
        row["perceptual_duplicate_group"] = perceptual_groups[sample_id]
        updated_rows.append(row)
    return updated_rows, duplicate_pairs


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def source_fingerprints(
    paths: dict[str, dict[str, Path]],
) -> dict[str, dict[str, Any]]:
    return {
        orthomosaic: {
            kind: {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for kind, path in source.items()
        }
        for orthomosaic, source in sorted(paths.items())
    }


def main() -> None:
    args = parse_args()
    orthomosaics = tuple(args.orthomosaics or DEFAULT_ORTHOMOSAICS)
    paths = source_paths(
        args.data_root,
        args.official_split,
        orthomosaics,
    )
    validate_source_paths(paths)
    base_rows = normalize_base_rows(read_csv(args.base_manifest))
    (
        samples,
        alpha_fractions,
        source_identifiers,
        rejected_rows,
    ) = load_event_samples(paths, args.event)
    signatures = render_signatures(samples, paths, args.input_size)
    added_rows = new_manifest_rows(
        samples,
        alpha_fractions,
        source_identifiers,
        signatures,
        args.official_split,
    )
    perceptual_reviews = read_phash_reviews(args.phash_review)
    combined_rows, duplicate_pairs = assign_duplicate_groups(
        [*base_rows, *added_rows],
        args.phash_threshold,
        perceptual_reviews,
    )

    report = cross_event.audit_manifest(
        combined_rows,
        reserved_final_event=None,
        minimum_development_events=3,
        minimum_evaluation_samples_per_class=20,
        development_event_overrides=[args.event],
    )
    unreviewed_cross_event_candidates = [
        row
        for row in duplicate_pairs
        if row["cross_event"]
        and row["perceptual_candidate"]
        and not row["exact_duplicate"]
        and row["perceptual_review_decision"] == "unreviewed"
    ]
    report["checks"]["cross_event_phash_candidates_reviewed"] = not (
        unreviewed_cross_event_candidates
    )
    report["unreviewed_cross_event_phash_candidate_count"] = len(
        unreviewed_cross_event_candidates
    )
    if unreviewed_cross_event_candidates:
        report["blocking_reasons"].append(
            "At least one cross-event pHash candidate lacks visual review."
        )
        report["status"] = "BLOCKED"
        report["selection_ready"] = False
        report["allowed_use"] = "diagnostic_only"

    cross_event_candidates = [
        row for row in duplicate_pairs if row["cross_event"]
    ]
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "source_revision": SOURCE_REVISION,
        "added_sample_id_scheme": SAMPLE_ID_NAMESPACE,
        "base_manifest": str(args.base_manifest),
        "event_added": args.event,
        "official_source_split": args.official_split,
        "approved_orthomosaics": list(orthomosaics),
        "input_size": args.input_size,
        "phash_threshold": args.phash_threshold,
        "phash_review": str(args.phash_review) if args.phash_review else None,
        "phash_review_sha256": (
            sha256_file(args.phash_review) if args.phash_review else None
        ),
        "alpha_rejection_threshold": ALPHA_REJECTION_THRESHOLD,
        "base_sample_count": len(base_rows),
        "eligible_added_sample_count": len(added_rows),
        "rejected_added_sample_count": len(rejected_rows),
        "combined_sample_count": len(combined_rows),
        "added_class_counts": dict(
            sorted(Counter(row["label"] for row in added_rows).items())
        ),
        "duplicate_candidate_pair_count": len(duplicate_pairs),
        "cross_event_duplicate_candidate_count": len(cross_event_candidates),
        "unreviewed_cross_event_candidate_count": len(
            unreviewed_cross_event_candidates
        ),
        "confirmed_cross_event_duplicate_count": sum(
            bool(row["confirmed_perceptual_duplicate"])
            for row in cross_event_candidates
        ),
        "visually_rejected_cross_event_candidate_count": sum(
            row["perceptual_review_decision"] == "not_duplicate"
            for row in cross_event_candidates
        ),
        "cross_event_audit_status": report["status"],
        "cross_event_readiness_reasons": report["readiness_reasons"],
        "source_fingerprints": source_fingerprints(paths),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "expanded_development_manifest.csv", combined_rows)
    write_csv(args.output_dir / "duplicate_audit_pairs.csv", duplicate_pairs)
    write_csv(args.output_dir / "alpha_rejected_rows.csv", rejected_rows)
    (args.output_dir / "cross_event_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"Base samples: {len(base_rows)}")
    print(f"Eligible {args.event} samples: {len(added_rows)}")
    print(f"Alpha-rejected {args.event} samples: {len(rejected_rows)}")
    print(f"Combined development samples: {len(combined_rows)}")
    print(f"Cross-event audit status: {report['status']}")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
