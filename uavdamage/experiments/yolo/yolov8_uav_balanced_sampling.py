#!/usr/bin/env python3
"""Deterministic class-and-source tempered sampling for the R160 UAV screen."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT

logger = get_logger(__name__)


PROFILE_FAMILY = "balanced_class_source_sampling_r160"
PROFILE_VERSION = "Y8-UAV-A06-BALANCED-R160-v1"
EXPECTED_CLASS_COUNTS = {
    "no damage": 1065,
    "minor damage": 676,
    "major damage": 322,
    "destroyed": 207,
}
EXPECTED_SOURCE_COUNTS = {
    "1001-Kennedy-Green-Mobile-Homes.geo.tif": 692,
    "1001-San-Carlos-Island.geo.tif": 404,
    "1002-Ft-Myers-Beach-TFD.geo.tif": 533,
    "20210902-LA-DIV-01.geo.tif": 239,
    "20230830-SteinhatcheeRiver.geo.tif": 402,
}


class BalancedSamplingError(RuntimeError):
    """Raised when the approved balanced-sampling definition changes."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BalancedSamplingError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed unless the user-approved A06 profile is exact."""

    frozen = dict(profile)
    require(frozen.get("variant_id") == "Y8-UAV-A06-BALANCED-R160", "A06 ID changed")
    require(frozen.get("protocol_version") == PROFILE_VERSION, "A06 protocol changed")
    require(frozen.get("family") == PROFILE_FAMILY, "A06 family changed")
    require(frozen.get("application_scope") == "train_only", "A06 must be TRAIN-only")
    require(frozen.get("train_only") is True, "A06 TRAIN-only flag changed")
    require(frozen.get("validation_augmentation") == "none", "A06 touched VALIDATION")
    require(frozen.get("weight_formula") == "1/sqrt(class_count*source_count)", "A06 formula changed")
    require(frozen.get("replacement") is True, "A06 must sample with replacement")
    require(int(frozen.get("samples_per_epoch", -1)) == 2270, "A06 epoch length changed")
    require(int(frozen.get("sampler_seed", -1)) == 17, "A06 sampler seed changed")
    require(int(frozen.get("scientific_seed", -1)) == 17, "A06 scientific seed changed")
    require(frozen.get("expected_class_counts") == EXPECTED_CLASS_COUNTS, "A06 class counts changed")
    require(frozen.get("expected_source_counts") == EXPECTED_SOURCE_COUNTS, "A06 source counts changed")
    manifest = project_path(str(frozen.get("materialized_manifest", "")))
    require(manifest.is_file(), f"A06 manifest is missing: {manifest}")
    return frozen


def sampling_records(
    profile: Mapping[str, Any], image_files: Sequence[str | Path] | None = None
) -> tuple[list[dict[str, str]], list[float]]:
    """Return TRAIN records and exact per-item weights in dataset order."""

    frozen = validate_profile(profile)
    rows = [
        row
        for row in read_csv(project_path(frozen["materialized_manifest"]))
        if row["future_split"] == "TRAIN"
    ]
    require(len(rows) == 2270, "A06 TRAIN population changed")
    by_id = {row["sample_id"]: row for row in rows}
    require(len(by_id) == len(rows), "A06 TRAIN sample IDs are not unique")
    class_counts = Counter(row["label"] for row in rows)
    source_counts = Counter(row["source_file"] for row in rows)
    require(dict(class_counts) == EXPECTED_CLASS_COUNTS, "A06 observed class counts changed")
    require(dict(source_counts) == EXPECTED_SOURCE_COUNTS, "A06 observed source counts changed")

    if image_files is None:
        ordered = sorted(rows, key=lambda row: row["sample_id"])
    else:
        sample_ids = [Path(path).stem for path in image_files]
        require(len(sample_ids) == len(rows), "A06 dataset image count changed")
        require(len(set(sample_ids)) == len(sample_ids), "A06 dataset images are not unique")
        require(set(sample_ids) == set(by_id), "A06 dataset images do not match TRAIN")
        ordered = [by_id[sample_id] for sample_id in sample_ids]

    weights = [
        1.0
        / math.sqrt(
            float(class_counts[row["label"]])
            * float(source_counts[row["source_file"]])
        )
        for row in ordered
    ]
    require(all(math.isfinite(value) and value > 0.0 for value in weights), "A06 produced an invalid weight")
    return ordered, weights


def expected_exposure(profile: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Calculate the analytical class and source exposure implied by A06."""

    rows, weights = sampling_records(profile)
    total = sum(weights)
    by_class: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    for row, weight in zip(rows, weights, strict=True):
        by_class[row["label"]] += weight
        by_source[row["source_file"]] += weight
    return {
        "class": {key: float(value / total) for key, value in sorted(by_class.items())},
        "source": {key: float(value / total) for key, value in sorted(by_source.items())},
    }


def realized_schedule(profile: Mapping[str, Any], epochs: int) -> dict[str, Any]:
    """Reproduce the exact torch sampler draws used by the scientific run."""

    frozen = validate_profile(profile)
    require(epochs > 0, "A06 audit needs at least one epoch")
    rows, weights = sampling_records(frozen)
    try:
        import torch
    except ImportError as error:  # pragma: no cover - exercised in the pinned YOLO environment.
        raise BalancedSamplingError("A06 schedule audit requires the pinned YOLO environment") from error

    generator = torch.Generator()
    generator.manual_seed(int(frozen["sampler_seed"]))
    class_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    unique_by_epoch: list[int] = []
    for _ in range(epochs):
        indices = torch.multinomial(
            torch.as_tensor(weights, dtype=torch.double),
            int(frozen["samples_per_epoch"]),
            replacement=True,
            generator=generator,
        ).tolist()
        unique_by_epoch.append(len(set(int(index) for index in indices)))
        for index in indices:
            row = rows[int(index)]
            class_counts[row["label"]] += 1
            source_counts[row["source_file"]] += 1
    total = epochs * int(frozen["samples_per_epoch"])
    return {
        "status": "PASS",
        "epochs": epochs,
        "samples_per_epoch": int(frozen["samples_per_epoch"]),
        "total_draws": total,
        "class_counts": dict(sorted(class_counts.items())),
        "class_proportions": {
            key: float(value / total) for key, value in sorted(class_counts.items())
        },
        "source_counts": dict(sorted(source_counts.items())),
        "source_proportions": {
            key: float(value / total) for key, value in sorted(source_counts.items())
        },
        "unique_samples_per_epoch_min": min(unique_by_epoch),
        "unique_samples_per_epoch_mean": sum(unique_by_epoch) / len(unique_by_epoch),
        "unique_samples_per_epoch_max": max(unique_by_epoch),
    }


def build_train_dataloader(
    trainer: Any,
    dataset_path: str,
    batch_size: int,
    rank: int,
) -> Any:
    """Build the pinned Ultralytics loader with the registered A06 sampler."""

    require(rank == -1, "A06 is approved only for the local single-process CPU run")
    profile = validate_profile(trainer.augmentation_profile)
    dataset = trainer.build_dataset(dataset_path, "train", batch_size)
    rows, weights = sampling_records(profile, dataset.im_files)
    require(len(rows) == len(dataset), "A06 dataset length changed")

    import torch
    from torch.utils.data import WeightedRandomSampler
    from ultralytics.data.build import InfiniteDataLoader, seed_worker

    generator = torch.Generator()
    generator.manual_seed(int(profile["sampler_seed"]))
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=int(profile["samples_per_epoch"]),
        replacement=True,
        generator=generator,
    )
    workers = int(trainer.args.workers)
    require(workers == 0, "A06 worker policy changed")
    return InfiniteDataLoader(
        dataset=dataset,
        batch_size=min(int(batch_size), len(dataset)),
        shuffle=False,
        num_workers=workers,
        sampler=sampler,
        prefetch_factor=None,
        pin_memory=False,
        collate_fn=getattr(dataset, "collate_fn", None),
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(6148914691236517205 - 1),
        drop_last=False,
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    payload = json.loads(args.profile.read_text(encoding="utf-8"))
    profile = payload.get("profile", payload)
    logger.info(json.dumps(realized_schedule(profile, args.epochs), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
