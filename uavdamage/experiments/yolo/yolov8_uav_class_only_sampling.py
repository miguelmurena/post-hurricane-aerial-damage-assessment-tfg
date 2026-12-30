#!/usr/bin/env python3
"""Deterministic class-only tempered sampling for strict orthomosaic folds."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT

logger = get_logger(__name__)


PROFILE_FAMILY = "class_only_tempered_sampling_orthomosaic_looo"
PROFILE_VERSION = "Y8-UAV-ORTHO-CLASS-RESAMPLE-v1"
CLASS_NAMES = ("no damage", "minor damage", "major damage", "destroyed")


class ClassOnlySamplingError(RuntimeError):
    """Raised when the registered class-only sampling design changes."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ClassOnlySamplingError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed unless the approved class-only profile is exact."""

    frozen = dict(profile)
    require(frozen.get("protocol_version") == PROFILE_VERSION, "Sampling protocol changed")
    require(frozen.get("family") == PROFILE_FAMILY, "Sampling family changed")
    require(frozen.get("application_scope") == "train_only", "Sampling must be TRAIN-only")
    require(frozen.get("train_only") is True, "TRAIN-only flag changed")
    require(frozen.get("validation_augmentation") == "none", "VALIDATION was altered")
    require(
        frozen.get("weight_formula") == "1/sqrt(training_fold_class_count)",
        "Sampling formula changed",
    )
    require(frozen.get("replacement") is True, "Sampling must use replacement")
    require(int(frozen.get("sampler_seed", -1)) == 17, "Sampler seed changed")
    require(int(frozen.get("scientific_seed", -1)) == 17, "Scientific seed changed")
    require(frozen.get("held_out_source"), "Held-out source is missing")
    expected_counts = frozen.get("expected_class_counts")
    require(isinstance(expected_counts, dict), "Expected class counts are missing")
    require(set(expected_counts) == set(CLASS_NAMES), "Expected classes changed")
    require(all(int(value) > 0 for value in expected_counts.values()), "A TRAIN class is empty")
    expected_rows = sum(int(value) for value in expected_counts.values())
    require(int(frozen.get("samples_per_epoch", -1)) == expected_rows, "Epoch length changed")
    manifest = project_path(str(frozen.get("materialized_manifest", "")))
    require(manifest.is_file(), f"Sampling manifest is missing: {manifest}")
    require(
        sha256_file(manifest) == frozen.get("materialized_manifest_sha256"),
        "Sampling manifest changed",
    )
    return frozen


def sampling_records(
    profile: Mapping[str, Any], image_files: Sequence[str | Path] | None = None
) -> tuple[list[dict[str, str]], list[float]]:
    """Return TRAIN rows and class-only weights in exact dataset order."""

    frozen = validate_profile(profile)
    rows = [
        row
        for row in read_csv(project_path(frozen["materialized_manifest"]))
        if row["future_split"] == "TRAIN"
    ]
    expected_rows = int(frozen["samples_per_epoch"])
    require(len(rows) == expected_rows, "TRAIN population changed")
    require(
        all(row["source_file"] != frozen["held_out_source"] for row in rows),
        "Held-out orthomosaic entered TRAIN",
    )
    by_id = {row["sample_id"]: row for row in rows}
    require(len(by_id) == len(rows), "TRAIN sample IDs are not unique")
    class_counts = Counter(row["label"] for row in rows)
    expected_counts = {
        key: int(value) for key, value in frozen["expected_class_counts"].items()
    }
    require(dict(class_counts) == expected_counts, "Observed TRAIN class counts changed")

    if image_files is None:
        ordered = sorted(rows, key=lambda row: row["sample_id"])
    else:
        sample_ids = [Path(path).stem for path in image_files]
        require(len(sample_ids) == len(rows), "Dataset image count changed")
        require(len(set(sample_ids)) == len(sample_ids), "Dataset images are not unique")
        require(set(sample_ids) == set(by_id), "Dataset images do not match TRAIN")
        ordered = [by_id[sample_id] for sample_id in sample_ids]

    weights = [1.0 / math.sqrt(float(class_counts[row["label"]])) for row in ordered]
    require(
        all(math.isfinite(value) and value > 0.0 for value in weights),
        "Sampling produced an invalid weight",
    )
    return ordered, weights


def expected_exposure(profile: Mapping[str, Any]) -> dict[str, float]:
    """Return the analytical class exposure implied by the registered weights."""

    rows, weights = sampling_records(profile)
    total = sum(weights)
    exposure: Counter[str] = Counter()
    for row, weight in zip(rows, weights, strict=True):
        exposure[row["label"]] += weight
    return {key: float(exposure[key] / total) for key in CLASS_NAMES}


def realized_schedule(profile: Mapping[str, Any], epochs: int) -> dict[str, Any]:
    """Reproduce the exact sampler draws used across the scientific run."""

    frozen = validate_profile(profile)
    require(epochs > 0, "Schedule audit needs at least one epoch")
    rows, weights = sampling_records(frozen)
    try:
        import torch
    except ImportError as error:  # pragma: no cover - pinned training environment.
        raise ClassOnlySamplingError("Schedule audit requires torch") from error

    generator = torch.Generator()
    generator.manual_seed(int(frozen["sampler_seed"]))
    class_counts: Counter[str] = Counter()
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
            class_counts[rows[int(index)]["label"]] += 1
    total = epochs * int(frozen["samples_per_epoch"])
    return {
        "status": "PASS",
        "epochs": epochs,
        "samples_per_epoch": int(frozen["samples_per_epoch"]),
        "total_draws": total,
        "class_counts": {key: class_counts[key] for key in CLASS_NAMES},
        "class_proportions": {
            key: float(class_counts[key] / total) for key in CLASS_NAMES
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
    """Build the pinned Ultralytics loader with class-only replacement sampling."""

    require(rank == -1, "Sampling is registered only for local single-process CPU")
    profile = validate_profile(trainer.augmentation_profile)
    dataset = trainer.build_dataset(dataset_path, "train", batch_size)
    rows, weights = sampling_records(profile, dataset.im_files)
    require(len(rows) == len(dataset), "Dataset length changed")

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
    require(workers == 0, "Worker policy changed")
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
