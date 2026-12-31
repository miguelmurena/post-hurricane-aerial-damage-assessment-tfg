#!/usr/bin/env python3
"""Materialize exact phase-7 YOLO target masks with its pinned Pillow rasterizer."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version

from uavdamage._logging import get_logger

logger = get_logger(__name__)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_polygon(path: Path, input_size: int) -> tuple[int, np.ndarray]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    require(len(lines) == 1, f"Expected one instance label: {path}")
    tokens = lines[0].split()
    require(len(tokens) >= 7 and len(tokens) % 2 == 1, f"Malformed YOLO polygon: {path}")
    class_id = int(tokens[0])
    values = [float(value) for value in tokens[1:]]
    points = [
        (values[index] * input_size, values[index + 1] * input_size)
        for index in range(0, len(values), 2)
    ]
    image = Image.new("L", (input_size, input_size), 0)
    ImageDraw.Draw(image).polygon(points, fill=255)
    return class_id, np.asarray(image, dtype=np.uint8)


def run(
    manifest_path: Path,
    output_dir: Path,
    required_pillow_version: str,
    expected_count: int,
    input_size: int,
) -> dict:
    require(
        pillow_version == required_pillow_version,
        f"Expected Pillow {required_pillow_version}, found {pillow_version}",
    )
    require(not output_dir.exists(), f"Refusing to overwrite target directory: {output_dir}")
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["future_split"] == "VALIDATION"]
    rows.sort(key=lambda row: row["sample_id"])
    require(len(rows) == expected_count, f"Expected {expected_count} validation rows, found {len(rows)}")
    temporary = output_dir.with_name(output_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    manifest_root = manifest_path.parent
    records = []
    for row in rows:
        class_id, mask = parse_polygon(manifest_root / row["label_path"], input_size)
        require(class_id == int(row["class_id"]), "Manifest and label class differ")
        pixel_count = int((mask > 0).sum())
        require(
            pixel_count == int(row["polygon_mask_pixel_count"]),
            f"Phase-7 target pixel count changed for {row['sample_id']}: {pixel_count} versus "
            f"{row['polygon_mask_pixel_count']}",
        )
        path = temporary / f"{row['sample_id']}.png"
        Image.fromarray(mask, mode="L").save(path, optimize=False)
        records.append(
            {
                "sample_id": row["sample_id"],
                "class_id": class_id,
                "pixel_count": pixel_count,
                "mask_sha256": sha256_file(path),
            }
        )
    combined = hashlib.sha256()
    for record in records:
        combined.update(record["sample_id"].encode("ascii"))
        combined.update(record["mask_sha256"].encode("ascii"))
    summary = {
        "status": "PASS",
        "method": "Pillow ImageDraw polygon, matching phase 7",
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "pillow": pillow_version,
        "input_size": input_size,
        "mask_count": len(records),
        "exact_manifest_pixel_counts": True,
        "combined_mask_sha256": combined.hexdigest(),
        "records": records,
    }
    (temporary / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(output_dir)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--required-pillow-version", required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--input-size", type=int, default=96)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run(
        args.manifest,
        args.output_dir,
        args.required_pillow_version,
        args.expected_count,
        args.input_size,
    )
    logger.info(json.dumps({"status": summary["status"], "mask_count": summary["mask_count"]}))


if __name__ == "__main__":
    main()
