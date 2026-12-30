#!/usr/bin/env python3
"""Create the small return archive needed to review the M2 experiment."""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT

logger = get_logger(__name__)


CANDIDATE_ID = "Y8-UAV-COMBO-M10-R160"


def add_file(archive: zipfile.ZipFile, path: Path) -> None:
    if path.is_file():
        archive.write(path, path.relative_to(ROOT))


def add_tree(archive: zipfile.ZipFile, root: Path, allowed_suffixes: set[str]) -> None:
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in allowed_suffixes:
            add_file(archive, path)


def collect(output: Path) -> dict:
    output = output.resolve()
    temporary = output.with_suffix(output.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in (
            "configs/yolov8_uav_phase11_p06_combo_m10_r160.json",
            "requirements-yolov8-lock.txt",
            "M10_R160_TERMINAL_LOG.txt",
            "M10_R160_ENVIRONMENT.txt",
            "TRANSFER_ARCHIVE_SHA256.txt",
        ):
            add_file(archive, ROOT / relative)
        add_tree(
            archive,
            ROOT / f"reports/yolov8_uav/{CANDIDATE_ID}",
            {".json", ".csv", ".txt", ".png"},
        )
        add_tree(
            archive,
            ROOT / "outputs/local_context/yolov8_uav_phase11_p06_combo_m10_r160/timing/repeat_01",
            {".json", ".csv", ".yaml", ".txt"},
        )
        add_tree(
            archive,
            ROOT / f"outputs/yolov8_uav/{CANDIDATE_ID}",
            {".json", ".csv", ".yaml", ".txt", ".png"},
        )
    os.replace(temporary, output)
    config = json.loads(
        (ROOT / "configs/yolov8_uav_phase11_p06_combo_m10_r160.json").read_text(
            encoding="utf-8"
        )
    )
    return {
        "status": "PASS",
        "archive": str(output),
        "archive_bytes": output.stat().st_size,
        "candidate_status": config["status"],
        "completed_scientific_seeds": config["completed_scientific_seeds"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "M10_R160_RESULTS_RETURN.zip",
    )
    return parser.parse_args()


def main() -> None:
    result = collect(parse_args().output)
    logger.info("M10_R160_RETURN_PACKAGE_BEGIN")
    logger.info(json.dumps(result, indent=2, sort_keys=True))
    logger.info("M10_R160_RETURN_PACKAGE_END")


if __name__ == "__main__":
    main()
