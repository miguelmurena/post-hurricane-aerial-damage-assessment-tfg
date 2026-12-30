#!/usr/bin/env python3
"""Build the self-contained M2 transfer archive for M10-R160."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT

logger = get_logger(__name__)


CANDIDATE_ID = "Y8-UAV-COMBO-M10-R160"
TRANSFER_ROOT = (
    ROOT / "outputs/local_context/yolov8_uav_phase11_p06_combo_m10_r160_m2_transfer"
)
PACKAGE_NAME = "Y8-UAV-COMBO-M10-R160-M2"


FILES = (
    "requirements-yolov8-lock.txt",
    "docs/yolov8_uav_m10_r160_m2_runbook.md",
    "configs/yolov8_uav_phase9_baseline.json",
    "configs/yolov8_uav_phase11_p06_combo_m10_r160.json",
    "configs/yolov8_uav_final_event_seal.json",
    "scripts/audit_yolov8_uav_phase11_p06_combo_m10_r160.py",
    "scripts/collect_yolov8_uav_m10_r160_m2_results.py",
    "scripts/run_yolov8_uav_m10_r160_m2.sh",
    "scripts/run_yolov8_uav_phase11_p06_combo_m10_r160_scientific.py",
    "scripts/run_yolov8_uav_phase11_p06_combo_m10_r160_timing.py",
    "scripts/_compat.py",
    "uavdamage/__init__.py",
    "uavdamage/_paths.py",
    "uavdamage/_platform.py",
    "uavdamage/_logging.py",
    "uavdamage/_compat.py",
    "uavdamage/experiments/__init__.py",
    "uavdamage/experiments/yolo/__init__.py",
    "uavdamage/experiments/yolo/phase11/__init__.py",
    "uavdamage/experiments/yolo/phase11/audit_yolov8_uav_phase11_p06_combo_m10_r160.py",
    "uavdamage/experiments/yolo/phase11/run_yolov8_uav_phase11_p06_combo_m10_r160_scientific.py",
    "uavdamage/experiments/yolo/phase11/run_yolov8_uav_phase11_p06_combo_m10_r160_timing.py",
    "uavdamage/experiments/yolo/run_yolov8_uav_phase9_baseline.py",
    "uavdamage/reporting/__init__.py",
    "uavdamage/reporting/collect_yolov8_uav_m10_r160_m2_results.py",
    "uavdamage/reporting/yolov8_uav_phase9_metrics.py",
    "uavdamage/validity/__init__.py",
    "uavdamage/validity/validate_yolov8_uav_final_event_seal.py",
    "uavdamage/validity/yolov8_uav_validity.py",
    "outputs/local_context/yolov8_uav_phase7_dataset/summary.json",
    "outputs/local_context/yolov8_uav_phase10/resolution_160/summary.json",
    "outputs/local_context/yolov8_uav_phase10/resolution_160/materialized_manifest.csv",
    "outputs/local_context/yolov8_uav_phase8_smoke/weights/yolov8n-seg.pt",
    "reports/yolov8_uav/Y8-UAV-COMBO-M10-R160/no_training_audit.json",
    "reports/yolov8_uav/Y8-UAV-COMBO-M10-R160/no_training_loader_audit.json",
)

TREES = (
    "outputs/local_context/yolov8_uav_phase11_p06_combo_m10_r160",
    "reports/yolov8_uav/Y8-UAV-B00",
    "reports/yolov8_uav/Y8-UAV-M10",
    "reports/yolov8_uav/Y8-UAV-R160",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_file(relative: str, destination: Path) -> None:
    source = ROOT / relative
    require(source.is_file(), f"Missing required transfer file: {source}")
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def write_content_manifest(package: Path) -> None:
    rows = []
    for path in sorted(package.rglob("*")):
        if path.is_file() and path.name != "TRANSFER_CONTENT_MANIFEST.sha256":
            rows.append(f"{sha256_file(path)}  {path.relative_to(package)}")
    (package / "TRANSFER_CONTENT_MANIFEST.sha256").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )


def main() -> None:
    config = json.loads(
        (ROOT / "configs/yolov8_uav_phase11_p06_combo_m10_r160.json").read_text(
            encoding="utf-8"
        )
    )
    require(config["candidate_id"] == CANDIDATE_ID, "Candidate config changed")
    require(config["dataset"]["materialized"] is True, "Dataset not materialized")
    require(
        config["no_training_result"]["status"]
        == "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        "Both no-training audits must pass before packaging",
    )
    require(config["timing_epoch_completed"] is False, "Timing already ran on this copy")

    TRANSFER_ROOT.mkdir(parents=True, exist_ok=True)
    package = TRANSFER_ROOT / PACKAGE_NAME
    temporary = TRANSFER_ROOT / f"{PACKAGE_NAME}.tmp"
    archive = TRANSFER_ROOT / f"{PACKAGE_NAME}.zip"
    require(not package.exists(), f"Refusing to overwrite package directory: {package}")
    require(not temporary.exists(), f"Temporary package exists: {temporary}")
    require(not archive.exists(), f"Refusing to overwrite transfer archive: {archive}")
    temporary.mkdir(parents=True)

    try:
        for relative in FILES:
            copy_file(relative, temporary)
        for relative in TREES:
            source = ROOT / relative
            require(source.is_dir(), f"Missing required transfer directory: {source}")
            shutil.copytree(source, temporary / relative)
        runtime_yaml = temporary / config["dataset"]["output_root"] / "dataset/dataset.runtime.yaml"
        if runtime_yaml.exists():
            runtime_yaml.unlink()
        write_content_manifest(temporary)
        os.replace(temporary, package)
        temporary_archive = archive.with_suffix(".zip.tmp")
        with zipfile.ZipFile(temporary_archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            for path in sorted(package.rglob("*")):
                if path.is_file():
                    zipped.write(path, Path(PACKAGE_NAME) / path.relative_to(package))
        os.replace(temporary_archive, archive)
        archive_sha = sha256_file(archive)
        checksum = archive.with_suffix(".zip.sha256")
        checksum.write_text(f"{archive_sha}  {archive.name}\n", encoding="utf-8")
        logger.info(
            json.dumps(
                {
                    "status": "PASS",
                    "package_directory": str(package),
                    "archive": str(archive),
                    "archive_bytes": archive.stat().st_size,
                    "archive_sha256": archive_sha,
                    "checksum_file": str(checksum),
                    "content_files": sum(path.is_file() for path in package.rglob("*")),
                },
                indent=2,
                sort_keys=True,
            )
        )
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


if __name__ == "__main__":
    main()
