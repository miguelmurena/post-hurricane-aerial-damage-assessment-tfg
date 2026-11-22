#!/usr/bin/env python3
"""Materialize the authorized +10 percent margin, 160px phase-11 dataset.

This wrapper deliberately reuses the already audited phase-10 rendering code
and the phase-11 combo builder.  It also freezes the validation target masks
with Pillow 9.0.1 so a second computer never has to reproduce legacy polygon
rasterization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from scripts import build_yolov8_uav_phase11_combo_dataset as combo
    from scripts import materialize_yolov8_uav_evaluation_targets as targets
except ImportError:  # Support ``python scripts/...py``.
    import build_yolov8_uav_phase11_combo_dataset as combo
    import materialize_yolov8_uav_evaluation_targets as targets


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_combo_m10_r160.json"
CANDIDATE_ID = "Y8-UAV-COMBO-M10-R160"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_candidate(path: Path, stage: str) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["candidate_id"] == CANDIDATE_ID, "This builder only serves M10-R160")
    require(config["phase"] == 11, "Unexpected phase")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["control"] == "Y8-UAV-R160", "The control must remain R160")
    authorization = config["authorization"]
    require(authorization["parallel_execution_authorized"] is True, "Parallel row not authorized")
    require(
        authorization["do_not_combine_with_margin_10_lifted"] is True,
        "The explicit lift for M10-R160 is missing",
    )
    require(authorization["added_to_frozen_matrix"] is True, "The row is not declared")
    variant = config["variant"]
    require(float(variant["context_margin_fraction"]) == 0.1, "Margin must be 10 percent")
    require(int(variant["input_size"]) == 160, "Input size must be 160")
    require(
        variant["geometry"] == "original_polygon_margin_fraction",
        "Unexpected geometry",
    )
    if stage == "build":
        require(config["dataset"]["materialized"] is False, "Dataset already materialized")
    if stage == "targets":
        require(config["dataset"]["materialized"] is True, "Materialize the dataset first")
    return config


def register_dataset(config_path: Path, config: dict[str, Any], summary: dict[str, Any]) -> None:
    combo.register_dataset(config_path, config, summary)


def materialize_targets(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    target_root = project_path(config["dataset"]["evaluation_target_root"])
    summary = targets.run(
        project_path(config["dataset"]["materialized_manifest"]),
        target_root,
        str(config["dataset"]["evaluation_target_pillow"]),
        int(config["dataset"]["expected_counts"]["validation"]),
        int(config["variant"]["input_size"]),
    )
    require(summary["status"] == "PASS", "Evaluation target materialization failed")
    require(summary["exact_manifest_pixel_counts"] is True, "Target pixels changed")
    config["dataset"]["expected_evaluation_target_sha256"] = summary[
        "combined_mask_sha256"
    ]
    config["status"] = "DATASET_AND_EVALUATION_TARGETS_MATERIALIZED_NEEDS_NO_TRAINING_AUDIT"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--stage", choices=("validate", "build", "targets"), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_candidate(args.config, args.stage)
    phase10 = combo.load_frozen_phase10(config)
    combo.CANDIDATE_ID = CANDIDATE_ID

    if args.stage == "validate":
        rows, _master_rows, _summary = combo.p10.validate_frozen_inputs(phase10)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "candidate_id": CANDIDATE_ID,
                    "frozen_rows_confirmed": len(rows),
                    "margin": 0.1,
                    "input_size": 160,
                    "rendering_environment": combo.rendering_environment(),
                    "dataset_written": False,
                    "next_gate": "RUN_THE_BUILD_STAGE",
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if args.stage == "build":
        require(args.data_root is not None, "--data-root is required for the build stage")
        summary = combo.materialize(config, phase10, args.data_root)
        summary["variant_name"] = "combo_m10_r160"
        combo.p10.write_json(project_path(config["dataset"]["dataset_summary"]), summary)
        register_dataset(args.config, config, summary)
        # Reload because registering the dataset writes its measured fingerprints.
        config = json.loads(args.config.read_text(encoding="utf-8"))
        target_summary = materialize_targets(args.config, config)
    else:
        summary = json.loads(
            project_path(config["dataset"]["dataset_summary"]).read_text(encoding="utf-8")
        )
        target_summary = materialize_targets(args.config, config)

    print("M10_R160_DATASET_HANDOFF_BEGIN")
    print(
        json.dumps(
            {
                "status": "PASS",
                "candidate_id": CANDIDATE_ID,
                "dataset_id": summary["dataset_id"],
                "counts": summary["counts"],
                "core_dataset_fingerprint_sha256": summary[
                    "core_dataset_fingerprint_sha256"
                ],
                "materialized_manifest_sha256": summary["materialized_manifest_sha256"],
                "evaluation_target_count": target_summary["mask_count"],
                "evaluation_target_sha256": target_summary["combined_mask_sha256"],
                "laura_references": summary["final_event_audit"]["sealed_references"],
                "visual_comparison": summary["visual_comparison"],
                "next_gate": "RUN_BOTH_NO_TRAINING_AUDITS",
            },
            indent=2,
            sort_keys=True,
        )
    )
    print("M10_R160_DATASET_HANDOFF_END")


if __name__ == "__main__":
    main()
