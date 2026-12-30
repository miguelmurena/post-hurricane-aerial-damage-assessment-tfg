from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from uavdamage.data.build_and_audit_yolov8_uav_orthomosaic_looo import (
    build_and_audit,
)


LABELS = {
    "no damage": "0",
    "minor damage": "1",
    "major damage": "2",
    "destroyed": "3",
}
ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample_rows() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    r160_rows: list[dict[str, str]] = []
    master_rows: list[dict[str, str]] = []
    for source_number in range(1, 6):
        source = f"source_{source_number}.geo.tif"
        for label_number, (label, class_id) in enumerate(LABELS.items()):
            for repetition in range(2):
                index = source_number * 100 + label_number * 10 + repetition
                sample_id = f"sample_{index}"
                building_id = f"building_{index}"
                building_group = f"building_group_{index}"
                r160_rows.append(
                    {
                        "sample_id": sample_id,
                        "future_split": "TRAIN"
                        if repetition == 0
                        else "VALIDATION",
                        "dataset_role": "train" if repetition == 0 else "val",
                        "source_file": source,
                        "event": f"Hurricane {source_number}",
                        "label": label,
                        "class_id": class_id,
                        "building_id": building_id,
                        "building_group_id": building_group,
                        "split_group_id": f"split_{index}",
                        "image_path": f"images/{sample_id}.png",
                        "label_path": f"labels/{sample_id}.txt",
                        "validity_path": f"validity/{sample_id}.png",
                        "image_file_sha256": f"image_hash_{index}",
                        "label_sha256": f"label_hash_{index}",
                        "validity_sha256": f"validity_hash_{index}",
                        "width": "160",
                        "height": "160",
                        "augmentation_applied": "False",
                        "dark_rgb_validity_used": "False",
                        "global_auto_contrast_applied": "False",
                        "median_3x3_applied": "False",
                        "variant_id": "Y8-UAV-R160",
                        "geometry_variant": "original_polygon_0pct",
                        "context_margin_fraction": "0.0",
                        "oracle_treatment_applied": "False",
                    }
                )
                master_rows.append(
                    {
                        "sample_id": sample_id,
                        "source_file": source,
                        "event": f"Hurricane {source_number}",
                        "label": label,
                        "class_id": class_id,
                        "building_id": building_id,
                        "building_group_id": building_group,
                        "orthomosaic_group": f"orthomosaic::{source}",
                        "flight_group": f"flight::{source}",
                        "sequence_group": f"sequence::{source}",
                        "exact_duplicate_group": f"exact::{index}",
                        "perceptual_duplicate_group": f"phash::{index}",
                        "eligibility_status": "ELIGIBLE",
                        "publisher_partition": "Train",
                        "project_development_override": "False",
                    }
                )
    return r160_rows, master_rows


def make_fixture(root: Path) -> Path:
    r160_rows, master_rows = sample_rows()
    input_path = root / "r160.csv"
    master_path = root / "master.csv"
    seal_path = root / "seal.json"
    config_path = root / "config.json"
    write_csv(input_path, r160_rows)
    write_csv(master_path, master_rows)
    seal_path.write_text(
        json.dumps(
            {
                "status": "DECLARED_AND_SEALED",
                "event_aliases": ["Hurricane Laura"],
                "sealed_source_identifiers": ["laura_source.geo.tif"],
            }
        ),
        encoding="utf-8",
    )
    folds = []
    for source_number in range(1, 6):
        folds.append(
            {
                "fold_id": f"fold_{source_number:02d}",
                "held_out_source": f"source_{source_number}.geo.tif",
                "expected_validation_rows": 8,
                "expected_validation_class_counts": {
                    label: 2 for label in LABELS
                },
            }
        )
    config = {
        "protocol_id": "TEST-ORTHO-LOOO-v1",
        "decision_date": "2026-09-02",
        "input_manifest": str(input_path),
        "expected_input_sha256": sha256(input_path),
        "master_manifest": str(master_path),
        "expected_master_sha256": sha256(master_path),
        "final_event_seal": str(seal_path),
        "expected_final_event_seal_sha256": sha256(seal_path),
        "output_dir": str(root / "output"),
        "expected_materialized_rows": 40,
        "expected_master_eligible_rows": 40,
        "expected_materialization_exclusions": 0,
        "expected_materialization_exclusion_ids_sha256": hashlib.sha256(
            b""
        ).hexdigest(),
        "eligible_status": "ELIGIBLE",
        "expected_labels": LABELS,
        "folds": folds,
        "isolation_fields": [
            "sample_id",
            "building_id",
            "building_group_id",
            "split_group_id",
            "source_file",
            "orthomosaic_group",
            "flight_group",
            "sequence_group",
            "exact_duplicate_group",
            "perceptual_duplicate_group",
        ],
        "fixed_pipeline": {
            "variant_id": "Y8-UAV-R160",
            "width": "160",
            "height": "160",
            "geometry_variant": "original_polygon_0pct",
            "context_margin_fraction": "0.0",
            "augmentation_applied": "False",
            "dark_rgb_validity_used": "False",
            "global_auto_contrast_applied": "False",
            "median_3x3_applied": "False",
            "oracle_treatment_applied": "False",
        },
        "minimum_supported_validation_cell": 2,
        "future_experiment": {"training": "not run"},
        "authorization": {
            "split_manifest_preparation": True,
            "metadata_audit": True,
            "model_loading": False,
            "timing_epochs": 0,
            "scientific_epochs": 0,
            "training_authorized": False,
            "image_materialization": False,
            "final_event_access": False,
            "external_access": False,
        },
        "claim_boundary": "test only",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def refresh_hashes(config_path: Path) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["expected_input_sha256"] = sha256(Path(config["input_manifest"]))
    config["expected_master_sha256"] = sha256(Path(config["master_manifest"]))
    config_path.write_text(json.dumps(config), encoding="utf-8")


class OrthomosaicLoooTests(unittest.TestCase):
    def test_builds_five_strict_folds_without_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = build_and_audit(make_fixture(root), repository_root=root)

            self.assertEqual(report["status"], "PASS")
            self.assertTrue(report["split_integrity_pass"])
            self.assertEqual(report["fold_count"], 5)
            self.assertFalse(report["training_authorized"])
            self.assertEqual(report["models_loaded"], 0)
            self.assertEqual(report["epochs_started"], 0)
            self.assertTrue(all(report["cross_fold_checks"].values()))

    def test_every_fold_isolates_all_required_groups(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = build_and_audit(make_fixture(root), repository_root=root)

            for fold in report["folds"]:
                self.assertEqual(fold["validation_rows"], 8)
                self.assertEqual(fold["train_rows"], 32)
                self.assertFalse(fold["group_overlaps"])
                self.assertTrue(all(fold["checks"].values()))

    def test_outputs_are_deterministic(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = make_fixture(root)
            first = build_and_audit(config, repository_root=root)
            second = build_and_audit(config, repository_root=root)

            self.assertEqual(
                first["assignment_fingerprint_sha256"],
                second["assignment_fingerprint_sha256"],
            )
            self.assertEqual(
                [item["sha256"] for item in first["output_files"]],
                [item["sha256"] for item in second["output_files"]],
            )

    def test_legacy_roles_are_not_reused_as_fold_roles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = build_and_audit(make_fixture(root), repository_root=root)
            manifest = root / report["folds"][0]["files"]["manifest.csv"][
                "path"
            ]
            with manifest.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))

            held_out = report["folds"][0]["held_out_source"]
            self.assertTrue(
                all(
                    row["fold_role"] == "validation"
                    for row in rows
                    if row["source_file"] == held_out
                )
            )
            self.assertTrue(
                all(
                    row["augmentation_allowed"] == "False"
                    for row in rows
                    if row["fold_role"] == "validation"
                )
            )
            self.assertTrue(
                {row["legacy_future_split"] for row in rows}
                == {"TRAIN", "VALIDATION"}
            )

    def test_cross_source_duplicate_group_blocks_the_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = make_fixture(root)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            master_path = Path(config["master_manifest"])
            rows, _ = self._read(master_path)
            rows[0]["exact_duplicate_group"] = "exact::shared"
            next(
                row for row in rows if row["source_file"] == "source_2.geo.tif"
            )["exact_duplicate_group"] = "exact::shared"
            write_csv(master_path, rows)
            refresh_hashes(config_path)

            report = build_and_audit(config_path, repository_root=root)

            self.assertEqual(report["status"], "BLOCKED")
            self.assertIn(
                "exact_duplicate_group",
                report["audit_details"]["cross_source_groups"],
            )
            self.assertEqual(report["fold_count"], 0)

    def test_final_event_reference_blocks_the_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = make_fixture(root)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            input_path = Path(config["input_manifest"])
            master_path = Path(config["master_manifest"])
            input_rows, _ = self._read(input_path)
            master_rows, _ = self._read(master_path)
            input_rows[0]["event"] = "Hurricane Laura"
            master_rows[0]["event"] = "Hurricane Laura"
            write_csv(input_path, input_rows)
            write_csv(master_path, master_rows)
            refresh_hashes(config_path)

            report = build_and_audit(config_path, repository_root=root)

            self.assertEqual(report["status"], "BLOCKED")
            self.assertFalse(report["checks"]["sealed_final_event_absent"])
            self.assertTrue(
                report["audit_details"]["sealed_final_event_references"]
            )

    def test_non_r160_processing_blocks_the_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = make_fixture(root)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            input_path = Path(config["input_manifest"])
            rows, _ = self._read(input_path)
            rows[0]["augmentation_applied"] = "True"
            write_csv(input_path, rows)
            refresh_hashes(config_path)

            report = build_and_audit(config_path, repository_root=root)

            self.assertEqual(report["status"], "BLOCKED")
            self.assertFalse(report["checks"]["fixed_r160_pipeline_exact"])

    @staticmethod
    def _read(path: Path) -> tuple[list[dict[str, str]], list[str]]:
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            return list(reader), list(reader.fieldnames or [])


class RecordedOrthomosaicLoooTests(unittest.TestCase):
    def test_public_audit_matches_frozen_config(self):
        config_path = ROOT / "configs/yolov8_uav_orthomosaic_looo.json"
        report_path = (
            ROOT
            / "reports/yolov8_uav/Y8-UAV-ORTHO-LOOO-v1/split_audit_summary.json"
        )
        config = json.loads(config_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(report["config_sha256"], sha256(config_path))
        self.assertEqual(report["protocol_id"], config["protocol_id"])
        self.assertEqual(report["status"], "PASS_WITH_LIMITATIONS")
        self.assertTrue(report["split_integrity_pass"])
        self.assertEqual(report["fold_count"], 5)
        self.assertEqual(report["sample_count"], 3242)
        self.assertTrue(all(report["checks"].values()))

    def test_recorded_protocol_keeps_execution_locked(self):
        state = json.loads(
            (
                ROOT
                / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
            ).read_text(encoding="utf-8")
        )
        prepared = state["orthomosaic_looo_preparation"]

        self.assertEqual(prepared["fold_count"], 5)
        self.assertEqual(prepared["sample_count"], 3242)
        self.assertFalse(prepared["scientific_training_authorized"])
        self.assertEqual(prepared["models_loaded"], 0)
        self.assertEqual(prepared["epochs_started"], 0)

    def test_registry_and_documentation_record_the_protocol(self):
        registry = (ROOT / "UAV_PREPROCESSING_EXPERIMENTS.md").read_text(
            encoding="utf-8"
        )
        documentation = (
            ROOT / "docs/preprocessing/yolov8_uav_orthomosaic_looo.md"
        ).read_text(encoding="utf-8")

        self.assertIn("Y8-UAV-ORTHO-LOOO-v1", registry)
        self.assertIn("PASS_WITH_LIMITATIONS", documentation)
        self.assertIn("at least `-0.01`", documentation)
        self.assertIn("not training an ensemble", documentation)


if __name__ == "__main__":
    unittest.main()
