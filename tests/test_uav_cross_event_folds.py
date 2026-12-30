from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from uavdamage.data.build_uav_cross_event_folds import (
    audit_manifest,
    fold_rows,
    validate_columns,
    write_csv,
)


def sample_row(
    event: str,
    sample_number: int,
    label: str,
    *,
    duplicate_group: str | None = None,
) -> dict[str, str]:
    source = event.lower().replace(" ", "_")
    orthomosaic = f"{source}.geo.tif"
    return {
        "sample_id": f"sample_{sample_number}",
        "building_id": f"building_{sample_number}",
        "event": event,
        "orthomosaic": orthomosaic,
        "label": label,
        "class_id": str(
            {
                "no damage": 0,
                "minor damage": 1,
                "major damage": 2,
                "destroyed": 3,
            }[label]
        ),
        "orthomosaic_group": f"orthomosaic::{orthomosaic}",
        "flight_group": f"flight::{source}",
        "sequence_group": f"sequence::{source}",
        "exact_duplicate_group": duplicate_group or f"exact::{sample_number}",
        "perceptual_duplicate_group": f"phash::{sample_number}",
    }


def complete_event_rows(event: str, start: int) -> list[dict[str, str]]:
    labels = ["no damage", "minor damage", "major damage", "destroyed"]
    return [
        sample_row(event, start + offset, label)
        for offset, label in enumerate(labels)
    ]


class UavCrossEventFoldTests(unittest.TestCase):
    def test_three_development_events_are_ready_when_final_event_is_absent(self):
        rows = (
            complete_event_rows("Hurricane Alpha", 0)
            + complete_event_rows("Hurricane Beta", 10)
            + complete_event_rows("Hurricane Gamma", 20)
        )

        report = audit_manifest(
            rows,
            reserved_final_event="Hurricane Final",
            minimum_evaluation_samples_per_class=1,
        )

        self.assertEqual(report["status"], "READY")
        self.assertTrue(report["selection_ready"])
        self.assertEqual(len(report["folds"]), 3)
        for fold in report["folds"]:
            self.assertNotIn(fold["held_out_event"], fold["train_events"])
            self.assertEqual(fold["evaluation_sample_count"], 4)
            self.assertEqual(fold["train_sample_count"], 8)

    def test_two_events_are_diagnostic_only(self):
        rows = complete_event_rows("Hurricane Alpha", 0) + complete_event_rows(
            "Hurricane Beta", 10
        )

        report = audit_manifest(
            rows,
            reserved_final_event="Hurricane Final",
            minimum_evaluation_samples_per_class=1,
        )

        self.assertEqual(report["status"], "NEEDS_FULL_DATA")
        self.assertEqual(report["allowed_use"], "diagnostic_only")
        self.assertEqual(len(report["folds"]), 2)

    def test_undeclared_final_event_prevents_selection_ready_status(self):
        rows = (
            complete_event_rows("Hurricane Alpha", 0)
            + complete_event_rows("Hurricane Beta", 10)
            + complete_event_rows("Hurricane Gamma", 20)
        )

        report = audit_manifest(
            rows,
            reserved_final_event=None,
            minimum_evaluation_samples_per_class=1,
        )

        self.assertEqual(report["status"], "NEEDS_FULL_DATA")
        self.assertFalse(report["checks"]["reserved_final_event_absent"])

    def test_reserved_final_event_in_manifest_is_blocked(self):
        rows = (
            complete_event_rows("Hurricane Alpha", 0)
            + complete_event_rows("Hurricane Beta", 10)
            + complete_event_rows("Hurricane Final", 20)
        )

        report = audit_manifest(
            rows,
            reserved_final_event="Hurricane Final",
            minimum_evaluation_samples_per_class=1,
        )

        self.assertEqual(report["status"], "BLOCKED")
        self.assertTrue(report["reserved_final_event_present_in_manifest"])

    def test_duplicate_group_crossing_events_is_blocked(self):
        rows = (
            complete_event_rows("Hurricane Alpha", 0)
            + complete_event_rows("Hurricane Beta", 10)
            + complete_event_rows("Hurricane Gamma", 20)
        )
        rows[0]["exact_duplicate_group"] = "exact::shared"
        rows[4]["exact_duplicate_group"] = "exact::shared"

        report = audit_manifest(
            rows,
            reserved_final_event="Hurricane Final",
            minimum_evaluation_samples_per_class=1,
        )

        self.assertEqual(report["status"], "BLOCKED")
        self.assertIn("exact_duplicate_group", report["cross_event_groups"])

    def test_label_class_mismatch_is_blocked(self):
        rows = (
            complete_event_rows("Hurricane Alpha", 0)
            + complete_event_rows("Hurricane Beta", 10)
            + complete_event_rows("Hurricane Gamma", 20)
        )
        rows[0]["class_id"] = "3"

        report = audit_manifest(
            rows,
            reserved_final_event="Hurricane Final",
            minimum_evaluation_samples_per_class=1,
        )

        self.assertEqual(report["status"], "BLOCKED")
        self.assertEqual(report["label_class_mismatches"], ["sample_0"])

    def test_official_test_row_is_blocked(self):
        rows = (
            complete_event_rows("Hurricane Alpha", 0)
            + complete_event_rows("Hurricane Beta", 10)
            + complete_event_rows("Hurricane Gamma", 20)
        )
        for row in rows:
            row["official_source_split"] = "Train"
        rows[0]["official_source_split"] = "Test"

        report = audit_manifest(
            rows,
            reserved_final_event="Hurricane Final",
            minimum_evaluation_samples_per_class=1,
        )

        self.assertEqual(report["status"], "BLOCKED")
        self.assertEqual(report["official_test_manifest_rows"], ["sample_0"])

    def test_explicit_event_override_allows_one_official_test_event(self):
        rows = (
            complete_event_rows("Hurricane Alpha", 0)
            + complete_event_rows("Hurricane Beta", 10)
            + complete_event_rows("Hurricane Idalia", 20)
        )
        for row in rows:
            row["official_source_split"] = (
                "Test" if row["event"] == "Hurricane Idalia" else "Train"
            )

        report = audit_manifest(
            rows,
            reserved_final_event="Hurricane Final",
            minimum_evaluation_samples_per_class=1,
            development_event_overrides=["Hurricane Idalia"],
        )

        self.assertEqual(report["status"], "READY")
        self.assertEqual(
            report["used_development_event_overrides"],
            ["Hurricane Idalia"],
        )
        self.assertFalse(report["unapproved_official_test_manifest_rows"])

    def test_missing_severe_class_is_needs_full_data(self):
        rows = (
            complete_event_rows("Hurricane Alpha", 0)
            + complete_event_rows("Hurricane Beta", 10)
            + complete_event_rows("Hurricane Gamma", 20)[:-1]
        )

        report = audit_manifest(
            rows,
            reserved_final_event="Hurricane Final",
            minimum_evaluation_samples_per_class=1,
        )

        self.assertEqual(report["status"], "NEEDS_FULL_DATA")
        self.assertTrue(report["folds_missing_classes"])

    def test_sparse_event_class_support_is_needs_full_data(self):
        rows = (
            complete_event_rows("Hurricane Alpha", 0)
            + complete_event_rows("Hurricane Beta", 10)
            + complete_event_rows("Hurricane Gamma", 20)
        )

        report = audit_manifest(
            rows,
            reserved_final_event="Hurricane Final",
            minimum_evaluation_samples_per_class=2,
        )

        self.assertEqual(report["status"], "NEEDS_FULL_DATA")
        self.assertFalse(report["checks"]["all_folds_have_minimum_class_support"])
        self.assertEqual(len(report["folds_with_insufficient_class_support"]), 3)

    def test_fold_manifest_allows_augmentation_only_for_training(self):
        rows = complete_event_rows("Hurricane Alpha", 0) + complete_event_rows(
            "Hurricane Beta", 10
        )

        materialized = fold_rows(
            rows,
            held_out_event="Hurricane Beta",
            fold_id="fold_beta",
        )

        for row in materialized:
            if row["event"] == "Hurricane Beta":
                self.assertEqual(row["cross_event_role"], "evaluation")
                self.assertEqual(row["augmentation_allowed"], "False")
            else:
                self.assertEqual(row["cross_event_role"], "train")
                self.assertEqual(row["augmentation_allowed"], "True")

    def test_column_validation_and_csv_output(self):
        rows = complete_event_rows("Hurricane Alpha", 0)
        validate_columns(rows[0].keys())
        with self.assertRaises(ValueError):
            validate_columns({"sample_id", "event"})

        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "fold.csv"
            write_csv(output, rows)
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
