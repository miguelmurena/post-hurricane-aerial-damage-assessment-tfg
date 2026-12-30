from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from uavdamage.validity.audit_and_freeze_yolov8_uav_split import (
    DEFAULT_CONFIG,
    SplitFreezeError,
    audit_strata,
    combined_fingerprint,
    load_config,
    overlap_values,
    validate_config,
    validate_manifest_hashes,
    validation_group_target,
)


def split_row(
    sample_id: str,
    role: str,
    source: str = "source-a",
    label: str = "no damage",
    group: str | None = None,
) -> dict[str, str]:
    group_id = group or f"group::{sample_id}"
    return {
        "sample_id": sample_id,
        "source_file": source,
        "label": label,
        "future_split": role,
        "split_group_id": group_id,
    }


class Yolov8UavSplitFreezeTests(unittest.TestCase):
    def test_checked_in_freeze_config_is_fail_closed(self):
        config = load_config(DEFAULT_CONFIG)
        validate_config(config)
        self.assertTrue(
            config["freeze_policy"]["downstream_use_requires_hash_match"]
        )
        self.assertTrue(config["freeze_policy"]["changes_require_new_freeze_id"])

    def test_config_rejects_a_changed_manifest_hash(self):
        config = copy.deepcopy(load_config(DEFAULT_CONFIG))
        config["manifests"]["train"]["sha256"] = "short"
        with self.assertRaises(SplitFreezeError):
            validate_config(config)

    def test_manifest_byte_change_fails_before_downstream_use(self):
        config = copy.deepcopy(load_config(DEFAULT_CONFIG))
        with tempfile.TemporaryDirectory() as raw_directory:
            changed = Path(raw_directory) / "split_manifest.csv"
            changed.write_bytes(b"changed manifest bytes\n")
            config["manifests"]["split"]["path"] = str(changed)
            with self.assertRaisesRegex(SplitFreezeError, "changed after phase 5"):
                validate_manifest_hashes(config)

    def test_overlap_audit_exposes_building_leakage(self):
        train = [{"building_id": "building-1"}, {"building_id": "building-2"}]
        validation = [{"building_id": "building-2"}]
        self.assertEqual(overlap_values(train, validation, "building_id"), ["building-2"])

    def test_overlap_audit_ignores_empty_values(self):
        train = [{"exact_hash_sha256": ""}]
        validation = [{"exact_hash_sha256": ""}]
        self.assertEqual(overlap_values(train, validation, "exact_hash_sha256"), [])

    def test_validation_target_uses_fixed_half_up_rule(self):
        self.assertEqual(validation_group_target(10, 0.3), 3)
        self.assertEqual(validation_group_target(55, 0.3), 17)
        self.assertEqual(validation_group_target(1, 0.3), 1)

    def test_stratum_audit_accepts_exact_group_target(self):
        config = {
            "expected_sources": ["source-a"],
            "expected_labels": ["no damage"],
            "validation_fraction": 0.3,
        }
        rows = [
            split_row(f"sample-{index}", "VALIDATION" if index < 3 else "TRAIN")
            for index in range(10)
        ]
        report = audit_strata(rows, config)
        self.assertEqual(report[0]["validation_groups"], 3)
        self.assertEqual(report[0]["ratio_interpretation"], "EXACT_ROUND_HALF_UP_GROUP_TARGET")

    def test_stratum_audit_rejects_wrong_ratio(self):
        config = {
            "expected_sources": ["source-a"],
            "expected_labels": ["no damage"],
            "validation_fraction": 0.3,
        }
        rows = [
            split_row(f"sample-{index}", "VALIDATION" if index < 4 else "TRAIN")
            for index in range(10)
        ]
        with self.assertRaisesRegex(SplitFreezeError, "target changed"):
            audit_strata(rows, config)

    def test_stratum_audit_rejects_a_group_crossing_roles(self):
        config = {
            "expected_sources": ["source-a"],
            "expected_labels": ["no damage"],
            "validation_fraction": 0.3,
        }
        rows = [
            split_row("one", "TRAIN", group="shared"),
            split_row("two", "VALIDATION", group="shared"),
        ]
        with self.assertRaisesRegex(SplitFreezeError, "crosses roles"):
            audit_strata(rows, config)

    def test_combined_fingerprint_is_order_independent(self):
        fingerprints = {
            "validation": {"path": "val.csv", "rows": 3, "sha256": "b" * 64},
            "train": {"path": "train.csv", "rows": 7, "sha256": "a" * 64},
            "split": {"path": "split.csv", "rows": 10, "sha256": "c" * 64},
        }
        first = combined_fingerprint(fingerprints)
        second = combined_fingerprint(dict(reversed(list(fingerprints.items()))))
        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)


if __name__ == "__main__":
    unittest.main()
