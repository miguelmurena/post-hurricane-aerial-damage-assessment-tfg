from __future__ import annotations

import copy
import unittest
from pathlib import Path

from uavdamage.data.build_yolov8_uav_split import (
    SplitBuildError,
    assign_split,
    build_split_groups,
    load_config,
    round_half_up,
    validate_config,
    validation_group_target,
)


CONFIG_PATH = Path("configs/yolov8_uav_split.json")


def row(
    sample_id: str,
    source: str,
    label: str,
    building_group: str | None = None,
    exact_group: str | None = None,
    perceptual_group: str | None = None,
    status: str = "ELIGIBLE",
) -> dict[str, str]:
    return {
        "sample_id": sample_id,
        "building_group_id": building_group or f"building::{sample_id}",
        "source_file": source,
        "event": "Hurricane Ian",
        "label": label,
        "class_id": "0",
        "exact_duplicate_group": exact_group or f"exact::{sample_id}",
        "perceptual_duplicate_group": perceptual_group or f"phash::{sample_id}",
        "eligibility_status": status,
        "future_split": "UNASSIGNED",
        "augmentation_applied": "False",
        "dark_rgb_validity_used": "False",
        "global_auto_contrast_applied": "False",
        "median_3x3_applied": "False",
    }


def small_config() -> dict[str, object]:
    config = load_config(CONFIG_PATH)
    config["expected_sources"] = ["source-a"]
    config["expected_labels"] = ["no damage"]
    config["expected_eligible_rows"] = 10
    return config


class YoloUavSplitTests(unittest.TestCase):
    def test_checked_in_config_matches_the_fixed_protocol(self):
        validate_config(load_config(CONFIG_PATH))

    def test_rounding_is_half_up_and_preserves_validation_support(self):
        self.assertEqual(round_half_up(16.5), 17)
        self.assertEqual(round_half_up(17.1), 17)
        self.assertEqual(validation_group_target(55, 0.3), 17)
        self.assertEqual(validation_group_target(1, 0.3), 1)

    def test_split_is_deterministic_and_order_independent(self):
        config = small_config()
        rows = [row(f"sample-{index}", "source-a", "no damage") for index in range(10)]

        first, _ = assign_split(config, rows)
        second, _ = assign_split(config, list(reversed(rows)))
        first_roles = {item["sample_id"]: item["future_split"] for item in first}
        second_roles = {item["sample_id"]: item["future_split"] for item in second}

        self.assertEqual(first_roles, second_roles)
        self.assertEqual(list(first_roles.values()).count("VALIDATION"), 3)
        self.assertEqual(list(first_roles.values()).count("TRAIN"), 7)

    def test_building_and_duplicate_groups_cannot_cross_roles(self):
        config = small_config()
        rows = [
            row("one", "source-a", "no damage", building_group="building::shared"),
            row("two", "source-a", "no damage", building_group="building::shared"),
            row("three", "source-a", "no damage", exact_group="exact::shared"),
            row("four", "source-a", "no damage", exact_group="exact::shared"),
        ]
        rows.extend(
            row(f"sample-{index}", "source-a", "no damage") for index in range(6)
        )

        assigned, _ = assign_split(config, rows)
        roles = {item["sample_id"]: item["future_split"] for item in assigned}

        self.assertEqual(roles["one"], roles["two"])
        self.assertEqual(roles["three"], roles["four"])

    def test_singleton_stratum_goes_to_validation(self):
        config = small_config()
        config["expected_eligible_rows"] = 1
        assigned, metadata = assign_split(
            config, [row("only", "source-a", "no damage")]
        )

        self.assertEqual(assigned[0]["future_split"], "VALIDATION")
        self.assertTrue(
            metadata["stratum_metadata"][("source-a", "no damage")][
                "singleton_validation_only"
            ]
        )

    def test_cross_source_protected_group_fails_closed(self):
        config = small_config()
        rows = [
            row("one", "source-a", "no damage", building_group="building::shared"),
            row("two", "source-b", "no damage", building_group="building::shared"),
        ]

        with self.assertRaises(SplitBuildError):
            build_split_groups(config, rows)

    def test_conflicting_labels_in_one_group_fail_closed(self):
        config = small_config()
        rows = [
            row("one", "source-a", "no damage", building_group="building::shared"),
            row("two", "source-a", "destroyed", building_group="building::shared"),
        ]

        with self.assertRaises(SplitBuildError):
            build_split_groups(config, rows)

    def test_config_rejects_a_methodology_change(self):
        changed = copy.deepcopy(load_config(CONFIG_PATH))
        changed["singleton_stratum_role"] = "TRAIN"

        with self.assertRaises(SplitBuildError):
            validate_config(changed)


if __name__ == "__main__":
    unittest.main()
