from __future__ import annotations

import copy
import unittest
from pathlib import Path

from uavdamage.data.build_yolov8_uav_master_manifest import (
    Bounds,
    apply_identity_conflict_gates,
    assign_duplicate_groups,
    base_manifest_row,
    clip_bounds,
    load_config,
    stable_building_group,
    stable_sample_id,
    summarize,
    validate_config,
)
from uavdamage.validity.validate_yolov8_uav_final_event_seal import load_seal


CONFIG_PATH = Path("configs/yolov8_uav_master_manifest.json")
SEAL_PATH = Path("configs/yolov8_uav_final_event_seal.json")


def manifest_row(
    sample_id: str,
    label: str = "no damage",
    exact_hash: str | None = None,
    phash: str = "0000000000000000",
) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "building_id": f"building-{sample_id}",
        "building_group_id": f"building-group-{sample_id}",
        "event": "Hurricane Ian",
        "source_file": f"source-{sample_id}.geo.tif",
        "label": label,
        "exact_hash_sha256": exact_hash or f"exact-{sample_id}",
        "phash64": phash,
        "eligibility_status": "ELIGIBLE",
        "eligible": True,
        "exclusion_reason": "",
        "pending_reason": "",
    }


class YoloUavMasterManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(CONFIG_PATH)
        _, cls.seal_rules = load_seal(SEAL_PATH)

    def test_config_matches_protocol_and_avoids_final_event(self):
        validate_config(self.config, self.seal_rules)

    def test_config_rejects_sealed_source_identifier(self):
        changed = copy.deepcopy(self.config)
        changed["sources"][0]["orthomosaic"] = "0827-A-01.geo.tif"

        with self.assertRaises(ValueError):
            validate_config(changed, self.seal_rules)

    def test_sample_ids_are_deterministic_and_source_scoped(self):
        first = stable_sample_id(
            "namespace", "Hurricane Ian", "source-a.tif", "annotation-1"
        )
        repeated = stable_sample_id(
            "namespace", "Hurricane Ian", "source-a.tif", "annotation-1"
        )
        other_source = stable_sample_id(
            "namespace", "Hurricane Ian", "source-b.tif", "annotation-1"
        )

        self.assertEqual(first, repeated)
        self.assertNotEqual(first, other_source)
        self.assertEqual(len(first), 64)

    def test_building_group_is_not_source_scoped(self):
        first = stable_building_group("namespace", "building-1")
        repeated = stable_building_group("namespace", "building-1")

        self.assertEqual(first, repeated)

    def test_bounds_are_clipped_to_raster(self):
        clipped = clip_bounds(Bounds(-4, 10, 25, 40), width=20, height=30)

        self.assertEqual(clipped, Bounds(0, 10, 19, 29))
        self.assertIsNone(
            clip_bounds(Bounds(40, 40, 50, 50), width=20, height=30)
        )

    def test_excluded_label_is_not_remapped(self):
        record = {
            "id": "annotation-1",
            "building_id": "building-1",
            "label": "un-classified",
            "pixels": [{"x": 1, "y": 1}, {"x": 2, "y": 1}, {"x": 2, "y": 2}],
        }

        row = base_manifest_row(self.config, self.config["sources"][0], record, 0)

        self.assertEqual(row["class_id"], "")
        self.assertEqual(row["eligibility_status"], "EXCLUDED")
        self.assertFalse(row["eligible"])
        self.assertIn("label_excluded::un-classified", row["exclusion_reason"])

    def test_exact_duplicates_share_exact_and_perceptual_groups(self):
        rows = [
            manifest_row("one", exact_hash="same", phash="0" * 16),
            manifest_row("two", exact_hash="same", phash="0" * 16),
        ]

        pairs = assign_duplicate_groups(rows, threshold=6)

        self.assertEqual(rows[0]["exact_duplicate_group"], rows[1]["exact_duplicate_group"])
        self.assertEqual(
            rows[0]["perceptual_duplicate_group"],
            rows[1]["perceptual_duplicate_group"],
        )
        self.assertTrue(pairs[0]["exact_duplicate"])
        self.assertTrue(pairs[0]["confirmed_duplicate"])

    def test_unreviewed_phash_candidate_is_not_merged(self):
        rows = [
            manifest_row("one", phash="0" * 16),
            manifest_row("two", phash="0" * 15 + "1"),
        ]

        pairs = assign_duplicate_groups(rows, threshold=1)

        self.assertNotEqual(
            rows[0]["perceptual_duplicate_group"],
            rows[1]["perceptual_duplicate_group"],
        )
        self.assertEqual(pairs[0]["decision"], "unreviewed")
        self.assertEqual(rows[0]["duplicate_review_status"], "PENDING_VISUAL_REVIEW")

    def test_confirmed_phash_candidate_is_merged(self):
        rows = [
            manifest_row("one", phash="0" * 16),
            manifest_row("two", phash="0" * 15 + "1"),
        ]

        assign_duplicate_groups(
            rows,
            threshold=1,
            reviews={("one", "two"): {"decision": "confirmed_duplicate", "note": ""}},
        )

        self.assertEqual(
            rows[0]["perceptual_duplicate_group"],
            rows[1]["perceptual_duplicate_group"],
        )

    def test_label_conflict_becomes_pending(self):
        rows = [
            manifest_row("one", label="no damage"),
            manifest_row("two", label="destroyed"),
        ]
        rows[1]["building_group_id"] = rows[0]["building_group_id"]
        assign_duplicate_groups(rows, threshold=0)

        apply_identity_conflict_gates(rows)

        self.assertTrue(all(row["eligibility_status"] == "PENDING" for row in rows))
        self.assertTrue(
            all("building_group_label_conflict" in row["pending_reason"] for row in rows)
        )

    def test_summary_stays_in_progress_when_imagery_is_missing(self):
        row = manifest_row("one")
        row.update(
            {
                "polygon_json": "[]",
                "crop_geometry_json": "[]",
                "exact_duplicate_group": "exact::one",
                "perceptual_duplicate_group": "phash::one",
                "future_split": "UNASSIGNED",
                "augmentation_applied": False,
                "dark_rgb_validity_used": False,
                "global_auto_contrast_applied": False,
                "median_3x3_applied": False,
            }
        )
        source = {
            "orthomosaic": "missing.geo.tif",
            "imagery_present": False,
            "annotation": {"hash_verified": False},
            "imagery": {"hash_verified": False},
        }

        summary = summarize(
            self.config,
            [row],
            [],
            [source],
            hashes_requested=False,
            final_event_audit={"status": "PASS"},
        )

        self.assertEqual(summary["status"], "IN_PROGRESS")
        self.assertEqual(summary["missing_imagery_sources"], ["missing.geo.tif"])


if __name__ == "__main__":
    unittest.main()
