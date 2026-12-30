from __future__ import annotations

import unittest

from uavdamage.data.expand_uav_cross_event_manifest import (
    assign_duplicate_groups,
    normalize_base_rows,
    stable_sample_id,
)


def manifest_row(
    sample_id: str,
    event: str,
    exact_hash: str,
    phash: str,
) -> dict[str, str]:
    return {
        "sample_id": sample_id,
        "building_id": f"building_{sample_id}",
        "event": event,
        "orthomosaic": f"{event}.geo.tif",
        "label": "no damage",
        "class_id": "0",
        "role": "train",
        "exact_hash_sha256": exact_hash,
        "phash64": phash,
    }


class ExpandUavCrossEventManifestTests(unittest.TestCase):
    def test_normalize_base_rows_preserves_historical_role(self):
        rows = [manifest_row("one", "Hurricane Ian", "hash-one", "0" * 16)]

        normalized = normalize_base_rows(rows)

        self.assertEqual(normalized[0]["role"], "development_pool")
        self.assertEqual(normalized[0]["historical_role"], "train")
        self.assertFalse(normalized[0]["development_event_override"])
        self.assertEqual(normalized[0]["annotation_id"], "one")
        self.assertEqual(normalized[0]["sample_id_scheme"], "legacy_annotation_id")

    def test_stable_sample_id_is_deterministic_and_source_scoped(self):
        first = stable_sample_id(
            "Hurricane Idalia",
            "north.geo.tif",
            "reused-annotation-id",
        )
        repeated = stable_sample_id(
            "Hurricane Idalia",
            "north.geo.tif",
            "reused-annotation-id",
        )
        other_source = stable_sample_id(
            "Hurricane Idalia",
            "south.geo.tif",
            "reused-annotation-id",
        )

        self.assertEqual(first, repeated)
        self.assertNotEqual(first, other_source)
        self.assertEqual(len(first), 64)

    def test_exact_duplicates_share_both_groups(self):
        rows = [
            manifest_row("one", "Hurricane Ian", "same", "0" * 16),
            manifest_row("two", "Hurricane Ida", "same", "0" * 16),
        ]

        grouped, pairs = assign_duplicate_groups(rows, phash_threshold=6)

        self.assertEqual(
            grouped[0]["exact_duplicate_group"],
            grouped[1]["exact_duplicate_group"],
        )
        self.assertEqual(
            grouped[0]["perceptual_duplicate_group"],
            grouped[1]["perceptual_duplicate_group"],
        )
        self.assertEqual(len(pairs), 1)
        self.assertTrue(pairs[0]["cross_event"])

    def test_distant_hashes_remain_in_separate_perceptual_groups(self):
        rows = [
            manifest_row("one", "Hurricane Ian", "hash-one", "0" * 16),
            manifest_row("two", "Hurricane Ida", "hash-two", "f" * 16),
        ]

        grouped, pairs = assign_duplicate_groups(rows, phash_threshold=6)

        self.assertNotEqual(
            grouped[0]["perceptual_duplicate_group"],
            grouped[1]["perceptual_duplicate_group"],
        )
        self.assertFalse(pairs)

    def test_perceptual_groups_are_transitive(self):
        rows = [
            manifest_row("one", "Event A", "hash-one", "0000000000000000"),
            manifest_row("two", "Event A", "hash-two", "0000000000000001"),
            manifest_row("three", "Event A", "hash-three", "0000000000000003"),
        ]

        reviews = {
            ("one", "two"): "confirmed_duplicate",
            ("three", "two"): "confirmed_duplicate",
        }
        grouped, _ = assign_duplicate_groups(
            rows,
            phash_threshold=1,
            perceptual_reviews=reviews,
        )

        self.assertEqual(
            len({row["perceptual_duplicate_group"] for row in grouped}),
            1,
        )

    def test_unreviewed_perceptual_candidates_do_not_merge_groups(self):
        rows = [
            manifest_row("one", "Event A", "hash-one", "0" * 16),
            manifest_row("two", "Event B", "hash-two", "0" * 15 + "1"),
        ]

        grouped, pairs = assign_duplicate_groups(rows, phash_threshold=1)

        self.assertNotEqual(
            grouped[0]["perceptual_duplicate_group"],
            grouped[1]["perceptual_duplicate_group"],
        )
        self.assertEqual(pairs[0]["perceptual_review_decision"], "unreviewed")
        self.assertFalse(pairs[0]["confirmed_perceptual_duplicate"])

    def test_visual_rejection_keeps_candidate_groups_separate(self):
        rows = [
            manifest_row("one", "Event A", "hash-one", "0" * 16),
            manifest_row("two", "Event B", "hash-two", "0" * 15 + "1"),
        ]

        grouped, pairs = assign_duplicate_groups(
            rows,
            phash_threshold=1,
            perceptual_reviews={("one", "two"): "not_duplicate"},
        )

        self.assertNotEqual(
            grouped[0]["perceptual_duplicate_group"],
            grouped[1]["perceptual_duplicate_group"],
        )
        self.assertEqual(
            pairs[0]["perceptual_review_decision"],
            "not_duplicate",
        )

    def test_duplicate_sample_ids_are_rejected(self):
        rows = [
            manifest_row("same", "Event A", "hash-one", "0" * 16),
            manifest_row("same", "Event B", "hash-two", "f" * 16),
        ]

        with self.assertRaises(ValueError):
            assign_duplicate_groups(rows, phash_threshold=6)


if __name__ == "__main__":
    unittest.main()
