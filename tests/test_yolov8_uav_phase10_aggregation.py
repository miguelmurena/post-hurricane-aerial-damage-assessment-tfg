import copy
import unittest

from uavdamage.reporting.aggregate_yolov8_uav_phase10_multiseed import (
    BASELINE,
    CANDIDATES,
    SEEDS,
    aggregate,
)


def summary(
    experiment: str,
    seed: int,
    equal_source: float,
    major: float,
    destroyed: float,
) -> dict:
    source_values = [
        equal_source - 0.02,
        equal_source - 0.01,
        equal_source,
        equal_source + 0.01,
        equal_source + 0.02,
    ]
    required_checks = {
        "all_30_epoch_checkpoints_present": True,
        "all_30_epochs_completed": True,
        "all_30_epochs_evaluated": True,
        "all_570_epoch_threshold_pairs_evaluated": True,
        "all_evaluation_targets_match_phase7_exactly": True,
        "alpha_validity_adapter_used": True,
        "automatic_mixed_precision_disabled": True,
        "full_frozen_manifest_used": True,
        "zero_augmentation": True,
        "zero_final_event_references": True,
        "zero_final_event_source_reads": True,
    }
    return {
        "status": "COMPLETE",
        "checks": required_checks,
        "selected_checkpoint": {"epoch": 20, "confidence_threshold": 0.6},
        "training": {"wall_minutes": 60.0, "seed": seed},
        "metrics_by_source": {
            f"source-{index}": {"macro_f1": value}
            for index, value in enumerate(source_values)
        },
        "pooled_metrics": {
            "macro_f1": equal_source,
            "weighted_f1": equal_source,
            "balanced_accuracy": equal_source,
            "class_metrics": {
                "major damage": {"recall": major},
                "destroyed": {"recall": destroyed},
            },
            "combined_major_destroyed_recall": (major + destroyed) / 2,
            "dangerous_false_negative_count": 50,
            "building_coverage": 0.95,
            "ignore_aware_mask_map50_95": 0.4,
            "ignore_aware_foreground_mean_iou": 0.8,
            "ignore_aware_dice": 0.88,
        },
    }


class Yolov8UavPhase10AggregationTests(unittest.TestCase):
    def payload(self):
        payload = {}
        for seed in SEEDS:
            payload[(BASELINE, seed)] = summary(BASELINE, seed, 0.50, 0.50, 0.70)
            payload[("resolution_160", seed)] = summary(
                "resolution_160", seed, 0.52, 0.47, 0.72
            )
            payload[("margin_10", seed)] = summary(
                "margin_10", seed, 0.49, 0.55, 0.72
            )
        return payload

    def test_advances_only_candidate_that_passes_every_screen_check(self):
        result = aggregate(self.payload())
        comparisons = {
            row["candidate"]: row for row in result["candidate_comparisons"]
        }
        self.assertTrue(comparisons["resolution_160"]["advances_to_five_seed_confirmation"])
        self.assertEqual(comparisons["resolution_160"]["decision"], "NEEDS FULL DATA")
        self.assertFalse(comparisons["margin_10"]["advances_to_five_seed_confirmation"])
        self.assertEqual(comparisons["margin_10"]["decision"], "REJECT")
        self.assertEqual(result["phase11_base"]["experiment"], "resolution_160")

    def test_recall_guardrail_blocks_candidate(self):
        payload = self.payload()
        for seed in SEEDS:
            payload[("resolution_160", seed)]["pooled_metrics"]["class_metrics"][
                "major damage"
            ]["recall"] = 0.44
        result = aggregate(payload)
        comparison = next(
            row
            for row in result["candidate_comparisons"]
            if row["candidate"] == "resolution_160"
        )
        self.assertFalse(comparison["screen_checks"]["mean_major_recall_drop_within_0p05"])
        self.assertFalse(comparison["advances_to_five_seed_confirmation"])

    def test_failed_leakage_check_blocks_candidate(self):
        payload = self.payload()
        bad = copy.deepcopy(payload[("resolution_160", 29)])
        bad["checks"]["zero_final_event_references"] = False
        payload[("resolution_160", 29)] = bad
        result = aggregate(payload)
        comparison = next(
            row
            for row in result["candidate_comparisons"]
            if row["candidate"] == "resolution_160"
        )
        self.assertFalse(
            comparison["screen_checks"][
                "geometry_validity_leakage_and_artifact_checks_pass"
            ]
        )

    def test_dangerous_recall_breaks_primary_tie_within_0p005(self):
        payload = self.payload()
        for seed in SEEDS:
            payload[("margin_10", seed)] = summary(
                "margin_10", seed, 0.518, 0.58, 0.76
            )
        result = aggregate(payload)
        self.assertEqual(result["phase11_base"]["experiment"], "margin_10")
        self.assertTrue(result["phase11_base"]["ethical_tie_break_used"])

    def test_requires_exactly_the_registered_candidates(self):
        payload = self.payload()
        del payload[(CANDIDATES[0], 43)]
        with self.assertRaises(KeyError):
            aggregate(payload)


if __name__ == "__main__":
    unittest.main()
