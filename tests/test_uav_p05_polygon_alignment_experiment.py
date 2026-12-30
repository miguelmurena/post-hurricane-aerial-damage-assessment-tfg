import unittest

from uavdamage.experiments.preprocessing import run_uav_p05_polygon_alignment_experiment as p05
from uavdamage.experiments.preprocessing import run_uav_p05_classifier_experiment as classifier


class UavP05PolygonAlignmentTests(unittest.TestCase):
    def test_nearest_adjustment_uses_polygon_distance_and_forward_direction(self):
        polygon = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
        adjustments = (
            p05.Adjustment(0, 100.0, 100.0, 110.0, 105.0),
            p05.Adjustment(1, 10.5, 5.0, 13.5, 1.0),
        )

        selected, distance, direct = p05.choose_nearest_adjustment(
            polygon, adjustments
        )
        corrected = p05.translate_polygon(polygon, selected.dx, selected.dy)

        self.assertEqual(selected.index, 1)
        self.assertAlmostEqual(distance, 0.5)
        self.assertTrue(direct)
        self.assertEqual(corrected[0], (3.0, -4.0))

    def test_translation_preserves_area_and_moves_centroid(self):
        polygon = ((0.0, 0.0), (8.0, 0.0), (8.0, 4.0), (0.0, 4.0))
        corrected = p05.translate_polygon(polygon, 3.0, -4.0)

        self.assertAlmostEqual(p05.polygon_area(polygon), 32.0)
        self.assertAlmostEqual(p05.polygon_area(corrected), 32.0)
        original_center = p05.polygon_centroid(polygon)
        corrected_center = p05.polygon_centroid(corrected)
        self.assertAlmostEqual(corrected_center[0] - original_center[0], 3.0)
        self.assertAlmostEqual(corrected_center[1] - original_center[1], -4.0)

    def test_containment_and_buffers_measure_recovered_area(self):
        corrected = ((2.0, 0.0), (12.0, 0.0), (12.0, 10.0), (2.0, 10.0))
        baseline = p05.p04.Bounds(0, 0, 9, 9)
        buffer = p05.p04.Bounds(0, 0, 12, 12)

        self.assertAlmostEqual(
            p05.polygon_containment_in_bounds(corrected, baseline), 0.8
        )
        self.assertAlmostEqual(
            p05.polygon_containment_in_bounds(corrected, buffer), 1.0
        )

    def test_approximate_iou_detects_partial_overlap(self):
        left = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
        right = ((5.0, 0.0), (15.0, 0.0), (15.0, 10.0), (5.0, 10.0))

        value = p05.approximate_polygon_iou(left, right, supersample=8)

        self.assertGreater(value, 0.32)
        self.assertLess(value, 0.35)

    def test_material_gate_protects_severe_classes(self):
        rows = []
        labels = ["no damage"] * 77 + ["minor damage"] * 72
        labels += ["major damage"] * 38 + ["destroyed"] * 20
        for index, label in enumerate(labels):
            rows.append(
                {
                    "label": label,
                    "affected_gt_1pct": label == "destroyed" and index % 2 == 0,
                    "severe_gt_10pct": False,
                }
            )

        result = p05.material_problem_gate(rows)

        self.assertTrue(result["material_problem"])
        self.assertTrue(
            result["conditions"]["destroyed_at_least_10pct_lose_gt_1pct"]
        )

    def test_buffer_selection_does_not_train_both_buffers(self):
        rows = []
        for index in range(20):
            rows.append(
                {
                    "affected_gt_1pct": True,
                    "recovered_5pct_ge_99pct": index < 10,
                    "recovered_10pct_ge_99pct": index < 19,
                }
            )

        result = p05.select_practical_buffer(rows)

        self.assertEqual(result["selected_buffer_fraction"], 0.10)
        self.assertEqual(result["selected_variant"], "original_buffer_10pct")

    def test_visual_selection_is_deterministic(self):
        rows = []
        labels = list(p05.p04.LABELS)
        for index in range(20):
            outside = index / 100.0
            rows.append(
                {
                    "sample_id": f"sample-{index:02d}",
                    "event": p05.p04.EVENT_IAN if index % 2 == 0 else p05.p04.EVENT_IDA,
                    "label": labels[index % len(labels)],
                    "centroid_displacement_pixels": float(index),
                    "corrected_outside_0pct_fraction": outside,
                    "affected_gt_1pct": outside > 0.01,
                    "recovered_5pct_ge_99pct": index < 12,
                    "recovered_10pct_ge_99pct": index < 18,
                }
            )

        first = p05.select_visual_samples(rows)
        second = p05.select_visual_samples(list(reversed(rows)))

        self.assertEqual(
            [row["sample_id"] for row in first],
            [row["sample_id"] for row in second],
        )
        self.assertEqual(len({row["sample_id"] for row in first}), len(first))


class UavP05ClassifierSelectionTests(unittest.TestCase):
    @staticmethod
    def synthetic_evidence(candidate, ci_low=0.01):
        run_rows = []
        for seed in classifier.INITIAL_SEEDS:
            run_rows.extend(
                [
                    {
                        "variant": classifier.BASELINE_ID,
                        "subset": "train_10pct",
                        "seed": seed,
                        classifier.PRIMARY_METRIC: 0.40,
                    },
                    {
                        "variant": candidate,
                        "subset": "train_10pct",
                        "seed": seed,
                        classifier.PRIMARY_METRIC: 0.43,
                    },
                ]
            )
        event_rows = []
        for event in (classifier.base.EVENT_IAN, classifier.base.EVENT_IDA):
            event_rows.extend(
                [
                    {
                        "phase": "train_10pct",
                        "variant": classifier.BASELINE_ID,
                        "event": event,
                        "macro_f1_mean": 0.40,
                    },
                    {
                        "phase": "train_10pct",
                        "variant": candidate,
                        "event": event,
                        "macro_f1_mean": 0.43,
                    },
                ]
            )
        paired_rows = []
        for metric, mean, low in (
            (classifier.PRIMARY_METRIC, 0.03, ci_low),
            ("equal_event_recall_major_damage", 0.01, -0.02),
            ("equal_event_recall_destroyed", 0.00, -0.03),
        ):
            paired_rows.append(
                {
                    "phase": "train_10pct",
                    "left_variant": candidate,
                    "metric": metric,
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": 0.05,
                }
            )
        return run_rows, event_rows, paired_rows

    def test_practical_candidate_passes_only_with_all_strict_checks(self):
        evidence = self.synthetic_evidence(classifier.BUFFER_ID)
        result = classifier.assess_candidate(
            classifier.BUFFER_ID,
            "train_10pct",
            *evidence,
            deployable=True,
        )

        self.assertTrue(result["passes_scientific_rule"])
        self.assertTrue(result["eligible_for_keep"])

    def test_oracle_cannot_be_eligible_for_keep(self):
        evidence = self.synthetic_evidence(classifier.CORRECTED_ID)
        result = classifier.assess_candidate(
            classifier.CORRECTED_ID,
            "train_10pct",
            *evidence,
            deployable=False,
        )

        self.assertTrue(result["passes_scientific_rule"])
        self.assertFalse(result["eligible_for_keep"])

    def test_ci_including_zero_blocks_confirmation(self):
        evidence = self.synthetic_evidence(classifier.BUFFER_ID, ci_low=-0.01)
        result = classifier.assess_candidate(
            classifier.BUFFER_ID,
            "train_10pct",
            *evidence,
            deployable=True,
        )

        self.assertFalse(result["passes_scientific_rule"])
        self.assertFalse(result["eligible_for_keep"])


if __name__ == "__main__":
    unittest.main()
