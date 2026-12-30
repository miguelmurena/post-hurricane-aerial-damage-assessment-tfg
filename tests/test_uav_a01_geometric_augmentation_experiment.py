import unittest

import numpy as np

from uavdamage.experiments.preprocessing import run_uav_a01_geometric_augmentation_experiment as a01
from uavdamage.experiments.preprocessing import run_uav_p04_classifier_experiment as base


class UAVA01TransformTests(unittest.TestCase):
    def test_horizontal_flip_is_exact_pixel_reordering(self):
        image = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)

        transformed = a01.apply_exact_state(image, "hflip", 1)

        self.assertTrue(np.array_equal(transformed, image[:, ::-1]))
        self.assertTrue(transformed.flags.c_contiguous)

    def test_d4_has_eight_distinct_states_for_asymmetric_input(self):
        image = np.arange(25, dtype=np.uint8).reshape(5, 5)

        states = [a01.apply_exact_state(image, "d4", state) for state in range(8)]

        self.assertEqual(len({state.tobytes() for state in states}), 8)
        self.assertTrue(all(state.dtype == image.dtype for state in states))

    def test_augmentation_is_reproducible_without_using_global_rng(self):
        image = np.arange(96 * 96 * 3, dtype=np.uint16).reshape(96, 96, 3)
        image = (image % 256).astype(np.uint8)
        variant = a01.parse_variant("rot15_from_d4")

        first_image, first_trace = a01.augment_image(image, variant, 17, 3, "sample-1")
        np.random.seed(999)
        second_image, second_trace = a01.augment_image(
            image, variant, 17, 3, "sample-1"
        )

        self.assertTrue(np.array_equal(first_image, second_image))
        self.assertEqual(first_trace, second_trace)
        self.assertEqual(first_image.shape, (96, 96, 3))
        self.assertEqual(first_image.dtype, np.uint8)

    def test_continuous_rotation_preserves_canvas_and_black_fills_corners(self):
        image = np.full((96, 96, 3), 200, dtype=np.uint8)

        rotated = a01.rotate_continuous(image, 40)

        self.assertEqual(rotated.shape, image.shape)
        self.assertTrue(np.array_equal(rotated[0, 0], np.zeros(3, dtype=np.uint8)))

    def test_none_variant_never_changes_training_image(self):
        image = np.arange(96 * 96 * 3, dtype=np.uint16).reshape(96, 96, 3)
        image = (image % 256).astype(np.uint8)

        transformed, trace = a01.augment_image(
            image, a01.parse_variant("none"), 43, 25, "sample-2"
        )

        self.assertTrue(np.array_equal(transformed, image))
        self.assertFalse(trace["exact_changed"])
        self.assertFalse(trace["continuous_applied"])

    def test_variant_parser_rejects_unregistered_combinations(self):
        with self.assertRaises(ValueError):
            a01.parse_variant("rot25_from_d4")


class UAVA01SelectionTests(unittest.TestCase):
    @staticmethod
    def paired(candidate, primary, wins=2, major=0.0, destroyed=0.0, ci_low=-0.01):
        rows = []
        for metric, mean, lower in (
            (a01.PRIMARY_METRIC, primary, ci_low),
            ("equal_event_recall_major_damage", major, -0.02),
            ("equal_event_recall_destroyed", destroyed, -0.02),
        ):
            rows.append(
                {
                    "left_variant": candidate,
                    "right_variant": a01.BASELINE_ID,
                    "metric": metric,
                    "mean": mean,
                    "ci95_low": lower,
                    "ci95_high": 0.05,
                    "paired_seed_wins": wins,
                }
            )
        return rows

    def test_screen_selects_largest_safe_paired_improvement(self):
        variants = [
            a01.parse_variant("none"),
            a01.parse_variant("hflip"),
            a01.parse_variant("d4"),
        ]
        paired = self.paired("hflip", 0.01) + self.paired("d4", 0.03)

        result = a01.screen_selection(variants, paired)

        self.assertEqual(result["selected_variant"], "d4")

    def test_screen_blocks_severe_class_regression(self):
        variants = [a01.parse_variant("none"), a01.parse_variant("d4")]

        result = a01.screen_selection(
            variants, self.paired("d4", 0.04, destroyed=-0.06)
        )

        self.assertEqual(result["selected_variant"], a01.BASELINE_ID)

    def test_confirmation_requires_every_preregistered_condition(self):
        finalist = a01.parse_variant("d4")
        paired = self.paired("d4", 0.04, wins=5, ci_low=0.01)
        runs = []
        for seed in a01.CONFIRMATION_SEEDS:
            runs.extend(
                [
                    {"variant": "none", "seed": seed, a01.PRIMARY_METRIC: 0.40},
                    {"variant": "d4", "seed": seed, a01.PRIMARY_METRIC: 0.44},
                ]
            )
        events = [
            {"variant": variant, "event": event, "macro_f1_mean": value}
            for event in (base.EVENT_IAN, base.EVENT_IDA)
            for variant, value in (("none", 0.40), ("d4", 0.44))
        ]

        result = a01.confirmation_decision(finalist, runs, paired, events)

        self.assertEqual(result["decision"], "KEEP")

    def test_confirmation_rejects_when_interval_crosses_zero(self):
        finalist = a01.parse_variant("d4")
        paired = self.paired("d4", 0.04, wins=5, ci_low=-0.01)
        runs = []
        for seed in a01.CONFIRMATION_SEEDS:
            runs.extend(
                [
                    {"variant": "none", "seed": seed, a01.PRIMARY_METRIC: 0.40},
                    {"variant": "d4", "seed": seed, a01.PRIMARY_METRIC: 0.44},
                ]
            )
        events = [
            {"variant": variant, "event": event, "macro_f1_mean": value}
            for event in (base.EVENT_IAN, base.EVENT_IDA)
            for variant, value in (("none", 0.40), ("d4", 0.44))
        ]

        result = a01.confirmation_decision(finalist, runs, paired, events)

        self.assertEqual(result["decision"], "REJECT")
        self.assertEqual(result["selected_variant"], "none")


if __name__ == "__main__":
    unittest.main()
