import unittest

import numpy as np

from uavdamage.experiments.preprocessing import run_uav_a02_photometric_augmentation_experiment as a02
from uavdamage.experiments.preprocessing import run_uav_p04_classifier_experiment as base


class UAVA02TransformTests(unittest.TestCase):
    def setUp(self):
        values = np.arange(96 * 96 * 3, dtype=np.uint32).reshape(96, 96, 3)
        self.image = (values % 251 + 1).astype(np.uint8)
        self.mask = np.ones((96, 96), dtype=np.bool_)
        self.mask[:8, :] = False
        self.image[~self.mask] = 0

    def test_none_is_byte_identical(self):
        transformed, trace = a02.apply_photometric(
            self.image, self.mask, a02.parse_variant("none"), 17, 1, "sample"
        )

        self.assertTrue(np.array_equal(transformed, self.image))
        self.assertFalse(trace["appearance_changed"])

    def test_augmentation_is_reproducible_without_global_rng(self):
        variant = a02.parse_variant("brightness_contrast_gamma_saturation")
        first, first_trace = a02.apply_photometric(
            self.image, self.mask, variant, 17, 3, "sample-1"
        )
        np.random.seed(999)
        second, second_trace = a02.apply_photometric(
            self.image, self.mask, variant, 17, 3, "sample-1"
        )

        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(first_trace, second_trace)

    def test_nested_variants_share_parameter_draws(self):
        brightness = a02.sampled_parameters(
            a02.parse_variant("brightness"), 29, 4, "sample-2"
        )
        full = a02.sampled_parameters(
            a02.parse_variant("brightness_contrast_gamma_saturation"),
            29,
            4,
            "sample-2",
        )

        self.assertEqual(brightness["brightness"], full["brightness"])
        self.assertEqual(brightness["contrast"], 1.0)
        self.assertNotEqual(full["contrast"], 1.0)

    def test_invalid_and_padding_pixels_remain_black(self):
        transformed, trace = a02.apply_photometric(
            self.image,
            self.mask,
            a02.parse_variant("brightness_contrast_gamma_saturation"),
            43,
            25,
            "sample-3",
        )

        self.assertTrue(np.all(transformed[~self.mask] == 0))
        self.assertTrue(trace["invalid_pixels_preserved"])

    def test_valid_black_pixel_is_not_treated_as_invalid(self):
        image = self.image.copy()
        image[20, 20] = 0
        transformed, _ = a02.apply_photometric(
            image,
            self.mask,
            a02.parse_variant("brightness_contrast"),
            17,
            2,
            "sample-4",
        )

        self.assertTrue(self.mask[20, 20])
        self.assertFalse(np.array_equal(transformed[20, 20], image[20, 20]))

    def test_parser_rejects_unregistered_variant(self):
        with self.assertRaises(ValueError):
            a02.parse_variant("brightness_50pct")


class UAVA02SelectionTests(unittest.TestCase):
    @staticmethod
    def paired(candidate, primary, wins=2, major=0.0, destroyed=0.0, ci_low=-0.01):
        rows = []
        for metric, mean, lower in (
            (a02.PRIMARY_METRIC, primary, ci_low),
            ("equal_event_recall_major_damage", major, -0.02),
            ("equal_event_recall_destroyed", destroyed, -0.02),
        ):
            rows.append(
                {
                    "left_variant": candidate,
                    "right_variant": a02.BASELINE_ID,
                    "metric": metric,
                    "mean": mean,
                    "ci95_low": lower,
                    "ci95_high": 0.05,
                    "paired_seed_wins": wins,
                }
            )
        return rows

    def test_screen_selects_largest_safe_improvement(self):
        variants = [
            a02.parse_variant("none"),
            a02.parse_variant("brightness"),
            a02.parse_variant("brightness_contrast"),
        ]
        paired = self.paired("brightness", 0.01) + self.paired(
            "brightness_contrast", 0.03
        )

        result = a02.screen_selection(variants, paired)

        self.assertEqual(result["selected_variant"], "brightness_contrast")

    def test_screen_blocks_severe_class_regression(self):
        variants = [
            a02.parse_variant("none"),
            a02.parse_variant("brightness_contrast"),
        ]

        result = a02.screen_selection(
            variants,
            self.paired("brightness_contrast", 0.04, destroyed=-0.06),
        )

        self.assertEqual(result["selected_variant"], a02.BASELINE_ID)

    def test_confirmation_requires_every_preregistered_condition(self):
        finalist = a02.parse_variant("brightness_contrast")
        paired = self.paired(
            "brightness_contrast", 0.04, wins=5, ci_low=0.01
        )
        runs = []
        for seed in a02.CONFIRMATION_SEEDS:
            runs.extend(
                [
                    {"variant": "none", "seed": seed, a02.PRIMARY_METRIC: 0.40},
                    {
                        "variant": "brightness_contrast",
                        "seed": seed,
                        a02.PRIMARY_METRIC: 0.44,
                    },
                ]
            )
        events = [
            {"variant": variant, "event": event, "macro_f1_mean": value}
            for event in (base.EVENT_IAN, base.EVENT_IDA)
            for variant, value in (
                ("none", 0.40),
                ("brightness_contrast", 0.44),
            )
        ]

        result = a02.confirmation_decision(finalist, runs, paired, events)

        self.assertEqual(result["decision"], "KEEP")


if __name__ == "__main__":
    unittest.main()
