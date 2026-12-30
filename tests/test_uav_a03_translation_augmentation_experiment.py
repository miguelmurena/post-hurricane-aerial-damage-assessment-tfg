import unittest

from uavdamage.experiments.preprocessing import run_uav_a03_translation_augmentation_experiment as a03
from uavdamage.experiments.preprocessing import run_uav_p04_classifier_experiment as base


class UAVA03TranslationTests(unittest.TestCase):
    def test_shifted_bounds_keep_size(self):
        bounds = base.Bounds(10, 20, 109, 219)
        shifted = a03.shifted_bounds(bounds, dx=-7, dy=13)

        self.assertEqual(shifted.width, bounds.width)
        self.assertEqual(shifted.height, bounds.height)
        self.assertEqual((shifted.min_x, shifted.min_y), (3, 33))

    def test_shared_draw_is_reproducible_and_independent_of_intensity(self):
        bounds = base.Bounds(0, 0, 199, 99)
        two = a03.sampled_shift_pixels(
            bounds, a03.parse_variant("translation_2"), 17, 4, "sample-a"
        )
        ten = a03.sampled_shift_pixels(
            bounds, a03.parse_variant("translation_10"), 17, 4, "sample-a"
        )
        repeated = a03.sampled_shift_pixels(
            bounds, a03.parse_variant("translation_2"), 17, 4, "sample-a"
        )

        self.assertEqual(two, repeated)
        self.assertEqual(two[2:], ten[2:])
        self.assertLessEqual(abs(two[0]), 4)
        self.assertLessEqual(abs(two[1]), 2)
        self.assertLessEqual(abs(ten[0]), 20)
        self.assertLessEqual(abs(ten[1]), 10)

    def test_audit_uses_eight_fixed_directions(self):
        bounds = base.Bounds(0, 0, 99, 199)
        offsets = a03.audit_offsets(bounds, a03.parse_variant("translation_5"))

        self.assertEqual(len(offsets), 8)
        self.assertEqual({name for name, _, _ in offsets}, {
            "left", "right", "up", "down", "upper_left", "upper_right",
            "lower_left", "lower_right",
        })
        self.assertIn(("lower_right", 5, 10), offsets)

    def test_registered_crop_jitter_is_not_a_translation_variant(self):
        with self.assertRaises(ValueError):
            a03.parse_variant("roi_90")


class UAVA03GeometryGateTests(unittest.TestCase):
    @staticmethod
    def rows(default_retention=0.92):
        rows = []
        labels = (
            ["major damage"] * 20
            + ["destroyed"] * 20
            + ["no damage"] * 80
            + ["minor damage"] * 80
        )
        for index, label in enumerate(labels):
            rows.append(
                {
                    "variant": "translation_5",
                    "sample_id": f"sample-{index}",
                    "label": label,
                    "worst_polygon_retention": default_retention,
                    "invalid_and_padding_are_black": True,
                }
            )
        return rows

    def test_gate_passes_safe_population_and_severe_classes(self):
        result = a03.geometry_gate_from_sample_rows(self.rows(), "translation_5")

        self.assertTrue(result["eligible_for_training"])
        self.assertEqual(result["decision"], "PASS")

    def test_gate_rejects_any_building_below_floor(self):
        rows = self.rows()
        rows[0]["worst_polygon_retention"] = 0.79

        result = a03.geometry_gate_from_sample_rows(rows, "translation_5")

        self.assertFalse(result["eligible_for_training"])
        self.assertFalse(result["checks"]["minimum_retention_at_least_0p80"])

    def test_gate_rejects_severe_class_failure(self):
        rows = self.rows()
        for row in rows[:3]:
            row["worst_polygon_retention"] = 0.89

        result = a03.geometry_gate_from_sample_rows(rows, "translation_5")

        self.assertFalse(result["eligible_for_training"])
        self.assertFalse(
            result["checks"]["major_damage_pass_rate_at_least_0p90"]
        )


class UAVA03SelectionTests(unittest.TestCase):
    @staticmethod
    def paired(primary=0.01, wins=2, major=-0.01, destroyed=-0.02):
        return [
            {
                "left_variant": "translation_2",
                "metric": a03.PRIMARY_METRIC,
                "mean": primary,
                "paired_seed_wins": wins,
            },
            {
                "left_variant": "translation_2",
                "metric": "equal_event_recall_major_damage",
                "mean": major,
            },
            {
                "left_variant": "translation_2",
                "metric": "equal_event_recall_destroyed",
                "mean": destroyed,
            },
        ]

    def test_screen_selects_safe_positive_candidate(self):
        variants = (
            a03.parse_variant("none"),
            a03.parse_variant("translation_2"),
        )

        result = a03.screen_selection(variants, self.paired())

        self.assertEqual(result["selected_variant"], "translation_2")

    def test_screen_blocks_severe_recall_regression(self):
        variants = (
            a03.parse_variant("none"),
            a03.parse_variant("translation_2"),
        )

        result = a03.screen_selection(
            variants, self.paired(destroyed=-0.051)
        )

        self.assertEqual(result["selected_variant"], "none")

    def test_irreversible_stop_avoids_non_decisive_extension(self):
        selection = {
            "selected_variant": "translation_2",
        }

        result = a03.irreversible_final_stop(selection, self.paired(wins=2))

        self.assertTrue(result["stop"])
        self.assertEqual(result["screen_seed_wins"], 2)

    def test_extension_remains_possible_after_three_screen_wins(self):
        selection = {
            "selected_variant": "translation_2",
        }

        result = a03.irreversible_final_stop(selection, self.paired(wins=3))

        self.assertFalse(result["stop"])


if __name__ == "__main__":
    unittest.main()
