import unittest

import numpy as np
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from uavdamage.experiments.preprocessing import run_uav_a04_zoom_resolution_augmentation_experiment as a04
from uavdamage.experiments.preprocessing import run_uav_p04_classifier_experiment as base


class UAVA04TransformTests(unittest.TestCase):
    def test_factor_one_preserves_bounds(self):
        bounds = base.Bounds(10, 20, 109, 69)
        self.assertEqual(a04.centered_scaled_bounds(bounds, 1.0), bounds)

    def test_zoom_changes_size_without_independent_translation(self):
        bounds = base.Bounds(10, 20, 109, 69)
        zoomed = a04.centered_scaled_bounds(bounds, 2.0)
        self.assertEqual((zoomed.width, zoomed.height), (50, 25))
        self.assertAlmostEqual(
            (zoomed.min_x + zoomed.max_x) / 2,
            (bounds.min_x + bounds.max_x) / 2,
            delta=0.5,
        )
        self.assertAlmostEqual(
            (zoomed.min_y + zoomed.max_y) / 2,
            (bounds.min_y + bounds.max_y) / 2,
            delta=0.5,
        )

    def test_shared_draws_are_reproducible_across_nested_variants(self):
        mild = a04.parse_variant("zoom_5")
        wide = a04.parse_variant("zoom_20")
        mild_factors = a04.sampled_factors(mild, 17, 3, "sample-a")
        wide_factors = a04.sampled_factors(wide, 17, 3, "sample-a")
        self.assertEqual(mild_factors[2:], wide_factors[2:])
        self.assertAlmostEqual(
            (mild_factors[0] - 1.0) / 0.05,
            (wide_factors[0] - 1.0) / 0.20,
        )
        self.assertEqual(
            mild_factors,
            a04.sampled_factors(mild, 17, 3, "sample-a"),
        )

    def test_resolution_factor_stays_inside_frozen_range(self):
        variant = a04.parse_variant("resolution_75_100")
        for epoch in range(1, 20):
            _, factor, _, _ = a04.sampled_factors(
                variant, 29, epoch, "sample-b"
            )
            self.assertGreaterEqual(factor, 0.75)
            self.assertLessEqual(factor, 1.0)

    def test_renderer_restores_invalid_and_padding_pixels_to_black(self):
        data = np.full((4, 20, 20), 120, dtype=np.uint8)
        data[3] = 255
        data[3, 7:10, 7:10] = 0
        sample = base.Sample(
            sample_id="sample",
            building_id="building",
            record_index=0,
            event=base.EVENT_IAN,
            orthomosaic="memory",
            label="major damage",
            class_id=2,
            legacy_split="train",
            subset_names=(a04.SUBSET,),
            points=((5, 5), (14, 5), (14, 14), (5, 14)),
            base_bounds=base.Bounds(5, 5, 14, 14),
        )
        with MemoryFile() as memory:
            with memory.open(
                driver="GTiff",
                width=20,
                height=20,
                count=4,
                dtype="uint8",
                transform=from_origin(0, 20, 1, 1),
            ) as writer:
                writer.write(data)
            with memory.open() as source:
                image, diagnostics = a04.render_augmented_input(
                    sample, source, zoom_factor=1.0, resolution_factor=0.75
                )
        self.assertEqual(image.shape, (96, 96, 3))
        self.assertTrue(diagnostics["invalid_and_padding_are_black"])
        self.assertLess(diagnostics["low_resolution_width"], 96)


class UAVA04AuditGateTests(unittest.TestCase):
    @staticmethod
    def geometry_rows(retention=0.95):
        rows = []
        for label in ("major damage", "destroyed"):
            for index in range(10):
                rows.append(
                    {
                        "variant": "zoom_10",
                        "label": label,
                        "worst_polygon_retention": retention,
                        "invalid_and_padding_are_black": True,
                        "sample_id": f"{label}-{index}",
                    }
                )
        return rows

    def test_geometry_gate_passes_safe_population_and_severe_classes(self):
        gate = a04.geometry_gate_from_sample_rows(self.geometry_rows(), "zoom_10")
        self.assertTrue(gate["eligible_for_training"])

    def test_geometry_gate_rejects_any_building_below_floor(self):
        rows = self.geometry_rows()
        rows[0]["worst_polygon_retention"] = 0.79
        gate = a04.geometry_gate_from_sample_rows(rows, "zoom_10")
        self.assertFalse(gate["eligible_for_training"])
        self.assertFalse(gate["checks"]["minimum_retention_at_least_0p80"])

    def test_train_gsd_ratio_freezes_the_registered_resolution_range(self):
        rows = [
            {
                "x_resolution_m": 0.03,
                "y_resolution_m": 0.03,
                "projected": True,
                "linear_units": "metre",
            },
            {
                "x_resolution_m": 0.04,
                "y_resolution_m": 0.04,
                "projected": True,
                "linear_units": "metre",
            },
        ]
        gate = a04.resolution_gate_from_rows(rows)
        self.assertTrue(gate["eligible_for_training"])
        self.assertAlmostEqual(gate["best_to_worst_ratio"], 0.75)
        self.assertEqual(gate["minimum_bottleneck_long_side"], 72)

    def test_resolution_gate_blocks_non_metric_metadata(self):
        rows = [
            {
                "x_resolution_m": 0.03,
                "y_resolution_m": 0.03,
                "projected": False,
                "linear_units": "degree",
            },
            {
                "x_resolution_m": 0.04,
                "y_resolution_m": 0.04,
                "projected": False,
                "linear_units": "degree",
            },
        ]
        self.assertFalse(
            a04.resolution_gate_from_rows(rows)["eligible_for_training"]
        )


class UAVA04SelectionTests(unittest.TestCase):
    @staticmethod
    def paired(variant, primary=0.01, wins=2, major=-0.01, destroyed=-0.02):
        return [
            {
                "left_variant": variant,
                "metric": a04.PRIMARY_METRIC,
                "mean": primary,
                "paired_seed_wins": wins,
            },
            {
                "left_variant": variant,
                "metric": "equal_event_recall_major_damage",
                "mean": major,
                "paired_seed_wins": 2,
            },
            {
                "left_variant": variant,
                "metric": "equal_event_recall_destroyed",
                "mean": destroyed,
                "paired_seed_wins": 2,
            },
        ]

    def test_combined_is_conditional_on_zoom_and_resolution_passing(self):
        variants = (
            a04.parse_variant("none"),
            a04.parse_variant("zoom_10"),
            a04.parse_variant("resolution_75_100"),
        )
        paired = self.paired("zoom_10", primary=0.02) + self.paired(
            "resolution_75_100", primary=0.01
        )
        selection = a04.screen_selection(variants, paired)
        self.assertEqual(
            selection["conditional_combined_variant"],
            "combined_zoom_10_resolution",
        )

    def test_severe_recall_regression_blocks_candidate(self):
        variants = (
            a04.parse_variant("none"),
            a04.parse_variant("zoom_5"),
        )
        selection = a04.screen_selection(
            variants, self.paired("zoom_5", destroyed=-0.051)
        )
        self.assertEqual(selection["selected_variant"], "none")

    def test_one_screen_loss_makes_five_of_five_unreachable(self):
        selection = {"selected_variant": "zoom_5"}
        paired = self.paired("zoom_5", primary=0.01, wins=2)
        self.assertTrue(a04.irreversible_final_stop(selection, paired)["stop"])


if __name__ == "__main__":
    unittest.main()
