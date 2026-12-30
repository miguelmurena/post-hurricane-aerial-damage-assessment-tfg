import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rasterio.io import MemoryFile

from uavdamage.experiments.preprocessing.run_uav_p04_classifier_experiment import (
    Bounds,
    Sample,
    SmallDamageCNN,
    Variant,
    aggregate_roi_diagnostics,
    choose_empirical_best,
    equal_direction_seed_rows,
    expand_bounds,
    model_initialization_hash,
    render_model_input_with_diagnostics,
    seed_everything,
    selected_json_array_records,
)


class UavP04ClassifierExperimentTests(unittest.TestCase):
    def test_margin_adds_percentage_to_each_corresponding_side(self):
        expanded = expand_bounds(
            Bounds(10, 20, 19, 39),
            margin_fraction=0.25,
            image_width=100,
            image_height=100,
        )

        self.assertEqual(expanded, Bounds(7, 15, 22, 44))

    def test_masked_control_hides_context_and_retains_building(self):
        raster = np.full((4, 12, 12), 100, dtype=np.uint8)
        raster[3] = 255
        sample = Sample(
            sample_id="sample-1",
            building_id="building-1",
            record_index=0,
            event="Hurricane Example",
            orthomosaic="example.tif",
            label="major damage",
            class_id=2,
            legacy_split="train",
            subset_names=("train_10pct", "train_20pct", "train_30pct"),
            points=((4, 4), (6, 4), (6, 6), (4, 6)),
            base_bounds=Bounds(3, 3, 7, 7),
        )

        with MemoryFile() as memory_file:
            with memory_file.open(
                driver="GTiff", width=12, height=12, count=4, dtype="uint8"
            ) as writer:
                writer.write(raster)
            with memory_file.open() as source:
                _, bbox = render_model_input_with_diagnostics(
                    sample,
                    Variant("margin_0", "0%", 0.0, False),
                    source,
                    32,
                )
                _, masked = render_model_input_with_diagnostics(
                    sample,
                    Variant("masked_building", "Masked", None, True),
                    source,
                    32,
                )

        self.assertEqual(
            bbox["valid_building_pixels"], masked["valid_building_pixels"]
        )
        self.assertGreater(bbox["visible_context_pixels"], 0)
        self.assertEqual(masked["visible_context_pixels"], 0)

    def test_equal_direction_average_does_not_weight_larger_event(self):
        rows = []
        for direction, value in (("ian_to_ida", 0.2), ("ida_to_ian", 0.8)):
            row = {
                "variant": "margin_0",
                "subset": "train_10pct",
                "direction": direction,
                "seed": 17,
            }
            for metric in (
                "macro_f1",
                "weighted_f1",
                "balanced_accuracy",
                "precision_no_damage",
                "recall_no_damage",
                "f1_no_damage",
                "precision_minor_damage",
                "recall_minor_damage",
                "f1_minor_damage",
                "precision_major_damage",
                "recall_major_damage",
                "f1_major_damage",
                "precision_destroyed",
                "recall_destroyed",
                "f1_destroyed",
                "multiclass_brier",
                "ece_10bin",
            ):
                row[metric] = value
            rows.append(row)

        combined = equal_direction_seed_rows(rows, {"margin_0"}, {17})

        self.assertEqual(len(combined), 1)
        self.assertAlmostEqual(combined[0]["macro_f1"], 0.5)

    def test_tie_rule_uses_paired_ci_and_prefers_smaller_margin(self):
        variants = {
            "margin_0": Variant("margin_0", "0%", 0.0, False),
            "margin_5": Variant("margin_5", "+5%", 0.05, False),
            "masked_building": Variant(
                "masked_building", "Masked", None, True
            ),
        }
        aggregate_rows = []
        seed_rows = []
        differences = (-0.02, 0.0, 0.01, -0.01, 0.02)
        for subset in ("train_10pct", "train_20pct", "train_30pct"):
            aggregate_rows.extend(
                [
                    {
                        "variant": "margin_0",
                        "subset": subset,
                        "macro_f1_mean": 0.50,
                        "recall_major_damage_mean": 0.50,
                        "recall_destroyed_mean": 0.50,
                    },
                    {
                        "variant": "margin_5",
                        "subset": subset,
                        "macro_f1_mean": 0.51,
                        "recall_major_damage_mean": 0.50,
                        "recall_destroyed_mean": 0.50,
                    },
                    {
                        "variant": "masked_building",
                        "subset": subset,
                        "macro_f1_mean": 0.49,
                        "recall_major_damage_mean": 0.50,
                        "recall_destroyed_mean": 0.50,
                    },
                ]
            )
            for seed, difference in enumerate(differences):
                seed_rows.append(
                    {
                        "variant": "margin_5",
                        "subset": subset,
                        "seed": seed,
                        "macro_f1": 0.51,
                    }
                )
                seed_rows.append(
                    {
                        "variant": "margin_0",
                        "subset": subset,
                        "seed": seed,
                        "macro_f1": 0.51 + difference,
                    }
                )

        selected = choose_empirical_best(
            aggregate_rows, seed_rows, variants
        )

        self.assertEqual(
            selected["train_30pct"]["raw_best_variant"], "margin_5"
        )
        self.assertEqual(
            selected["train_30pct"][
                "selected_variant_after_guardrail_and_tie_rule"
            ],
            "margin_0",
        )

    def test_equal_event_roi_summary_is_not_sample_count_weighted(self):
        rows = []
        for event, values in (("Hurricane Ian", (1.0, 1.0)), ("Hurricane Ida", (0.0,))):
            for value in values:
                row = {"variant": "margin_0", "event": event}
                for field in (
                    "roi_area_source_pixels",
                    "valid_building_fraction_canvas",
                    "visible_context_fraction_canvas",
                    "alpha_invalid_fraction_roi",
                    "visible_alpha_invalid_fraction_canvas",
                    "square_padding_fraction_canvas",
                    "building_alpha_invalid_fraction",
                ):
                    row[field] = value
                rows.append(row)

        summary = aggregate_roi_diagnostics(rows)
        equal_event = next(
            row for row in summary if row["event"] == "equal_event_mean"
        )

        self.assertAlmostEqual(
            equal_event["valid_building_fraction_canvas_mean"], 0.5
        )

    def test_minority_recall_guardrail_disqualifies_raw_macro_f1_winner(self):
        variants = {
            "margin_0": Variant("margin_0", "0%", 0.0, False),
            "margin_5": Variant("margin_5", "+5%", 0.05, False),
            "masked_building": Variant(
                "masked_building", "Masked", None, True
            ),
        }
        rows = []
        for subset in ("train_10pct", "train_20pct", "train_30pct"):
            rows.extend(
                [
                    {
                        "variant": "margin_0",
                        "subset": subset,
                        "macro_f1_mean": 0.50,
                        "recall_major_damage_mean": 0.50,
                        "recall_destroyed_mean": 0.50,
                    },
                    {
                        "variant": "margin_5",
                        "subset": subset,
                        "macro_f1_mean": 0.55,
                        "recall_major_damage_mean": 0.40,
                        "recall_destroyed_mean": 0.60,
                    },
                    {
                        "variant": "masked_building",
                        "subset": subset,
                        "macro_f1_mean": 0.49,
                        "recall_major_damage_mean": 0.50,
                        "recall_destroyed_mean": 0.50,
                    },
                ]
            )

        selected = choose_empirical_best(rows, [], variants)

        self.assertEqual(
            selected["train_30pct"]["raw_best_variant"], "margin_5"
        )
        self.assertFalse(
            selected["train_30pct"][
                "raw_best_minority_recall_guardrail_passed"
            ]
        )
        self.assertEqual(
            selected["train_30pct"][
                "selected_variant_after_guardrail_and_tie_rule"
            ],
            "margin_0",
        )

    def test_same_seed_recreates_same_initial_weights(self):
        seed_everything(17)
        first = model_initialization_hash(SmallDamageCNN())
        seed_everything(17)
        second = model_initialization_hash(SmallDamageCNN())

        self.assertEqual(first, second)

    def test_annotation_reader_decodes_only_requested_records(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            path.write_text(
                '[{"id": 0}, {not valid json}, {"id": 2}]',
                encoding="utf-8",
            )

            selected = selected_json_array_records(path, {0, 2})

        self.assertEqual(selected, {0: {"id": 0}, 2: {"id": 2}})


if __name__ == "__main__":
    unittest.main()
