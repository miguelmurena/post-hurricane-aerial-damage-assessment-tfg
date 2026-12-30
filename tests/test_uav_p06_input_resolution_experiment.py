import tempfile
import unittest
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.io import MemoryFile

from uavdamage.experiments.preprocessing import run_uav_p04_classifier_experiment as base
from uavdamage.experiments.preprocessing import run_uav_p06_input_resolution_experiment as p06


def sample(
    sample_id="sample-1", label="no damage", width=400, height=200, role="train",
):
    return base.Sample(
        sample_id=sample_id,
        building_id=f"building-{sample_id}",
        record_index=0,
        event=base.EVENT_IAN,
        orthomosaic=base.ORTHOMOSAIC_IAN,
        label=label,
        class_id=base.LABEL_TO_ID[label],
        legacy_split=role,
        subset_names=(p06.SUBSET,) if role == "train" else (),
        points=((0, 0), (width - 1, 0), (width - 1, height - 1)),
        base_bounds=base.Bounds(0, 0, width - 1, height - 1),
    )


class UAVP06GeometryTests(unittest.TestCase):
    def test_preserved_aspect_ratio_uses_symmetric_square_canvas_dimensions(self):
        variant = p06.parse_variant("size_256_pad_bilinear")

        width, height = p06.output_dimensions(sample().base_bounds, variant)

        self.assertEqual((width, height), (256, 128))

    def test_stretch_fills_square_and_is_explicit(self):
        variant = p06.parse_variant("size_256_stretch_bilinear")

        self.assertEqual(
            p06.output_dimensions(sample().base_bounds, variant), (256, 256)
        )

    def test_area_is_used_only_for_downsampling(self):
        downsample = p06.parse_variant("size_256_pad_area")
        upsample = p06.parse_variant("size_768_pad_area")

        self.assertEqual(
            p06.rgb_resampling(sample(width=400, height=200).base_bounds, downsample),
            rasterio.enums.Resampling.average,
        )
        self.assertEqual(
            p06.rgb_resampling(sample(width=400, height=200).base_bounds, upsample),
            rasterio.enums.Resampling.bilinear,
        )

    def test_area_stretch_combination_is_rejected(self):
        with self.assertRaises(ValueError):
            p06.parse_variant("size_256_stretch_area")

    def test_render_preserves_alpha_black_fill_and_padding(self):
        image = np.full((4, 2, 4), 100, dtype=np.uint8)
        image[3] = 255
        image[3, 0, 1] = 0
        memory_file = MemoryFile()
        with memory_file.open(
            driver="GTiff", height=2, width=4, count=4, dtype="uint8",
        ) as dataset:
            dataset.write(image)
        with memory_file.open() as dataset:
            rendered, diagnostics = p06.render_input(
                sample(width=4, height=2),
                p06.parse_variant("size_4_pad_bilinear")
                if 4 in p06.ALLOWED_SIZES
                else p06.InputVariant("test", 4, "pad", "bilinear"),
                dataset,
            )

        self.assertEqual(rendered.shape, (4, 4, 3))
        self.assertTrue(np.array_equal(rendered[1, 1], np.zeros(3, dtype=np.uint8)))
        self.assertTrue(np.array_equal(rendered[0], np.zeros((4, 3), dtype=np.uint8)))
        self.assertEqual(diagnostics["effective_rgb_resampling"], "bilinear")

    def test_geometry_audit_uses_train_only(self):
        samples = [sample("train"), sample("eval", role="evaluation")]

        rows = p06.geometry_audit_rows(samples)

        self.assertEqual(len(rows), len(p06.ALLOWED_SIZES))
        self.assertEqual({row["sample_id"] for row in rows}, {"train"})

    def test_training_blocks_1024_after_data_content_audit(self):
        args = SimpleNamespace(
            batch_size=16,
            learning_rate=1e-3,
            weight_decay=1e-4,
            dropout=0.20,
            output_dir=Path(tempfile.mkdtemp()),
        )

        with self.assertRaises(ValueError):
            p06.validate_training_configuration(
                args,
                "feasibility",
                [p06.parse_variant("size_1024_pad_bilinear")],
                (17,),
                1,
            )

    def test_immaterial_area_comparison_is_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            (output_dir / "audit_summary.json").write_text(
                json.dumps(
                    {
                        "geometry_summary": [
                            {"input_size": 96, "downsampled_pct": 100.0},
                            {"input_size": 768, "downsampled_pct": 6.28},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                batch_size=16,
                learning_rate=1e-3,
                weight_decay=1e-4,
                dropout=0.20,
                output_dir=output_dir,
            )
            variants = [
                p06.parse_variant(p06.BASELINE_ID),
                p06.parse_variant("size_768_pad_area"),
            ]

            with self.assertRaises(ValueError):
                p06.validate_training_configuration(
                    args, "finalist_confirmation", variants, p06.CONFIRMATION_SEEDS, 25,
                )


class UAVP06SelectionTests(unittest.TestCase):
    @staticmethod
    def paired(candidate, primary, major=0.0, destroyed=0.0, ci_low=-0.01):
        rows = []
        for metric, mean, lower in (
            (p06.PRIMARY_METRIC, primary, ci_low),
            ("equal_event_recall_major_damage", major, -0.02),
            ("equal_event_recall_destroyed", destroyed, -0.02),
        ):
            rows.append(
                {
                    "left_variant": candidate,
                    "right_variant": p06.BASELINE_ID,
                    "metric": metric,
                    "mean": mean,
                    "ci95_low": lower,
                    "ci95_high": 0.05,
                }
            )
        return rows

    def test_screen_promotes_at_most_two_positive_safe_sizes(self):
        variants = [
            p06.parse_variant(p06.BASELINE_ID),
            p06.parse_variant("size_256_pad_bilinear"),
            p06.parse_variant("size_384_pad_bilinear"),
            p06.parse_variant("size_512_pad_bilinear"),
        ]
        paired = []
        paired += self.paired("size_256_pad_bilinear", 0.01)
        paired += self.paired("size_384_pad_bilinear", 0.03)
        paired += self.paired("size_512_pad_bilinear", 0.02)

        result = p06.select_screen_finalists(variants, paired)

        self.assertEqual(
            result["promoted_variants"],
            ["size_384_pad_bilinear", "size_512_pad_bilinear"],
        )

    def test_screen_stops_when_no_larger_size_improves(self):
        variants = [
            p06.parse_variant(p06.BASELINE_ID),
            p06.parse_variant("size_256_pad_bilinear"),
        ]

        result = p06.select_screen_finalists(
            variants, self.paired("size_256_pad_bilinear", -0.01)
        )

        self.assertEqual(result["decision"], "STOP_AND_RETAIN_96")

    def test_screen_blocks_severe_class_regression(self):
        variants = [
            p06.parse_variant(p06.BASELINE_ID),
            p06.parse_variant("size_256_pad_bilinear"),
        ]

        result = p06.select_screen_finalists(
            variants, self.paired("size_256_pad_bilinear", 0.04, destroyed=-0.06),
        )

        self.assertEqual(result["promoted_variants"], [])

    def test_confirmation_requires_every_preregistered_check(self):
        candidate = "size_256_pad_bilinear"
        variants = [p06.parse_variant(p06.BASELINE_ID), p06.parse_variant(candidate)]
        paired = self.paired(candidate, 0.04, ci_low=0.01)
        run_rows = []
        for seed in p06.CONFIRMATION_SEEDS:
            run_rows.extend(
                [
                    {
                        "variant": p06.BASELINE_ID,
                        "seed": seed,
                        p06.PRIMARY_METRIC: 0.40,
                    },
                    {"variant": candidate, "seed": seed, p06.PRIMARY_METRIC: 0.44,},
                ]
            )
        event_rows = []
        for event in (base.EVENT_IAN, base.EVENT_IDA):
            event_rows.extend(
                [
                    {"variant": p06.BASELINE_ID, "event": event, "macro_f1_mean": 0.40},
                    {"variant": candidate, "event": event, "macro_f1_mean": 0.44},
                ]
            )

        result = p06.select_confirmed_result(variants, run_rows, paired, event_rows)

        self.assertEqual(result["selected_variant"], candidate)

    def test_confirmation_retains_baseline_when_ci_crosses_zero(self):
        candidate = "size_256_pad_bilinear"
        variants = [p06.parse_variant(p06.BASELINE_ID), p06.parse_variant(candidate)]
        paired = self.paired(candidate, 0.04, ci_low=-0.01)
        run_rows = []
        for seed in p06.CONFIRMATION_SEEDS:
            run_rows.extend(
                [
                    {
                        "variant": p06.BASELINE_ID,
                        "seed": seed,
                        p06.PRIMARY_METRIC: 0.40,
                    },
                    {"variant": candidate, "seed": seed, p06.PRIMARY_METRIC: 0.44},
                ]
            )
        event_rows = [
            {"variant": variant, "event": event, "macro_f1_mean": value}
            for event in (base.EVENT_IAN, base.EVENT_IDA)
            for variant, value in ((p06.BASELINE_ID, 0.40), (candidate, 0.44))
        ]

        result = p06.select_confirmed_result(variants, run_rows, paired, event_rows)

        self.assertEqual(result["selected_variant"], p06.BASELINE_ID)

    def test_final_screen_decision_keeps_96_without_promoted_candidate(self):
        handoff = {
            "selection": {"decision": "STOP_AND_RETAIN_96", "promoted_variants": [],},
            "variants": [
                {"variant_id": p06.BASELINE_ID},
                {"variant_id": "size_256_pad_bilinear"},
            ],
        }

        result = p06.final_screen_decision(handoff)

        self.assertEqual(result["decision"], "KEEP")
        self.assertEqual(result["selected_variant"], p06.BASELINE_ID)
        self.assertFalse(result["additional_training_required"])
        self.assertEqual(result["rejected_as_replacements"], ["size_256_pad_bilinear"])

    def test_final_screen_decision_refuses_to_stop_after_promotion(self):
        handoff = {
            "selection": {
                "decision": "CONTINUE",
                "promoted_variants": ["size_256_pad_bilinear"],
            },
            "variants": [
                {"variant_id": p06.BASELINE_ID},
                {"variant_id": "size_256_pad_bilinear"},
            ],
        }

        with self.assertRaises(ValueError):
            p06.final_screen_decision(handoff)


if __name__ == "__main__":
    unittest.main()
