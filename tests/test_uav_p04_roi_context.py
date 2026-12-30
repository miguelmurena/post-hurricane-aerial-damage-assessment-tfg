import unittest

import numpy as np
from rasterio.io import MemoryFile

from uavdamage.reporting.analyze_uav_p04_roi_context import (
    Bounds,
    Sample,
    analyze_sample,
    expand_bounds,
    polygon_mask,
    validate_manifest_subsets,
)


class UavP04RoiContextTests(unittest.TestCase):
    def test_margin_is_added_to_each_corresponding_side(self):
        expanded = expand_bounds(
            Bounds(10, 20, 19, 39),
            margin_fraction=0.25,
            image_width=100,
            image_height=100,
        )

        self.assertEqual(expanded, Bounds(7, 15, 22, 44))

    def test_margin_is_clipped_to_raster(self):
        expanded = expand_bounds(
            Bounds(1, 2, 10, 11), margin_fraction=0.50, image_width=20, image_height=20,
        )

        self.assertEqual(expanded, Bounds(0, 0, 15, 16))

    def test_polygon_mask_uses_inclusive_pixel_bounds(self):
        mask = polygon_mask([(1, 1), (3, 1), (3, 3), (1, 3)], Bounds(0, 0, 4, 4),)

        self.assertEqual(mask.shape, (5, 5))
        self.assertEqual(int(mask.sum()), 9)

    def test_historical_subsets_are_nested_and_train_only(self):
        rows = []
        for index in range(207):
            rows.append(
                {
                    "id": f"sample-{index}",
                    "split": "train",
                    "in_train_10pct": str(index < 69),
                    "in_train_20pct": str(index < 138),
                    "in_train_30pct": "True",
                }
            )

        subsets = validate_manifest_subsets(rows)

        self.assertEqual(len(subsets["train_10pct"]), 69)
        self.assertEqual(len(subsets["train_20pct"]), 138)
        self.assertEqual(len(subsets["train_30pct"]), 207)
        self.assertTrue(subsets["train_10pct"] <= subsets["train_20pct"])

    def test_masked_variant_removes_context_but_preserves_building(self):
        raster = np.full((4, 12, 12), 100, dtype=np.uint8)
        raster[3] = 255
        raster[3, 4, 4] = 0
        raster[3, 3, 3] = 0

        sample = Sample(
            sample_id="sample-1",
            event="Hurricane Example",
            orthomosaic="example.tif",
            record_index=0,
            building_id="building-1",
            label="major damage",
            points=((4, 4), (6, 4), (6, 6), (4, 6)),
            base_bounds=Bounds(3, 3, 7, 7),
            subset_names=("train_10pct", "train_20pct", "train_30pct"),
        )

        with MemoryFile() as memory_file:
            with memory_file.open(
                driver="GTiff", width=12, height=12, count=4, dtype="uint8",
            ) as writer:
                writer.write(raster)
            with memory_file.open() as source:
                rows = analyze_sample(sample, source)

        by_variant = {row["variant"]: row for row in rows}
        bounding_box = by_variant["bounding_box"]
        masked = by_variant["masked_building"]

        self.assertEqual(
            bounding_box["valid_building_pixels"], masked["valid_building_pixels"],
        )
        self.assertGreater(
            bounding_box["retained_context_valid_pixels"], 0,
        )
        self.assertEqual(masked["retained_context_valid_pixels"], 0)
        self.assertLess(
            masked["visible_alpha_invalid_fraction_canvas"],
            bounding_box["visible_alpha_invalid_fraction_canvas"],
        )


if __name__ == "__main__":
    unittest.main()
