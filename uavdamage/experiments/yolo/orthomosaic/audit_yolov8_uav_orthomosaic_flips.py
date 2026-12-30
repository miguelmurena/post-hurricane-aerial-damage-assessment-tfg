"""Model-free all-state geometry audit and local representative visual sheets."""
from __future__ import annotations

from collections import Counter

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_flips_runtime as rt

logger = get_logger(__name__)


def main():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from ultralytics.utils.instance import Instances
    from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import FrozenFlipHVTransform

    config = rt.read_json(rt.CONFIG)
    rt.validate_config(config)
    old = rt.read_json(rt.ROOT / config["reference_config"])
    manifest = rt.ROOT / old["base_r160_manifest"]
    rows = rt.qa.read_csv(manifest)
    selection_path = (
        rt.ROOT / "outputs/local_context/yolov8_uav_severe_positive_seed17/control_visual_selection.json"
    )
    selected = [r["sample_id"] for r in rt.read_json(selection_path)["rows"]]
    rt.require(len(selected) == len(set(selected)) == 50, "Representative sample set changed")
    transform = FrozenFlipHVTransform(config["profile"])
    tiles, counts = {}, Counter()
    states = [(False, False), (True, False), (False, True), (True, True)]
    for row in rows:
        sid = row["sample_id"]
        arrays = {}
        for field, hashkey in (
            ("image_path", "image_file_sha256"),
            ("label_path", "label_sha256"),
            ("validity_path", "validity_sha256"),
        ):
            path = (manifest.parent / row[field]).resolve()
            rt.require(path.is_relative_to(manifest.parent.resolve()), "Asset outside frozen R160 root")
            rt.require(rt.sha256(path) == row[hashkey], "Asset hash differs")
            if field == "label_path":
                tokens = path.read_text().split()
                class_id = int(tokens[0])
                points = np.array(list(map(float, tokens[1:])), dtype=np.float32).reshape(1, -1, 2)
                rt.require(class_id == int(row["class_id"]), "Class label differs")
            else:
                with Image.open(path) as im:
                    arrays[field] = np.asarray(im.convert("RGB" if field == "image_path" else "L")).copy()
        image, valid = arrays["image_path"], arrays["validity_path"] > 0
        rt.require(image.shape == (160, 160, 3) and valid.shape == (160, 160), "Wrong R160 shape")
        rendered = []
        for horizontal, vertical in states:
            labels = {
                "img": image.copy(),
                "semantic_mask": valid.copy(),
                "instances": Instances(
                    bboxes=np.zeros((1, 4), dtype=np.float32),
                    segments=points.copy(),
                    bbox_format="xyxy",
                    normalized=True,
                ),
            }
            params = {"horizontal": horizontal, "vertical": vertical, "size": 160}
            for method in (transform.apply_image, transform.apply_instances, transform.apply_semantic):
                labels = method(labels, params)
            axes = ([1] if horizontal else []) + ([0] if vertical else [])
            expected_image = np.flip(image, axis=axes) if axes else image
            expected_valid = np.flip(valid, axis=axes) if axes else valid
            rt.require(np.array_equal(labels["img"], expected_image), "RGB pixels were interpolated or lost")
            rt.require(np.array_equal(labels["semantic_mask"], expected_valid), "Alpha mask misaligned")
            rt.require(np.all(labels["img"][~expected_valid] == 0), "Invalid RGB fill changed")
            expected_points = points.copy()
            if horizontal:
                expected_points[..., 0] = 1.0 - expected_points[..., 0]
            if vertical:
                expected_points[..., 1] = 1.0 - expected_points[..., 1]
            rt.require(
                np.array_equal(labels["instances"].segments, expected_points), "Polygon geometry differs"
            )
            rt.require(np.all((expected_points >= -1e-6) & (expected_points <= 1.0 + 1e-6)), "Polygon clipped")
            if sid in selected:
                tile = Image.fromarray(labels["img"])
                draw = ImageDraw.Draw(tile)
                boundary = [(float(x) * 160, float(y) * 160) for x, y in expected_points[0]]
                draw.line(boundary + boundary[:1], fill=(30, 255, 190), width=1)
                rendered.append(tile)
        counts[row["label"]] += 1
        if sid in selected:
            tiles[sid] = (row, rendered)
    rt.require(len(rows) == 3242 and len(tiles) == 50, "Audit population incomplete")
    output = rt.OUTPUT / "visual_preparation"
    output.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(_platform.arial_font(), 13)
    paths = []
    for page in range(5):
        sheet = Image.new("RGB", (880, 1900), "#f4f5f7")
        draw = ImageDraw.Draw(sheet)
        for col, title in enumerate(["Original", "Horizontal", "Vertical", "Horizontal + vertical"]):
            draw.text((200 + col * 170, 12), title, font=font, fill="#172033")
        for index, sid in enumerate(selected[page * 10 : (page + 1) * 10]):
            row, images = tiles[sid]
            y = 45 + index * 184
            draw.text(
                (8, y + 15),
                f"{page * 10 + index + 1}. {row['label']}\n{row['event']}\n{sid[:12]}",
                font=font,
                fill="#172033",
            )
            for col, im in enumerate(images):
                sheet.paste(im, (200 + col * 170, y))
        path = output / f"sheet_{page + 1:02d}.png"
        sheet.save(path)
        paths.append({"path": path.relative_to(rt.ROOT).as_posix(), "sha256": rt.sha256(path)})
    result = {
        "status": "PASS",
        "buildings": 3242,
        "states_per_building": 4,
        "transform_checks": 12968,
        "class_counts": dict(counts),
        "all_pixels_and_aligned_validity_exact": True,
        "all_polygons_exact": True,
        "label_changes": 0,
        "models_loaded": 0,
        "epochs_started": 0,
        "new_inference_calls": 0,
        "same_representative_samples": 50,
        "selection_sha256": rt.sha256(selection_path),
        "sheets": paths,
        "human_visual_review": "PENDING",
        "scope": "All possible TRAIN transforms, independently of fold role. Held-out tensors remain unaugmented.",
        "limitations": "Visual review verifies transformation integrity, not label correctness or model quality.",
    }
    rt.write_json(rt.OUTPUT / "geometry_visual_audit.json", result)
    logger.info({k: result[k] for k in ("status", "buildings", "transform_checks", "same_representative_samples")})


if __name__ == "__main__":
    main()
