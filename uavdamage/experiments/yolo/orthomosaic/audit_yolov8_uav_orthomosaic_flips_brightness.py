"""Model-free geometry, determinism and clipping audit of the fixed combination."""
from __future__ import annotations

from collections import defaultdict

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_flips_brightness_runtime as rt

logger = get_logger(__name__)


def main():
    import copy
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from ultralytics.utils.instance import Instances
    from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import (
        FrozenFlipHVTransform,
        flip_parameters,
    )
    from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_flips_brightness_trainer import (
        MildBrightnessTransform,
        brightness_factor,
    )

    rt.require(not (rt.OUTPUT / "execution_state.json").exists(), "Cannot regenerate after execution starts")
    config = rt.read_json(rt.CONFIG)
    rt.validate_config(config)
    old = rt.read_json(rt.ROOT / config["reference_config"])
    manifest = rt.ROOT / old["base_r160_manifest"]
    rows = rt.qa.read_csv(manifest)
    selection_path = rt.ROOT / "outputs/local_context/yolov8_uav_severe_positive_seed17/control_visual_selection.json"
    selected = [r["sample_id"] for r in rt.read_json(selection_path)["rows"]]
    rt.require(len(selected) == len(set(selected)) == 50, "Representative sample selection changed")
    flip = FrozenFlipHVTransform(config["profile"]["flips"])
    brighten = MildBrightnessTransform(config["profile"])
    epochs = (0, 7, 29)
    counts = defaultdict(lambda: {"buildings": 0, "render_checks": 0, "valid_pixels": 0,
                                 "changed_valid_pixels": 0, "absolute_rgb_change": 0,
                                 "newly_saturated_channels": 0})
    tiles, draws, checked, factors = {}, 0, 0, []
    for index, row in enumerate(rows):
        sid = row["sample_id"]
        rt.require("laura" not in (row["event"] + row["source_file"]).lower(), "Final event referenced")
        assets = {}
        for field, hashkey in (("image_path", "image_file_sha256"), ("label_path", "label_sha256"),
                               ("validity_path", "validity_sha256")):
            path = (manifest.parent / row[field]).resolve()
            rt.require(path.is_relative_to(manifest.parent.resolve()), "Input outside frozen development R160")
            rt.require(rt.sha256(path) == row[hashkey], "Input changed")
            assets[field] = path
        tokens = assets["label_path"].read_text().split()
        rt.require(int(tokens[0]) == int(row["class_id"]), "Class label changed")
        points = np.asarray(list(map(float, tokens[1:])), dtype=np.float32).reshape(1, -1, 2)
        rgb = np.array(Image.open(assets["image_path"]).convert("RGB"))
        valid = np.array(Image.open(assets["validity_path"]).convert("L")) > 0
        rt.require(rgb.shape == (160, 160, 3) and valid.shape == (160, 160), "Wrong R160 dimensions")

        def labels(epoch):
            return {"img": rgb.copy(), "im_file": str(assets["image_path"]), "_phase11_epoch": epoch,
                    "semantic_mask": np.where(valid, 0, 255).astype(np.uint8),
                    "instances": Instances(bboxes=np.zeros((1, 4), dtype=np.float32),
                                           segments=points.copy(), bbox_format="xyxy", normalized=True)}

        for epoch in range(30):
            factor = brightness_factor(config["profile"], sid, epoch)
            rt.require(.9 <= factor <= 1.1, "Brightness draw outside registered bounds")
            before = flip_parameters(config["profile"]["flips"], sid, epoch)
            brightness_factor(config["profile"], sid, epoch)
            rt.require(before == flip_parameters(config["profile"]["flips"], sid, epoch), "Flip RNG changed")
            factors.append(factor)
            draws += 1
        stats = counts[row["label"]]
        stats["buildings"] += 1
        rendered = []
        for epoch in epochs:
            flipped = flip(labels(epoch))
            result = brighten(copy.deepcopy(flipped))
            after, before = result["img"], flipped["img"]
            alpha = flipped["semantic_mask"] != 255
            factor = brightness_factor(config["profile"], sid, epoch)
            expected = np.rint(np.clip(before.astype(np.float64)*factor, 0, 255)).astype(np.uint8)
            expected[~alpha] = 0
            rt.require(np.array_equal(expected, after), "Unexpected brightness pixels")
            rt.require(np.array_equal(result["semantic_mask"], flipped["semantic_mask"]), "Brightness changed alpha")
            for field in ("segments", "bboxes"):
                rt.require(np.array_equal(getattr(result["instances"], field), getattr(flipped["instances"], field)),
                           "Brightness changed target geometry")
            rt.require(np.all(after[~alpha] == 0), "Invalid pixels are not black")
            rt.require(np.array_equal(brighten(flip(labels(epoch)))["img"], after), "Non-deterministic render")
            stats["render_checks"] += 1
            stats["valid_pixels"] += int(alpha.sum())
            stats["changed_valid_pixels"] += int(np.sum(np.any(after != before, axis=2) & alpha))
            stats["absolute_rgb_change"] += int(np.abs(after.astype(int)-before.astype(int))[alpha].sum())
            stats["newly_saturated_channels"] += int(np.sum((after[alpha] == 255) & (before[alpha] < 255)))
            if epoch == 0:
                rendered.extend([rgb, before, after])
            elif epoch == 7:
                # Show brightness at the same flip geometry for a second epoch.
                rendered.extend([before, after])
            checked += 1
        if sid in selected:
            tiles[sid] = row, [Image.fromarray(a) for a in rendered]
        if (index+1) % 500 == 0:
            logger.info(f"Flips + brightness checks: {index+1}/{len(rows)} buildings", extra={"flush": True})
    rt.require(len(rows) == 3242 and checked == 9726 and draws == 97260 and len(tiles) == 50, "Incomplete audit")
    out = rt.OUTPUT / "visual_preparation"
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(_platform.arial_font(), 13)
    sheets = []
    for page in range(5):
        sheet = Image.new("RGB", (1050, 1900), "#f4f5f7")
        draw = ImageDraw.Draw(sheet)
        for col, title in enumerate(("Original", "Flips e0", "+ brillo e0", "Flips e7", "+ brillo e7")):
            draw.text((200+col*170, 12), title, font=font, fill="#172033")
        for i, sid in enumerate(selected[page*10:(page+1)*10]):
            row, images = tiles[sid]
            y = 45+i*184
            draw.text(
                (8, y + 15),
                f"{page * 10 + i + 1}. {row['label']}\n{row['event']}\n{sid[:12]}",
                font=font,
                fill="#172033",
            )
            for col, im in enumerate(images):
                sheet.paste(im, (200+col*170, y))
        path = out / f"sheet_{page+1:02d}.png"
        sheet.save(path)
        sheets.append({"path": path.relative_to(rt.ROOT).as_posix(), "sha256": rt.sha256(path)})
    for stats in counts.values():
        stats["changed_valid_pixel_fraction"] = stats["changed_valid_pixels"] / stats["valid_pixels"]
        stats["mean_absolute_rgb_change_uint8"] = stats["absolute_rgb_change"] / (3*stats["valid_pixels"])
        stats["newly_saturated_channel_fraction"] = stats["newly_saturated_channels"] / (3*stats["valid_pixels"])
    rt.write_json(rt.OUTPUT / "geometry_visual_audit.json", {
        "status": "PASS", "buildings": len(rows), "transform_checks": checked, "parameter_draws_checked": draws,
        "rendered_epochs": list(epochs), "class_diagnostics": dict(counts),
        "brightness_factor_min": min(factors), "brightness_factor_max": max(factors),
        "all_polygons_boxes_and_validity_exact_vs_flips": True, "flip_rng_unchanged": True,
        "models_loaded": 0, "epochs_started": 0, "new_inference_calls": 0,
        "same_representative_samples": 50, "selection_sha256": rt.sha256(selection_path), "sheets": sheets,
        "human_visual_review": "PENDING", "profile": config["profile"],
        "scope": "All possible TRAIN inputs; parameters fixed before audit, no tuning using held-out samples.",
        "limitations": (
            "Previously selected examples are not a prevalence estimate. Brightening can clip "
            "highlights; clipping is quantified by class."
        )
    })
    logger.info(f"PASS: {checked} renders; {draws} draws; no models loaded or training.", extra={"flush": True})


if __name__ == "__main__":
    main()
