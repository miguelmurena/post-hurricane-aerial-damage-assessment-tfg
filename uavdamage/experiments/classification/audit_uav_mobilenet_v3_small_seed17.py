#!/usr/bin/env python3
"""Offline input audit; no training, pretrained download or efficacy inference."""
import os

from uavdamage._logging import get_logger
from uavdamage.experiments.classification import uav_mobilenet_classifier as rt

logger = get_logger(__name__)


def main():
    config = rt.read_json(rt.CONFIG)
    rt.configure_torch(config)
    prep = rt.read_json(rt.ROOT / config["reference_preparation"])
    manifest = rt.ROOT / prep["folds"][0]["materialized_manifest"]
    rows = rt.split_qa.read_csv(manifest)
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(rt.OUT / "audit_yolo_settings")
    (rt.OUT / "audit_yolo_settings" / "Ultralytics").mkdir(parents=True, exist_ok=True)
    from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import (
        flip_parameters as historical,
    )
    from PIL import ImageDraw

    samples, transformations, flip_draws = {}, 0, 0
    for row in rows:
        with (
            rt.Image.open(manifest.parent / row["image_path"]) as im,
            rt.Image.open(manifest.parent / row["validity_path"]) as mask,
        ):
            rgb, valid = rt.np.array(im), rt.np.array(mask) > 0
        tensor = rt.normalize_rgb(rgb, config)
        mean, std = [rt.torch.tensor(config["input"][key])[:, None, None] for key in ("mean", "std")]
        decoded = ((tensor * std + mean) * 255).round().byte().permute(1, 2, 0).numpy()
        rt.require(rt.np.array_equal(rgb, decoded), "Normalization loses source pixels")
        for h, v in ((False, False), (True, False), (False, True), (True, True)):
            transformed, transformed_mask = rt.reflect(rgb, h, v), rt.reflect(valid, h, v)
            rt.require(rt.np.array_equal(rt.reflect(transformed, h, v), rgb), "Non-invertible flip")
            rt.require(not rt.np.any(transformed[~transformed_mask]), "Invalid fill changed")
            transformations += 1
        for epoch in range(30):
            old = historical(config["profile"], row["sample_id"], epoch)
            rt.require(
                rt.flip_parameters(config["profile"], row["sample_id"], epoch)
                == (old["horizontal"], old["vertical"]),
                "Frozen flip decisions differ",
            )
            flip_draws += 1
        key = (row["source_file"], int(row["class_id"]))
        if key not in samples or row["sample_id"] < samples[key][0]["sample_id"]:
            samples[key] = (row, rgb)
    images, selected = [], []
    for index, source in enumerate(sorted({r["source_file"] for r in rows}), 1):
        canvas = rt.Image.new("RGB", (820, 820), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 5), source, fill="black")
        for col, title in enumerate(("Original", "Horizontal", "Vertical", "H + V")):
            draw.text((160 + col * 164, 30), title, fill="black")
        for k in range(4):
            draw.text((5, 70 + k * 190), rt.CLASSES[k], fill="black")
            if (source, k) not in samples:
                draw.text((160, 70 + k * 190), "No samples in this class", fill="black")
                continue
            row, rgb = samples[source, k]
            selected.append({"source": source, "class_id": k, "sample_id": row["sample_id"]})
            for col, (h, v) in enumerate(((False, False), (True, False), (False, True), (True, True))):
                canvas.paste(rt.Image.fromarray(rt.reflect(rgb, h, v)), (160 + col * 164, 55 + k * 190))
        path = rt.OUT / f"visual_inputs_source_{index}.png"
        canvas.save(path)
        images.append({"path": path.relative_to(rt.ROOT).as_posix(), "sha256": rt.sha256(path)})
    audit = {
        "status": "PASS",
        "unique_images": len(rows),
        "reflections_checked": transformations,
        "frozen_flip_decisions_checked": flip_draws,
        "normalization_round_trip_exact": True,
        "black_invalid_rgb_preserved": True,
        "representatives": selected,
        "selection": "lowest sample ID per development source/class, independent of predictions",
        "visual_contact_sheets": images,
        "scientific_epochs_started": 0,
        "downloads": 0,
        "final_event_reads": 0,
        "assistant_visual_review": "PENDING",
    }
    rt.write_json(rt.OUT / "input_audit.json", audit)
    logger.info(f"PASS: {len(rows)} images, {transformations} reflections and {flip_draws} flip decisions.")


if __name__ == "__main__":
    main()
