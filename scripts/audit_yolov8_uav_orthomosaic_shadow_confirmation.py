"""Audit the frozen soft-shadow profile on development inputs without a model."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from scripts import yolov8_uav_orthomosaic_shadow_confirmation_runtime as rt


def audit_seed(seed):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from ultralytics.utils.instance import Instances
    from scripts.yolov8_uav_phase11_frozen_transforms import polygon_mask_from_labels
    from scripts.yolov8_uav_orthomosaic_shadow_confirmation_trainer import (
        ReplicatedShadowTransform as FrozenA05ShadowTransform, replication_parameters as a05_parameters,
    )

    rt.require(not (rt.OUTPUT / "execution_state.json").exists(), "Do not regenerate preparation after execution starts")
    config = rt.read_json(rt.CONFIG)
    rt.validate_config(config)
    config = rt.for_seed(config, seed)
    old = rt.read_json(rt.ROOT / config["reference_config"])
    manifest = rt.ROOT / old["base_r160_manifest"]
    rows = rt.qa.read_csv(manifest)
    selection_path = rt.ROOT / "outputs/local_context/yolov8_uav_severe_positive_seed17/control_visual_selection.json"
    selected = [r["sample_id"] for r in rt.read_json(selection_path)["rows"]]
    rt.require(len(selected) == len(set(selected)) == 50, "Representative samples changed")
    transform = FrozenA05ShadowTransform(config["profile"])
    epochs = (0, 7, 29)
    counts = defaultdict(lambda: {"buildings": 0, "render_checks": 0, "applied": 0,
                                 "changed_valid_pixels": 0, "valid_pixels": 0, "absolute_rgb_change": 0})
    tiles, coverage_errors, draws, checked = {}, [], 0, 0
    for index, row in enumerate(rows):
        sid = row["sample_id"]
        rt.require("laura" not in (row["event"] + row["source_file"]).lower(), "Final event referenced")
        assets = {}
        for field, hashkey in (("image_path", "image_file_sha256"), ("label_path", "label_sha256"),
                               ("validity_path", "validity_sha256")):
            p = (manifest.parent / row[field]).resolve()
            rt.require(p.is_relative_to(manifest.parent.resolve()), "Input outside frozen R160 root")
            rt.require(rt.sha256(p) == row[hashkey], "Input changed")
            assets[field] = p
        tokens = assets["label_path"].read_text().split()
        rt.require(int(tokens[0]) == int(row["class_id"]), "Class label changed")
        points = np.asarray(list(map(float, tokens[1:])), dtype=np.float32).reshape(1, -1, 2)
        with Image.open(assets["image_path"]) as im:
            rgb = np.array(im.convert("RGB"))
        with Image.open(assets["validity_path"]) as im:
            valid = np.array(im.convert("L")) > 0
        rt.require(rgb.shape == (160, 160, 3) and valid.shape == (160, 160), "Wrong R160 geometry")
        def labels():
            return {"img": rgb.copy(), "im_file": str(assets["image_path"]),
                    "semantic_mask": np.where(valid, 0, 255).astype(np.uint8),
                    "instances": Instances(bboxes=np.zeros((1, 4), dtype=np.float32),
                                           segments=points.copy(), bbox_format="xyxy", normalized=True)}
        building = polygon_mask_from_labels(labels()) & valid
        rt.require(bool(building.any()), "No valid building pixels")
        params = [a05_parameters(config["profile"], sid, epoch) for epoch in range(30)]
        draws += len(params)
        for p in params:
            if p["applied"]:
                rt.require(.1 <= p["building_coverage"] <= .25 and .7 <= p["transmission"] <= .85
                           and 0 <= p["direction_degrees"] <= 180
                           and 10/3 <= p["gaussian_radius_px"] <= 20/3, "Shadow draw out of bounds")
        stats = counts[row["label"]]
        stats["buildings"] += 1
        rendered = [rgb]
        for epoch in epochs:
            p = params[epoch]
            item = labels()
            item["_phase11_epoch"] = epoch
            result = transform(item)
            after = result["img"]
            rt.require(np.array_equal(result["instances"].segments, points), "Polygon changed")
            rt.require(np.array_equal(result["semantic_mask"], np.where(valid, 0, 255)), "Validity changed")
            rt.require(np.all(after[~valid] == 0) and np.all(after <= rgb), "Invalid fill or brightened pixel")
            rt.require(np.all(after.astype(float) >= .7 * rgb.astype(float) - .500001), "Shadow too dark")
            repeat = labels()
            repeat["_phase11_epoch"] = epoch
            rt.require(np.array_equal(transform(repeat)["img"], after), "Non-reproducible shadow")
            if not p["applied"]:
                rt.require(np.array_equal(rgb, after), "Non-applied shadow changed RGB")
            else:
                achieved = result["_phase11_parameters"]["achieved_hard_building_coverage"]
                error = abs(achieved - p["building_coverage"])
                rt.require(error <= 1 / int(building.sum()) + 1e-12, "Hard-shadow coverage differs")
                coverage_errors.append(error)
            stats["render_checks"] += 1
            stats["applied"] += int(p["applied"])
            stats["changed_valid_pixels"] += int(np.sum(np.any(after != rgb, axis=2) & valid))
            stats["valid_pixels"] += int(valid.sum())
            stats["absolute_rgb_change"] += int(np.abs(after.astype(int) - rgb.astype(int))[valid].sum())
            rendered.append(after)
            checked += 1
        if sid in selected:
            tiles[sid] = row, [Image.fromarray(a) for a in rendered]
        if (index + 1) % 500 == 0:
            print(f"Sombras auditadas: {index + 1}/{len(rows)} edificios", flush=True)
    rt.require(len(rows) == 3242 and checked == 9726 and draws == 97260 and len(tiles) == 50, "Incomplete audit")
    out = rt.OUTPUT / f"visual_preparation_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
    sheets = []
    for page in range(5):
        sheet = Image.new("RGB", (880, 1900), "#f4f5f7")
        draw = ImageDraw.Draw(sheet)
        for col, title in enumerate(("Original", "Epoch 0", "Epoch 7", "Epoch 29")):
            draw.text((200 + col*170, 12), title, font=font, fill="#172033")
        for i, sid in enumerate(selected[page*10:(page+1)*10]):
            row, images = tiles[sid]
            y = 45 + i*184
            draw.text((8, y+15), f"{page*10+i+1}. {row['label']}\n{row['event']}\n{sid[:12]}", font=font, fill="#172033")
            for col, im in enumerate(images):
                sheet.paste(im, (200 + col*170, y))
        path = out / f"sheet_{page+1:02d}.png"
        sheet.save(path)
        sheets.append({"path": str(path.relative_to(rt.ROOT)), "sha256": rt.sha256(path)})
    for stats in counts.values():
        stats["changed_valid_pixel_fraction"] = stats["changed_valid_pixels"] / stats["valid_pixels"]
        stats["mean_absolute_rgb_change_uint8"] = stats["absolute_rgb_change"] / (3*stats["valid_pixels"])
    result = {"seed":seed,
        "status": "PASS", "buildings": 3242, "transform_checks": checked, "parameter_draws_checked": draws,
        "rendered_epochs": list(epochs), "class_diagnostics": dict(counts),
        "maximum_discrete_coverage_error": max(coverage_errors), "all_polygons_and_validity_unchanged": True,
        "models_loaded": 0, "epochs_started": 0, "new_inference_calls": 0,
        "same_representative_samples": 50, "selection_sha256": rt.sha256(selection_path), "sheets": sheets,
        "human_visual_review": "PENDING", "profile": config["profile"],
        "scope": "All possible TRAIN inputs. Fixed historical parameters; no parameter selection. Validation remains clean in each fold.",
        "limitations": "50 previously selected error-review examples are not a prevalence estimate. Synthetic shadow may obscure real damage."
    }
    print(f"PASS seed{seed}: {checked} renders; {draws} draws; no model or training.", flush=True)
    return result


def main():
    results = [audit_seed(seed) for seed in (29,43)]
    rt.write_json(rt.OUTPUT/"geometry_visual_audit.json", {
        "status":"PASS", "seed_audits":results,
        "transform_checks":sum(r["transform_checks"] for r in results),
        "parameter_draws_checked":sum(r["parameter_draws_checked"] for r in results),
        "sheets":[sheet for r in results for sheet in r["sheets"]],
        "assistant_visual_review":{"status":"PENDING"},
        "models_loaded":0,"epochs_started":0,"new_inference_calls":0,
    })


if __name__ == "__main__":
    main()
