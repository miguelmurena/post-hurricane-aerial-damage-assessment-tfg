#!/usr/bin/env python3
"""Review cached ordinary-control errors; never train, infer or change labels."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as qa
from uavdamage.reporting.analyze_yolov8_uav_resampling_errors import selected_prediction, severity_state

logger = get_logger(__name__)

OUT = ROOT / "outputs/local_context/yolov8_uav_severe_positive_seed17"
ANCHORS = ROOT / "outputs/local_context/yolov8_uav_resampling_error_review/visual_selection.json"
NAMES = ("no damage", "minor", "major", "destroyed", "unmatched")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def select_rows(rows, anchors):
    """Preserve prior 45 examples, add first hash per source/class/failure type."""
    by_id = {r["sample_id"]: r for r in rows}
    selected = {a["sample_id"]: dict(by_id[a["sample_id"]], selection="previous_anchor") for a in anchors}
    for fold in sorted({r["fold_id"] for r in rows}):
        for cls in (2, 3):
            for state in ("underclassified", "missed"):
                pool = sorted((r for r in rows if r["fold_id"] == fold
                               and r["true_class_id"] == cls and r["state"] == state),
                              key=lambda r: r["sample_id"])
                for row in pool[:1]:
                    selected.setdefault(row["sample_id"], dict(row, selection="control_failure_extension"))
    return sorted(selected.values(), key=lambda r: (r["fold_id"], r["sample_id"]))


def _log_severe_review(report):
    """Log the review counts and sheet locations without the per-building records."""
    logger.info(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "samples",
                    "severe_count",
                    "control_severe_states",
                    "selected_extensions",
                    "failure_alpha_invalid_nonzero",
                    "sheets",
                )
            },
            indent=2,
        )
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = qa.read_json(qa.CONFIG_PATH)
    prep = qa.read_json(qa.project_path(cfg["local_output_root"]) / "preparation_summary.json")
    qa.require(qa.sha256_file(qa.CONFIG_PATH) == prep["config_sha256"], "Reference config changed")
    manifests, split_profile = qa.validate_split(cfg, prep)
    validation = qa.read_json(qa.VALIDATION_PATH)
    qa.require(validation["status"] == "PASS", "Reference audit failed")
    expected = {r["run_id"]: r["sha256"] for r in validation["prediction_records"]}
    base_path = qa.project_path(cfg["base_r160_manifest"])
    qa.require(qa.sha256_file(base_path) == cfg["expected_base_r160_manifest_sha256"], "R160 manifest changed")
    base = {r["sample_id"]: r for r in qa.read_csv(base_path)}
    rows, provenance, targets = [], [], {}
    for fold in prep["folds"]:
        fid = fold["fold_id"]
        rid = f"{fid}__control__seed17"
        summary = qa.read_json(
            qa.project_path(cfg["local_output_root"]) / "runs" / rid / "fixed_evaluation_summary.json"
        )
        path = Path(summary["prediction_record"])
        qa.require(qa.sha256_file(path) == expected[rid], "Cached predictions changed")
        samples = qa.load_prediction_records(path)
        qa.require({r["sample_id"] for r in samples} == set(manifests[fid]), "Held-out IDs changed")
        qa.compare_metrics(qa.independently_compute_metrics(samples),
                           summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"], rid)
        provenance.append({"run_id": rid, "prediction_sha256": expected[rid]})
        for item in fold["evaluation_target_summary"]["records"]:
            targets[item["sample_id"]] = (qa.project_path(fold["fold_root"]) / "evaluation_targets" /
                                          f"{item['sample_id']}.png", item["mask_sha256"])
        for record in samples:
            meta = manifests[fid][record["sample_id"]]
            pred = selected_prediction(record)
            qa.require(record["true_class_id"] == int(meta["class_id"]), "Class mismatch")
            rows.append({"sample_id": record["sample_id"], "fold_id": fid,
                         "true_class_id": record["true_class_id"], "state": severity_state(pred),
                         "predicted_class": pred["class_id"] if pred else 4,
                         "confidence": pred["confidence"] if pred else None,
                         "alpha_invalid_fraction": float(meta["native_polygon_alpha_invalid_fraction"]),
                         "polygon_area_fraction": float(meta["polygon_area_fraction"])})
    anchors = qa.read_json(ANCHORS)["images"]
    qa.require(len(anchors) == 45, "Previous visual set changed")
    for a in anchors:
        qa.require(base[a["sample_id"]]["image_file_sha256"] == a["sha256"], "Anchor pixels changed")
    selected = select_rows(rows, anchors)
    selection = {"rule": (
        "Keep all 45 prior anchors; add first sample hash per fold x true severe class x "
        "ordinary-control underclassification/unmatched stratum, deduplicated."
    ),
                 "limitations": (
                     "Outcome-stratified, not blinded or representative of prevalence; R160 alone cannot "
                     "re-adjudicate labels. No label or crop changes."
                 ),
                 "count": len(selected), "anchor_count": 45,
                 "anchor_selection_sha256": qa.sha256_file(ANCHORS), "rows": selected}
    # Freeze IDs before reading image pixels. Refuse to silently change a reviewed set.
    selection_path = OUT / "control_visual_selection.json"
    if selection_path.exists():
        qa.require(qa.read_json(selection_path) == selection, "Visual selection drift")
    else:
        write_json(selection_path, selection)
    from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops
    font = ImageFont.truetype(_platform.arial_font(), 15)
    heading = ImageFont.truetype(_platform.arial_font(), 21)
    sheets, assets = [], []
    for fid in sorted({r["fold_id"] for r in selected}):
        subset = [r for r in selected if r["fold_id"] == fid]
        sheet = Image.new("RGB", (1200, 92 + 253 * ((len(subset) + 2) // 3)), "#f5f3ed")
        draw = ImageDraw.Draw(sheet)
        draw.text((16, 10), fid, font=heading, fill="#152731")
        draw.text(
            (16, 40),
            "Left: unchanged native R160 input | Right: same pixels + ORIGINAL target boundary",
            font=font,
            fill="black",
        )
        draw.text((16, 63), (
            "C: ordinary control | A: prior anchor, E: control-error extension | Labels have not been "
            "re-adjudicated"
        ), font=font, fill="black")
        for i, row in enumerate(subset):
            sid = row["sample_id"]
            meta = base[sid]
            path = (base_path.parent / meta["image_path"]).resolve()
            qa.require(path.is_relative_to(base_path.parent.resolve()), "Image outside approved R160")
            qa.require(qa.sha256_file(path) == meta["image_file_sha256"], "Image hash changed")
            maskpath, masksha = targets[sid]
            qa.require(qa.sha256_file(maskpath) == masksha, "Original evaluation target changed")
            with Image.open(path) as opened:
                im = opened.copy()
            qa.require(im.mode == "RGB" and im.size == (160, 160), "Unexpected R160 pixels")
            with Image.open(maskpath) as opened:
                qa.require(set(opened.tobytes()) <= {0, 255}, "Expected original binary target")
                mask = opened.convert("L")
            edge = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(3)), mask.filter(ImageFilter.MinFilter(3)))
            overlay = im.copy()
            overlay.paste((0, 255, 255), (0, 0), edge)
            x, y = (i % 3) * 400 + 12, 92 + (i // 3) * 253
            marker = "A" if row["selection"] == "previous_anchor" else "E"
            draw.text(
                (x, y), f"{marker} | Label: {NAMES[row['true_class_id']]} | {row['state']}", font=font, fill="black"
            )
            sheet.paste(im, (x, y + 25))
            sheet.paste(overlay, (x + 172, y + 25))
            conf = f" ({row['confidence']:.3f})" if row["confidence"] is not None else ""
            draw.text((x, y + 192), f"C: {NAMES[row['predicted_class']]}{conf}", font=font, fill="black")
            draw.text((x, y + 216), sid[:20], font=font, fill="#555555")
            assets.append(
                {"sample_id": sid, "image_sha256": meta["image_file_sha256"], "original_target_sha256": masksha}
            )
        target = OUT / f"{fid}_control_review.png"
        sheet.save(target)
        sheets.append(target.relative_to(ROOT).as_posix())
    severe = [r for r in rows if r["true_class_id"] >= 2]
    failures = [r for r in severe if r["state"] != "severe"]
    report = {
        "status": "NUMERICAL_AND_IMAGE_PROVENANCE_PASS_VISUAL_INTERPRETATION_SEPARATE",
        "samples": len(rows),
        "severe_count": len(severe),
        "control_severe_states": dict(Counter(r["state"] for r in severe)),
        "failure_alpha_invalid_nonzero": sum(r["alpha_invalid_fraction"] > 0 for r in failures),
        "failure_polygon_area_fraction_range": [
            min(r["polygon_area_fraction"] for r in failures),
            max(r["polygon_area_fraction"] for r in failures),
        ],
        "selected_counts": dict(Counter(r["state"] for r in selected)),
        "selected_extensions": sum(r["selection"] != "previous_anchor" for r in selected),
        "split_profile": split_profile,
        "provenance": provenance,
        "assets": assets,
        "sheets": sheets,
        "selection_sha256": qa.sha256_file(selection_path),
        "scientific_epochs_started": 0,
        "new_inference_calls": 0,
        "source_geotiff_reads": 0,
        "final_event_reads": 0,
        "labels_modified": 0,
    }
    write_json(OUT / "control_error_audit.json", report)
    _log_severe_review(report)


if __name__ == "__main__":
    main()
