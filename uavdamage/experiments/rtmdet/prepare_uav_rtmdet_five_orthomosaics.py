"""Offline metadata preparation for RTMDet; never install, load or train models."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT

logger = get_logger(__name__)

CONFIG = "configs/uav_rtmdet_five_orthomosaics_seed17.json"
STATE = "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
SOURCES = (CONFIG, "uavdamage/experiments/rtmdet/prepare_uav_rtmdet_five_orthomosaics.py",
           "tests/test_uav_rtmdet_preparation.py",
           "docs/preprocessing/uav_rtmdet_five_orthomosaics_seed17.md")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_path(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), "Path escapes repository")
    return path


def check_scope(config):
    p, a = config["protocol"], config["authorization"]
    require(p["source_folds"] == 5 and p["training_sources_per_fold"] == 4
            and p["evaluation_sources_per_fold"] == 1
            and p["evaluation_buildings"] == 3242
            and p["each_building_evaluated_once"] is True, "Whole-set 4+1 scope required")
    require(p["epochs"] == p["checkpoint_epoch"] == 30 and p["seed"] == 17
            and p["early_stopping"] is False and p["augmentation"] == "none",
            "Fixed seed17/epoch30 and no augmentation required")
    require(config["comparison"]["primary_metric"] == "pooled_macro_f1"
            and config["comparison"]["reference_macro_f1"] == 0.42357982120034654,
            "Use global YOLO reference, never a single-fold score")
    require(a["preparation"] is True and all(a[k] is False for k in
            ("installation", "download", "synthetic_model_check", "timing", "training",
             "new_inference", "assistant_scientific_execution", "final_event", "retry_resume")),
            "This command authorizes metadata preparation only")


def audit_folds(config, populations):
    expected_sources = {f["held_out_source"] for f in config["folds"]}
    require(len(populations) == len(config["folds"]) == len(expected_sources) == 5,
            "Exactly five distinct source folds required")
    seen, canonical, report = set(), None, []
    identity = ("class_id", "source_file", "event", "building_id", "building_group_id",
                "split_group_id", "image_file_sha256", "validity_sha256", "label_sha256")
    critical_groups = ("sample_id", "building_id", "building_group_id", "split_group_id",
                       "source_file", "image_file_sha256")
    optional_groups = ("orthomosaic_group", "flight_group", "sequence_group",
                       "exact_duplicate_group", "perceptual_duplicate_group")
    unavailable = set()
    for spec, rows in zip(config["folds"], populations):
        require(len(rows) == 3242 and len({r["sample_id"] for r in rows}) == 3242,
                "Missing or duplicate building population")
        require(all(r["event"] in config["allowed_events"] for r in rows),
                "Unexpected/final event in metadata; do not open assets")
        require({r["future_split"] for r in rows} == {"TRAIN", "VALIDATION"}, "Unknown split")
        train = [r for r in rows if r["future_split"] == "TRAIN"]
        val = [r for r in rows if r["future_split"] == "VALIDATION"]
        require(len(train) == spec["train_rows"] and len(val) == spec["validation_rows"],
                "Fold population changed")
        require({r["source_file"] for r in val} == {spec["held_out_source"]}
                and {r["source_file"] for r in train} == expected_sources - {spec["held_out_source"]},
                "Four-plus-one source leakage")
        for field in (*critical_groups, *optional_groups):
            complete = all(r.get(field) for r in rows)
            require(complete or field not in critical_groups, f"Missing mandatory group: {field}")
            if not complete:
                unavailable.add(field)
            left = {r.get(field) for r in train if r.get(field)}
            right = {r.get(field) for r in val if r.get(field)}
            require(left.isdisjoint(right), f"Leakage across {field}")
        for row in rows:
            require(0 <= int(row["class_id"]) < 4, "Invalid class")
            require(row["width"] == row["height"] == "160"
                    and row["context_margin_fraction"] == "0.0"
                    and row["geometry_variant"] == "original_polygon_0pct"
                    and 0 <= float(row["native_polygon_alpha_invalid_fraction"]) <= .5,
                    "Frozen input/alpha policy changed")
            require(all(row[k] == "False" for k in
                        ("augmentation_applied", "dark_rgb_validity_used", "global_auto_contrast_applied",
                         "median_3x3_applied", "oracle_treatment_applied")), "Rejected transform present")
        current = {r["sample_id"]: tuple(r[k] for k in identity) for r in rows}
        require(canonical is None or current == canonical, "Cross-fold building metadata differs")
        canonical = current
        ids = {r["sample_id"] for r in val}
        require(seen.isdisjoint(ids), "A building is evaluated twice")
        seen.update(ids)
        counts = Counter(int(r["class_id"]) for r in val)
        require(dict(counts) == {int(k): v for k, v in spec["validation_class_counts"].items()},
                "Validation class counts changed")
        report.append({"fold_id": spec["fold_id"], "train_rows": len(train),
                       "validation_rows": len(val), "validation_class_counts": dict(counts)})
    require(len(seen) == 3242, "Incomplete whole-set evaluation")
    return {"population": len(seen), "each_building_evaluated_once": True, "folds": report,
            "unavailable_or_incomplete_groups": sorted(unavailable),
            "limitation": "Unknown flight/sequence/perceptual links remain unverified; source grouping is preserved."}


def audit_reference(metrics, config):
    p = metrics["pooled"]
    cells = list(p["class_metrics"].values())
    require(len(cells) == 4 and {x["class_id"] for x in cells} == set(range(4)), "Four-class reference required")
    total = sum(x["support"] for x in cells)
    require(total == p["target_count"] == 3242, "Reference must cover all 3242 targets")
    f1 = []
    for x in cells:
        tp, fp, fn = x["true_positive"], x["false_positive"], x["false_negative"]
        require(x["support"] == tp + fn and min(tp, fp, fn) >= 0, "Invalid reference class counts")
        value = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        require(math.isclose(value, x["f1"], abs_tol=1e-12, rel_tol=0), "Class F1 arithmetic differs")
        f1.append(value)
    macro = sum(f1) / 4
    require(math.isclose(macro, p["macro_f1"], abs_tol=1e-12, rel_tol=0)
            and math.isclose(macro, config["comparison"]["reference_macro_f1"], abs_tol=1e-12, rel_tol=0),
            "Global reference F1 changed")
    require(len(metrics["source_file"]) == 5 and p["severe_false_negatives"] == 272
            and p["combined_major_destroyed_recall"] == config["comparison"]["reference_severe_recall"],
            "Reference safety/population changed")
    return {"macro_f1": macro, "target_count": total,
            "equal_source_macro_f1": metrics["equal_source_macro_f1"],
            "severe_recall": p["combined_major_destroyed_recall"], "severe_false_negatives": 272,
            "severe_false_alerts": p["severe_false_positive_alerts_total"],
            "aggregation": "Pool all five held-out predictions and extras before computing four-class F1."}


def inventory():
    packages = {}
    for name in ("torch", "torchvision", "numpy", "mmcv", "mmcv-lite", "mmengine", "mmdet"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "machine": platform.machine(), "packages": packages,
            "imports_of_ml_frameworks": False}


def prepare(root, config, *, verify=False):
    check_scope(config)
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=root, text=True).strip()
    require(branch == "miguel/uav-preprocessing", "Wrong branch; do not switch automatically")
    state = read_json(root / STATE)
    gate = state["rtmdet_five_orthomosaics_seed17"]
    require(
        gate["preparation_authorized"] is True
        and state["current_candidate"]["candidate_id"] == config["experiment_id"],
        "Current preparation scope differs",
    )
    require(
        all(
            gate[k] is False
            for k in (
                "installation_authorized",
                "download_authorized",
                "timing_authorized",
                "new_training_authorized",
                "new_inference_authorized",
                "final_event_access_authorized",
            )
        ),
        "Preparation gate changed; review before reusing this snapshot",
    )
    artifacts = config["pinned_artifacts"]
    for name, expected in artifacts.items():
        require(digest(local_path(root, name)) == expected, f"Pinned artifact changed: {name}")
    populations = []
    for spec in config["folds"]:
        path = local_path(root, spec["manifest"])
        require(
            path.is_relative_to((root / config["development_manifest_root"]).resolve()),
            "Unexpected metadata root",
        )
        require(digest(path) == spec["manifest_sha256"], "Fold manifest changed")
        with path.open(newline="") as handle:
            populations.append(list(csv.DictReader(handle)))
    reference = read_json(local_path(root, config["reference_metrics"]))
    parent = read_json(local_path(root, config["reference_registration"]))
    require(
        parent["reference_metrics_sha256"] == digest(root / config["reference_metrics"]),
        "Parent reference pin differs",
    )
    split = read_json(root / config["split_audit"])
    require(
        split["split_integrity_pass"] is True
        and not split["blocking_reasons"]
        and all(split["checks"].values())
        and all(split["cross_fold_checks"].values()),
        "Split audit did not pass",
    )
    report = {
        "status": "PREPARED_AWAITING_ISOLATED_ENVIRONMENT_CONSENT",
        "scientific_decision": "PENDING",
        "experiment_id": config["experiment_id"],
        "coverage": audit_folds(config, populations),
        "reference": audit_reference(reference, config),
        "base_environment": inventory(),
        "scientific_trainings": 0,
        "model_loads": 0,
        "inferences": 0,
        "timing_runs": 0,
        "image_asset_reads": 0,
        "final_event_asset_reads": 0,
        "downloads": 0,
        "installations": 0,
        "native_adapter_status": "NOT_IMPLEMENTED_PENDING_DEPENDENCY_FEASIBILITY",
        "next_action": config["next_action_requiring_consent"],
    }
    out = local_path(root, config["local_output_root"])
    require(
        out.is_relative_to((root / "outputs/local_context").resolve()), "Output must remain local and ignored"
    )
    sources = {name: digest(root / name) for name in SOURCES}
    registration = {
        "sources": sources,
        "reference_artifacts": artifacts,
        "fold_manifests": {s["manifest"]: s["manifest_sha256"] for s in config["folds"]},
    }
    for name, value in (("preparation_audit.json", report), ("registration.json", registration)):
        path = out / name
        if path.exists():
            require(
                read_json(path) == json.loads(json.dumps(value)),
                f"Existing {name} differs; preserve for review",
            )
        else:
            require(not verify, f"Missing {name}; run audit first")
            out.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "verify"))
    args = parser.parse_args()
    try:
        result = prepare(ROOT, read_json(ROOT / CONFIG), verify=args.action == "verify")
    except (RuntimeError, KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"STOPPED: {exc}\n")
    logger.info(
        f"Setup verified: 5 orthomosaics, 3,242 buildings. Overall YOLO macro F1 {result['reference']['macro_f1']:.5f}."
    )
    logger.info("Pending authorization for the isolated environment. No model was installed or run.")


if __name__ == "__main__":
    main()
