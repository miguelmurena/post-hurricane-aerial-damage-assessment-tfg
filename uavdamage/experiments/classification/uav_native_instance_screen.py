"""Local preparation and common evaluation for native instance model screening."""
from __future__ import annotations

import importlib.metadata
import platform
from pathlib import Path

from uavdamage.experiments.classification import uav_pretrained_segmentation as segmentation
from uavdamage.experiments.classification import uav_pretrained_model_screen as model_screen

common = segmentation  # Historical module alias.
shared = model_screen  # Historical module alias.

ROOT = segmentation.ROOT
CONFIG = ROOT / "configs/uav_native_instance_screen_seed17.json"
OUT = ROOT / "outputs/local_context/uav_native_instance_screen_seed17"
STATE = segmentation.STATE
MODELS = ("yolo26n", "yolo11n", "rtmdet_ins_tiny")
YOLO_MODELS = MODELS[:2]
read_json, write_json, sha256, require = (
    segmentation.read_json,
    segmentation.write_json,
    segmentation.sha256,
    segmentation.require,
)


def load_config():
    experiment_config = read_json(CONFIG)
    require(tuple(experiment_config["models"]) == MODELS, "Candidate order changed")
    require(
        experiment_config["training"]["seed"] == 17
        and experiment_config["training"]["epochs"] == experiment_config["training"]["checkpoint_epoch"] == 30,
        "Only seed17 / fixed epoch30 prepared",
    )
    require(
        experiment_config["training"]["full_fine_tuning"] and experiment_config["training"]["freeze"] is None,
        "Full model adaptation required",
    )
    require(
        experiment_config["input"]["size"] == experiment_config["training"]["imgsz"] == 160
        and experiment_config["input"]["augmentation"] == "none",
        "Frozen R160 input required",
    )
    require(
        all(v == 0 for v in experiment_config["training"]["augmentation"].values()),
        "Augmentation is outside this screen",
    )
    require(
        experiment_config["input"]["reject_if_polygon_invalid_fraction_gt"] == 0.5
        and experiment_config["input"]["ignore_id"] == 255,
        "Alpha policy changed",
    )
    require(
        experiment_config["evaluation"]["confidence_threshold"]
        == experiment_config["evaluation"]["instance_match_mask_iou"]
        == 0.5,
        "Historical evaluation changed",
    )
    require(
        not experiment_config["evaluation"]["ground_truth_in_prediction"]
        and not experiment_config["authorization"]["final_event"],
        "Ground-truth prediction/final event forbidden",
    )
    require(
        experiment_config["models"]["yolo26n"]["inference_end2end"] is True
        and experiment_config["models"]["yolo11n"]["inference_end2end"] is False,
        "Inference heads changed",
    )
    require(
        experiment_config["models"]["rtmdet_ins_tiny"]["decision"] == "BLOCKED",
        "RTMDet needs isolated feasibility review",
    )
    return experiment_config


def environment_check(c):
    config = c
    require(platform.python_version() == config["environment"]["python"], "Python version changed")
    for name in ("ultralytics", "torch", "torchvision"):
        require(importlib.metadata.version(name) == config["environment"][name], f"Environment changed: {name}")
    require(config["environment"]["device"] == "cpu", "Prepared backend is CPU")


def source_pins():
    names = [
        "configs/uav_native_instance_screen_seed17.json",
        "uavdamage/experiments/classification/uav_native_instance_screen.py",
        "uavdamage/validity/uav_native_instance_validity.py",
        "uavdamage/experiments/classification/run_uav_native_instance_screen.py",
        "scripts/run_uav_native_instance_screen.sh",
        "uavdamage/experiments/classification/uav_pretrained_segmentation.py",
        "uavdamage/experiments/classification/uav_pretrained_model_screen.py",
        "uavdamage/experiments/classification/uav_mobilenet_classifier.py",
        "uavdamage/validity/yolov8_uav_validity.py",
        "uavdamage/reporting/yolov8_uav_phase9_metrics.py",
        "uavdamage/experiments/yolo/run_yolov8_uav_phase9_baseline.py",
        "uavdamage/experiments/yolo/orthomosaic/validate_yolov8_uav_orthomosaic_resampling_seed17_results.py",
        "uavdamage/validity/validate_yolov8_uav_final_event_seal.py",
        "requirements-yolov8-lock.txt",
    ]
    import ultralytics

    package = Path(ultralytics.__file__).parent
    names.extend(
        (package / p).relative_to(ROOT).as_posix()
        for p in (
            "utils/loss.py",
            "nn/tasks.py",
            "nn/modules/head.py",
            "nn/modules/block.py",
            "engine/trainer.py",
            "engine/predictor.py",
            "models/yolo/segment/train.py",
            "models/yolo/segment/predict.py",
            "data/augment.py",
            "cfg/default.yaml",
            "cfg/models/26/yolo26-seg.yaml",
            "cfg/models/11/yolo11-seg.yaml",
        )
    )
    return {p: sha256(ROOT / p) for p in names}


def weight_path(c, model_id):
    config = c
    require(model_id in YOLO_MODELS, "RTMDet is blocked pending isolated feasibility")
    return OUT / "weights" / config["models"][model_id]["weight_filename"]


def verified_weight(c, model_id):
    config = c
    p = weight_path(config, model_id)
    spec = config["models"][model_id]
    require(p.is_file(), f"Missing {p.name}; download needs separate authorization")
    require(0 < p.stat().st_size <= spec["maximum_download_bytes"], "Weight size outside bound")
    require(sha256(p) == spec["weight_sha256"], "Official weight SHA-256 mismatch")
    return p


def authorization(c, model_id, action, state=None):
    config = c
    require(model_id in YOLO_MODELS, "RTMDet remains blocked; no scientific launch")
    s = read_json(STATE) if state is None else state
    gate = s.get("native_instance_screen_seed17", {})
    require(s["current_candidate"]["candidate_id"] == config["experiment_id"], "Another candidate is current")
    require(gate.get("final_event_access_authorized") is False, "Final event guard missing")
    require(
        gate.get("status") not in {"PARTIAL_REQUIRES_REVIEW", "TIMING_PARTIAL_REQUIRES_REVIEW"},
        "A partial block must be reviewed before retry, resume or another model",
    )
    require(
        gate.get("authorized_action") == action and gate.get("authorized_model") == model_id,
        f"Miguel must separately authorize {action} for {model_id}",
    )
    require(
        gate.get("authorization_evidence") and gate.get("authorization_date"),
        "Missing explicit owner consent record",
    )
    require(
        model_id not in gate.get("consumed_manual_models", []) or action == "compare",
        "Model scope already consumed",
    )
    return gate


def registration_check(c):
    config = c
    model_screen.metrics.branch_check()
    environment_check(config)
    r = read_json(OUT / "registration.json")
    require(r["sources"] == source_pins(), "Prepared code/config/environment changed")
    require(
        sha256(OUT / "reference_metrics.json") == r["reference_metrics_sha256"],
        "Recomputed reference metrics changed",
    )
    for name, digest in r["reference_artifacts"].items():
        require(sha256(ROOT / name) == digest, f"Frozen reference changed: {name}")
    return r


def prepare(c):
    config = c
    model_screen.metrics.branch_check()
    environment_check(config)
    folds, targets, audit, target_pins = segmentation.data_and_targets(config, assets=True)
    records, control_pins = segmentation.historical_yolo(config, folds, verify_checkpoints=True)
    reference = segmentation.grouped_metrics(records, config)
    # The unchanged development population and exact targets are shared evidence.
    OUT.mkdir(parents=True, exist_ok=True)
    pins = {**target_pins, **control_pins}
    # Pin every input/fold asset, not just summary evidence.
    for fold in folds:
        pins[fold["manifest"].relative_to(ROOT).as_posix()] = sha256(fold["manifest"])
        for row in fold["rows"]:
            for kind in ("image", "validity", "label"):
                p = (fold["manifest"].parent / row[f"{kind}_path"]).resolve()
                pins[p.relative_to(ROOT).as_posix()] = row["image_file_sha256" if kind == "image" else f"{kind}_sha256"]
    pins[config["reference_config"]] = config["reference_config_sha256"]
    pins[config["reference_preparation"]] = config["reference_preparation_sha256"]
    write_json(OUT / "reference_metrics.json", reference)
    write_json(
        OUT / "preparation_audit.json",
        {
            **audit,
            "exact_targets": len(targets),
            "scientific_runs": 0,
            "pretrained_inference": 0,
            "downloads": 0,
            "installations": 0,
            "planned_runs": 15,
            "authorized_runs": 0,
            "rtmdet_status": config["models"][MODELS[2]]["technical_status"],
        },
    )
    r = {"status": "PREPARED_NO_SCIENTIFIC_EXECUTION", "sources": source_pins(), "reference_artifacts": pins,
         "reference_metrics_sha256": sha256(OUT / "reference_metrics.json")}
    path = OUT / "registration.json"
    if path.exists():
        require(read_json(path) == r, "Preparation changed; preserve old registration for review")
    else:
        write_json(path, r)
    return audit


def training_arguments(c, fold, model_id, folder, *, timing=False):
    config = c
    from uavdamage.experiments.yolo.run_yolov8_uav_phase9_baseline import training_arguments as historical
    run = {"dataset_yaml": fold["info"]["dataset_yaml"], "environment": config["environment"],
           "training": {**config["training"], "run_name": model_id}}
    args = historical(run, folder)
    # optimizer=auto has the same four-class/iteration rule as the verified control.
    # Do not copy the public 300-epoch augmentation/MuSGD recipe into this screen.
    args.update(freeze=None, end2end=config["models"][model_id]["inference_end2end"])
    if timing:
        args.update(epochs=1, val=False, plots=False)
    return args


def transfer_report(model, weights):
    """Require exact transfer outside shape-changing four-class heads."""
    source = weights.float().state_dict()
    target = model.state_dict()
    require(set(source) == set(target), "Checkpoint topology differs from the prepared native architecture")
    skipped = [k for k in target if source[k].shape != target[k].shape]
    class_prefixes = ("model.23.cv3.", "model.23.one2one_cv3.", "model.23.proto.semseg.2.")
    require(
        all(k.startswith(class_prefixes) for k in skipped),
        "Non-classification pretrained weights would be lost",
    )
    require(skipped, "Expected adaptation from 80 COCO to four damage classes")
    model.load(weights, verbose=False)
    restored = model.state_dict()
    transferred = [k for k in target if k not in skipped]
    require(
        all(__import__("torch").equal(restored[k], source[k]) for k in transferred),
        "Pretrained transfer incomplete",
    )
    return {
        "transferred_tensors": len(transferred),
        "class_head_shape_changes": skipped,
        "all_compatible_weights_exact": True,
        "random_backbone_fallback": False,
    }


def check_weights(c, model_id):
    config = c
    import torch
    from ultralytics import YOLO
    from uavdamage.validity.uav_native_instance_validity import NativeValiditySegmentationModel
    p = verified_weight(config, model_id)
    torch.set_num_threads(config["training"]["threads"])
    original = YOLO(str(p), task="segment")
    require(original.model.model[-1].nc == 80, "Expected official COCO checkpoint")
    require(original.model.end2end == config["models"][model_id]["inference_end2end"], "Native head differs")
    torch.manual_seed(17)
    adapted = NativeValiditySegmentationModel(config["models"][model_id]["architecture"], nc=4, verbose=False)
    report = transfer_report(adapted, original.model)
    adapted.eval()
    with torch.inference_mode():
        output = adapted(torch.zeros(2, 3, 160, 160))
    report.update(status="PASS", config_sha256=sha256(CONFIG), sources=source_pins(),
                  weight_sha256=sha256(p), synthetic_only=True, scientific_inference=0,
                  finite_output=_all_finite(output))
    require(report["finite_output"], "Synthetic real-weight outputs are nonfinite")
    write_json(OUT / f"{model_id}_weight_check.json", report)
    return report


def _all_finite(value):
    import torch
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(_all_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_finite(v) for v in value)
    return True


def technical_receipt_check(c, model_id):
    config = c
    r = read_json(OUT / f"{model_id}_weight_check.json")
    require(r["status"] == "PASS" and r["config_sha256"] == sha256(CONFIG) and
            r["sources"] == source_pins() and r["weight_sha256"] == sha256(verified_weight(config, model_id)),
            "Real-weight technical check absent or stale")


def evaluate_yolo(c, model, rows, fold, targets, folder, representatives, model_id):
    """RGB-only native predictions followed by the unchanged common evaluator."""
    config = c
    records = []
    for row in rows:
        image_path = (fold["manifest"].parent / row["image_path"]).resolve()
        # Target masks/labels are loaded only AFTER prediction.
        result = model.predict(
            str(image_path),
            imgsz=160,
            device="cpu",
            conf=0.001,
            iou=0.7,
            max_det=300,
            retina_masks=True,
            save=False,
            end2end=config["models"][model_id]["inference_end2end"],
            verbose=False,
        )[0]
        instances = []
        if len(result.boxes):
            require(
                result.masks is not None and len(result.masks.data) == len(result.boxes), "Missing native masks"
            )
            masks = result.masks.data.cpu().numpy() > 0.5
            require(masks.shape[1:] == (160, 160), "Mask geometry changed")
            for mask, cls, score, box in zip(
                masks,
                result.boxes.cls.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.xyxy.tolist(),
                strict=True,
            ):
                instances.append(
                    {"mask": mask, "class_id": int(cls), "confidence": float(score), "native_box": box}
                )
        instances.sort(key=lambda i: (-i["confidence"], i["class_id"]))
        _, target, valid = segmentation.load_supervision(row, fold["manifest"], targets[row["sample_id"]])
        record = segmentation.evaluate_instances(row, instances, target, valid)
        # Preserve actual predicted-box IoU as a diagnostic too.
        for p, instance in zip(record["predictions"], instances, strict=True):
            p["native_box_iou"] = segmentation.box_iou(instance["native_box"], segmentation.mask_box(target))
        records.append(record)
        segmentation.save_instances(folder / "masks" / f"{row['sample_id']}.npz", instances)
        if row["sample_id"] in representatives:
            segmentation.save_visual(
                row, fold["manifest"], target, instances, folder / "visuals" / f"{row['sample_id']}.png"
            )
    segmentation.validate_records(records, rows)
    write_json(folder / "predictions.json", records)
    return records


def verify_result(c, model_id):
    config = c
    folder = OUT / "models" / model_id
    receipt = read_json(folder / "complete.json")
    require(
        receipt["config_sha256"] == sha256(CONFIG) and receipt["sources"] == source_pins(),
        "Result provenance changed",
    )
    for name, digest in receipt["artifacts"].items():
        require(sha256(folder / name) == digest, f"Result artifact changed: {name}")
    folds, targets, _, _ = segmentation.data_and_targets(config, assets=True)
    stored = read_json(folder / "predictions.json")
    recomputed = []
    for fold in folds:
        fid = fold["info"]["fold_id"]
        for row in fold["val"]:
            instances = segmentation.load_instances(folder / fid / "masks" / f"{row['sample_id']}.npz")
            _, target, valid = segmentation.load_supervision(row, fold["manifest"], targets[row["sample_id"]])
            recomputed.append(segmentation.evaluate_instances(row, instances, target, valid))
    segmentation.validate_records(recomputed, folds[0]["rows"])
    # Ignore the optional native-box diagnostic when checking common geometry.
    cleaned = [
        {**r, "predictions": [{k: v for k, v in p.items() if k != "native_box_iou"} for p in r["predictions"]]}
        for r in stored
    ]
    require(recomputed == cleaned, "Saved masks fail to reproduce common evaluation")
    require(
        segmentation.grouped_metrics(recomputed, config) == read_json(folder / "metrics.json"), "Metrics changed"
    )
    return read_json(folder / "metrics.json")


def comparison(c):
    config = c
    metrics = {"yolov8n": read_json(OUT / "reference_metrics.json")}
    for model_id in YOLO_MODELS:
        if (OUT / "models" / model_id / "complete.json").is_file():
            metrics[model_id] = verify_result(config, model_id)
    rules = {k: segmentation.safeguards(metrics["yolov8n"], v, config) for k, v in metrics.items() if k != "yolov8n"}
    report = {
        "models": metrics,
        "guardrails": rules,
        "scientific_decision": "PENDING",
        "rtmdet": "BLOCKED: isolated feasibility, validity integration and weight pin pending",
        "claim_boundary": config["claim_boundary"],
        "automatically_selected_winner": None,
    }
    write_json(OUT / "comparison.json", report)
    lines = [
        "# Comparación de segmentación y daño",
        "",
        "Mismos edificios, fuentes y evaluación; prioridad: daños graves.",
        "",
        "| Modelo | Macro F1 | Recall grave | Graves omitidos | Falsas alertas | Cobertura | IoU edificio | Dice |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, value in metrics.items():
        p = value["pooled"]
        lines.append(
            f"| {key} | {p['macro_f1']:.4f} | {p['combined_major_destroyed_recall']:.4f} | "
            f"{p['dangerous_false_negative_count']} | {p['severe_false_positive_alerts_total']} | "
            f"{p['building_coverage']:.4f} | {p['ignore_aware_foreground_mean_iou']:.4f} | "
            f"{p['ignore_aware_dice']:.4f} |"
        )
    lines += [
        "",
        f"Resultados nuevos completos: {len(metrics) - 1}/3. RTMDet permanece bloqueado.",
        "Sin ganador automático. Una semilla es una comparación preliminar; Laura sigue sellado.",
        "Las máscaras se predicen dentro de recortes centrados en edificios; no se evalúa descubrimiento "
        "en imágenes completas.",
        "comparison.json contiene clases, fuentes/eventos/modalidad, AP, calibración y salvaguardas.",
        "",
    ]
    (OUT / "comparison_es.md").write_text("\n".join(lines))
    return OUT / "comparison_es.md"
