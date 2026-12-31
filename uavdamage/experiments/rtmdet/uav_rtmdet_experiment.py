"""Frozen data, provenance and saved-mask evaluation for five RTMDet rounds."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch

from uavdamage._logging import get_logger
from uavdamage.experiments.classification import uav_pretrained_segmentation as segmentation
from uavdamage.experiments.rtmdet import prepare_uav_rtmdet_five_orthomosaics as metadata_audit  # noqa: F401 - keep the original module import and its initialization.

logger = get_logger(__name__)

common = segmentation  # Historical module alias.

ROOT = segmentation.ROOT
CONFIG = ROOT / "configs/uav_rtmdet_execution_seed17.json"
OUT = ROOT / "outputs/local_context/uav_rtmdet_five_orthomosaics_seed17/execution_20261018"
STATE = segmentation.STATE
ENV = ROOT / "outputs/local_context/uav_rtmdet_five_orthomosaics_seed17/environment/venv"
read_json, write_json, sha256, require = (
    segmentation.read_json,
    segmentation.write_json,
    segmentation.sha256,
    segmentation.require,
)
SOURCES = (
    "configs/uav_rtmdet_execution_seed17.json",
    "uavdamage/experiments/rtmdet/uav_rtmdet_adapter.py",
    "uavdamage/experiments/rtmdet/uav_rtmdet_experiment.py",
    "uavdamage/experiments/rtmdet/run_uav_rtmdet.py",
    "scripts/run_uav_rtmdet.sh",
    "tests/test_uav_rtmdet_adapter.py",
    "docs/preprocessing/uav_rtmdet_execution_seed17.md",
    "uavdamage/experiments/classification/uav_pretrained_segmentation.py",
    "uavdamage/experiments/classification/uav_pretrained_model_screen.py",
    "uavdamage/experiments/classification/uav_mobilenet_classifier.py",
    "uavdamage/reporting/yolov8_uav_phase9_metrics.py",
    "uavdamage/experiments/yolo/orthomosaic/validate_yolov8_uav_orthomosaic_resampling_seed17_results.py",
    "requirements-rtmdet-feasibility-lock.txt",
)


@contextmanager
def offline():
    def denied(*args, **kwargs):
        raise RuntimeError("External requests are forbidden in model execution")
    with patch("socket.socket.connect", denied), patch("socket.create_connection", denied), \
            patch("urllib.request.urlopen", denied), patch("requests.sessions.Session.request", denied):
        yield


def load_config():
    experiment_config = read_json(CONFIG)
    require(
        experiment_config["protocol"]["source_folds"] == 5
        and experiment_config["protocol"]["evaluation_buildings"] == 3242,
        "Five full source rounds required",
    )
    require(
        experiment_config["training"]["epochs"] == experiment_config["training"]["checkpoint_epoch"] == 30
        and experiment_config["training"]["seed"] == 17
        and experiment_config["training"]["device"] == "cpu",
        "Only fixed epoch30/seed17/CPU is prepared",
    )
    require(
        experiment_config["evaluation"]["confidence_threshold"]
        == experiment_config["evaluation"]["instance_match_mask_iou"]
        == 0.5,
        "Frozen evaluation thresholds differ",
    )
    require(
        experiment_config["authorization"]["manual_terminal_only"]
        and not experiment_config["authorization"]["assistant_scientific_execution"]
        and not experiment_config["authorization"]["final_event"],
        "Manual-only/no-final-event scope required",
    )
    return experiment_config


def environment_check():
    import sys
    require(Path(sys.prefix).resolve() == ENV.resolve() and platform.machine() == "arm64"
            and platform.python_version() == "3.11.10", "Use the isolated native RTMDet environment")
    for name, version in dict(torch="2.1.2", torchvision="0.16.2", numpy="1.26.4",
                              mmcv="2.1.0", mmengine="0.10.7", mmdet="3.3.0").items():
        require(importlib.metadata.version(name) == version, f"Isolated version differs: {name}")


def source_pins():
    paths = [ROOT / name for name in SOURCES]
    import mmdet
    import mmcv
    package = Path(mmdet.__file__).parent
    paths += [package / name for name in ("models/dense_heads/rtmdet_ins_head.py",
              "models/dense_heads/rtmdet_head.py", "models/losses/dice_loss.py",
              "models/task_modules/assigners/dynamic_soft_label_assigner.py",
              "models/data_preprocessors/data_preprocessor.py")]
    paths += list((package / ".mim/configs/rtmdet").glob("*.py"))
    paths += list(Path(mmcv.__file__).parent.glob("_ext*.so"))
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}


def data(c, *, assets=False):
    config = c
    return segmentation.data_and_targets(config, assets=assets)


def weight(c):
    config = c
    p = ROOT / config["weight"]["local_path"]
    require(config["weight"]["sha256"] is not None and p.is_file(), "Official weights not acquired/pinned yet")
    require(p.stat().st_size == config["weight"]["size_bytes"] and sha256(p) == config["weight"]["sha256"],
            "Pretrained file size/hash differs")
    return p


def prepare(c):
    config = c
    segmentation.shared.metrics.branch_check()
    environment_check()
    folds, targets, audit, target_pins = data(config, assets=True)
    reference, pins = segmentation.historical_yolo(config, folds, verify_checkpoints=True)
    metrics = segmentation.grouped_metrics(reference, config)
    require(abs(metrics["pooled"]["macro_f1"] - .42357982120034654) < 1e-12,
            "Global YOLO reference differs")
    pins.update(target_pins)
    for fold in folds:
        pins[fold["manifest"].relative_to(ROOT).as_posix()] = sha256(fold["manifest"])
    for row in folds[0]["rows"]:
        for kind in ("image", "validity", "label"):
            p = (folds[0]["manifest"].parent / row[f"{kind}_path"]).resolve()
            pins[p.relative_to(ROOT).as_posix()] = row["image_file_sha256" if kind == "image" else f"{kind}_sha256"]
    frozen = {"source_pins": source_pins(), "input_reference_pins": pins,
              "config_sha256": sha256(CONFIG), "target_count": len(targets),
              "reference_metrics_sha256": hashlib.sha256(json.dumps(metrics, sort_keys=True).encode()).hexdigest(),
              "weight_sha256": config["weight"]["sha256"]}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, value in (("reference_metrics.json", metrics), ("reference_predictions.json", reference),
                        ("registration.json", frozen)):
        p = OUT / name
        if p.exists():
            require(read_json(p) == value, f"Preserve changed preparation: {name}")
        else:
            write_json(p, value)
    write_json(OUT / "preparation_audit.json", {**audit, "source_folds": 5, "evaluation_buildings": 3242,
               "scientific_trainings": 0, "new_inference": 0, "final_event_reads": 0})
    return folds, targets, audit


def verify(c, *, assets=True):
    config = c
    segmentation.shared.metrics.branch_check()
    environment_check()
    r = read_json(OUT / "registration.json")
    require(
        r["source_pins"] == source_pins() and r["config_sha256"] == sha256(CONFIG),
        "Prepared source/config changed",
    )
    for name, digest in r["input_reference_pins"].items():
        require(sha256(ROOT / name) == digest, f"Registered input/reference differs: {name}")
    return data(config, assets=assets)


def rgb(row, manifest):
    with Image.open(manifest.parent / row["image_path"]) as image:
        result = np.asarray(image.convert("RGB")).copy()
    require(result.shape == (160, 160, 3), "R160 RGB required")
    return result


class BuildingDataset(torch.utils.data.Dataset):
    def __init__(self, rows, manifest, targets):
        self.rows, self.manifest, self.targets = rows, manifest, targets

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from uavdamage.experiments.rtmdet.uav_rtmdet_adapter import training_item
        row = self.rows[index]
        _, building, valid = segmentation.load_supervision(row, self.manifest, self.targets[row["sample_id"]])
        points = [float(x) for x in (self.manifest.parent / row["label_path"]).read_text().split()[1:]]
        x, y = points[::2], points[1::2]
        box = [min(x) * 160, min(y) * 160, max(x) * 160, max(y) * 160]
        return training_item(rgb(row, self.manifest), building, valid, int(row["class_id"]), box)


def loader(rows, manifest, targets, batch=16, *, epoch=None):
    dataset = BuildingDataset(rows, manifest, targets)
    generator = torch.Generator().manual_seed(17 + (epoch or 0))
    return torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=epoch is not None,
                                      generator=generator, num_workers=0, collate_fn=list, drop_last=False)


def evaluate(c, model, rows, fold, targets, folder, representatives):
    from uavdamage.experiments.rtmdet.uav_rtmdet_adapter import predict_rgb
    model.eval()
    records, mask_pins = [], {}
    mask_dir = folder / "masks"
    mask_dir.mkdir()
    for index, row in enumerate(rows):
        image = rgb(row, fold["manifest"])
        # Annotation/alpha enter scoring only after predictions are complete.
        instances = predict_rgb(model, image)
        _, target, valid = segmentation.load_supervision(row, fold["manifest"], targets[row["sample_id"]])
        records.append(segmentation.evaluate_instances(row, instances, target, valid))
        path = mask_dir / f"{row['sample_id']}.npz"
        masks = np.stack([i["mask"] for i in instances]) if instances else np.zeros((0, 160, 160), dtype=bool)
        np.savez_compressed(path, masks=np.packbits(masks, axis=-1), count=len(masks),
                            labels=np.array([i["class_id"] for i in instances], dtype=np.int64),
                            scores=np.array([i["confidence"] for i in instances], dtype=np.float64))
        mask_pins[path.relative_to(folder).as_posix()] = sha256(path)
        if row["sample_id"] in representatives:
            sheet = Image.new("RGB", (480, 180), "white")
            draw = ImageDraw.Draw(sheet)
            truth, predicted = image.copy(), image.copy()
            truth[target & valid] = (0, 220, 0)
            for instance in instances:
                if instance["confidence"] >= .5:
                    predicted[instance["mask"] & valid] = (220, 70, 20)
            for i, (title, picture) in enumerate((("RGB", image), ("GT", truth), ("Prediction >=0.5", predicted))):
                draw.text((i * 160 + 2, 1), title, fill="black")
                sheet.paste(Image.fromarray(picture), (i * 160, 20))
            sheet.save(folder / f"representative_{row['sample_id']}.png")
        if (index + 1) % 100 == 0:
            logger.info(f"Evaluation: {index + 1}/{len(rows)}", extra={"flush": True})
    write_json(folder / "predictions.json", records)
    write_json(folder / "mask_hashes.json", mask_pins)
    return records


def report(c, records, timings):
    config = c
    segmentation.validate_records(records, data(config, assets=False)[0][0]["rows"])
    result = segmentation.grouped_metrics(records, config)
    ref = read_json(OUT / "reference_metrics.json")
    a, b = ref["pooled"], result["pooled"]
    cells = []
    for source in ref["source_file"]:
        for name in ("major damage", "destroyed"):
            x, y = (
                ref["source_file"][source]["class_metrics"][name],
                result["source_file"][source]["class_metrics"][name],
            )
            if x["support"] >= 20:
                cells.append(
                    {
                        "source": source,
                        "class": name,
                        "support": x["support"],
                        "delta_recall": y["recall"] - x["recall"],
                    }
                )
    safeguards = {
        "global_macro_f1_improves": b["macro_f1"] > a["macro_f1"],
        "severe_recall_improves": b["combined_major_destroyed_recall"] > a["combined_major_destroyed_recall"],
        "severe_misses_not_increased": b["severe_false_negatives"] <= a["severe_false_negatives"],
        "equal_source_macro_f1_floor": result["equal_source_macro_f1"] - ref["equal_source_macro_f1"] >= -0.01,
        "supported_minority_cells": all(x["delta_recall"] >= -0.05 for x in cells),
    }
    comparison = {
        "yolov8n": ref,
        "rtmdet": result,
        "safeguards": safeguards,
        "supported_cells": cells,
        "timings": timings,
        "scientific_decision": "PENDING",
        "claim_boundary": config["claim_boundary"],
    }
    comparison['cost'] = {
        'historical_yolo_training_seconds': config['cost']['historical_training_seconds'],
        'rtmdet_training_validation_seconds': sum(
            t['training_seconds'] + t['validation_seconds'] for t in timings
        ),
        'rtmdet_inference_scoring_saving_seconds': sum(t['inference_scoring_saving_seconds'] for t in timings),
        'framework_hardware_timing_comparison_is_approximate': True,
    }
    comparison['cost']['observed_training_ratio'] = (
        comparison['cost']['rtmdet_training_validation_seconds'] / config['cost']['historical_training_seconds']
    )
    write_json(OUT / "comparison.json", comparison)
    lines = [
        "# RTMDet frente a YOLOv8 nano",
        "",
        "Cinco rondas 4+1; 3.242 edificios evaluados una vez. Época30, semilla17.",
        "",
        "| Sistema | Macro F1 global | F1 ponderado | Exactitud equilibrada | Recall grave | Graves "
        "omitidos | Falsas alertas graves | IoU foreground | Dice |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, p in (("YOLOv8 nano", a), ("RTMDet", b)):
        lines.append(
            f"| {name} | {p['macro_f1']:.5f} | {p['weighted_f1']:.5f} | {p['balanced_accuracy']:.5f} | "
            f"{p['combined_major_destroyed_recall']:.5f} | {p['severe_false_negatives']} | "
            f"{p['severe_false_positive_alerts_total']} | {p['ignore_aware_foreground_mean_iou']:.5f} | "
            f"{p['ignore_aware_dice']:.5f} |"
        )
    lines += [
        "",
        f"Controles satisfechos: {sum(safeguards.values())}/{len(safeguards)}. Decisión científica: PENDING.",
        '',
        f"Cambio de macro F1 global: {b['macro_f1'] - a['macro_f1']:+.5f}. Tiempo observado de "
        f"entrenamiento/validación: {comparison['cost']['rtmdet_training_validation_seconds'] / 3600:.2f} h; "
        f"razón aproximada frente al histórico YOLO: {comparison['cost']['observed_training_ratio']:.2f}.",
        '',
        'La medida previa de tiempo fue una estimación. El informe separa entrenamiento e inferencia; no '
        'selecciona épocas ni umbrales por el resultado.',
        "",
        "El JSON conserva las matrices de confusión, métricas por clase/fuente/evento/modalidad, "
        "calibración y segmentación.",
        '',
        'Revisar especialmente major damage y destroyed por fuente: Idalia solo contiene un destroyed. '
        'El informe conserva también las celdas pequeñas; el control de caída de recall solo se aplica '
        'con soporte >=20.',
        '',
        'Cambian arquitectura, pérdidas, optimizador y versiones del software; la comparación evalúa '
        'sistemas completos. Una mejor cifra COCO no garantiza una mejora aquí.',
        "",
        "Una semilla y fuentes de desarrollo conocidas; no es una evaluación de Laura ni prueba de "
        "generalización a eventos nuevos.",
    ]
    (OUT / "resultado_es.md").write_text("\n".join(lines) + "\n")
    return comparison
