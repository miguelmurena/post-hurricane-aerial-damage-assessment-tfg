"""Additive four-source training / fixed Kennedy evaluation preparation.

Reuse the pinned historical implementation and masks without changing its files
or reopening its consumed authorization. A fresh output root isolates repeats.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

from uavdamage.experiments.hybrid import uav_hybrid_finetune as fine_tuning

ft = fine_tuning  # Historical module alias.

ROOT = fine_tuning.ROOT
CONFIG = ROOT / "configs/uav_hybrid_fixed_kennedy_seed17.json"
OUT = ROOT / "outputs/local_context/uav_hybrid_fixed_kennedy_seed17"
STATE = fine_tuning.STATE
EXPERIMENT = "UAV-HYBRID-FIXED-KENNEDY-R160-S17"
NAMESPACE = "hybrid_fixed_kennedy_seed17"
HISTORICAL_CONFIG = ROOT / "configs/uav_hybrid_finetune_seed17.json"
read_json, write_json, require, sha256 = (
    fine_tuning.read_json,
    fine_tuning.write_json,
    fine_tuning.require,
    fine_tuning.sha256,
)
PROTOCOL = {
    "training_sources": 4, "evaluation_sources": 1, "inner_selection_sources": 0,
    "epochs": 30, "checkpoint_epoch": 30, "early_stopping": False,
    "validation_loss": "logging_only_no_selection", "seed": 17, "device": "cpu",
    "threads": 4, "new_yolo_trainings": 0, "new_yolo_inference": 0,
    "new_classifier_trainings": 2, "total_classifier_epochs": 60,
    "initialization": "original_local_pretrained_weights_not_previous_UAV_checkpoints",
}
SOURCE_FILES = (
    "configs/uav_hybrid_fixed_kennedy_seed17.json",
    "uavdamage/experiments/hybrid/uav_hybrid_fixed_kennedy.py",
    "uavdamage/experiments/hybrid/run_uav_hybrid_fixed_kennedy.py",
    "scripts/run_uav_hybrid_fixed_kennedy.sh",
    "tests/test_uav_hybrid_fixed_kennedy.py",
    "docs/preprocessing/uav_hybrid_fixed_kennedy_seed17.md",
)


def load_config():
    spec = read_json(CONFIG)
    require(spec["experiment_id"] == EXPERIMENT, "Wrong fixed-holdout experiment")
    require(
        ROOT / spec["historical_config"] == HISTORICAL_CONFIG
        and sha256(HISTORICAL_CONFIG) == spec["historical_config_sha256"],
        "Historical recipe changed",
    )
    require(ROOT / spec["local_output_root"] == OUT, "Separate repeat output root required")
    require(spec["protocol"] == PROTOCOL, "Only the historical four-plus-one fixed30 protocol is prepared")
    auth = spec["authorization"]
    require(
        auth["preparation"] is True
        and auth["manual_terminal_only"] is True
        and all(
            auth[k] is False
            for k in (
                "assistant_scientific_execution",
                "final_event",
                "downloads",
                "installations",
                "external_services",
                "partial_retry_resume",
            )
        ),
        "Manual/local-only authorization changed",
    )
    # Load the historical config before temporarily redirecting its globals.
    require(fine_tuning.CONFIG == HISTORICAL_CONFIG, "Historical module already redirected")
    experiment_config = deepcopy(fine_tuning.load_config())
    fold = experiment_config["folds"][0]
    expected = {
        "fold_id": "fold_01_kennedy_green",
        "source": fold["held_out_source"],
        "train_buildings": 2254,
        "evaluation_buildings": 988,
        "train_sources": [v["held_out_source"] for v in experiment_config["folds"][1:]],
    }
    require(
        spec["holdout"] == expected
        and fold["train_crops"] == 2254
        and fold["validation_crops"] == 988
        and bool(fold["reuse_cache"]),
        "Fixed Kennedy population changed",
    )
    experiment_config.update(
        experiment_id=EXPERIMENT,
        local_output_root=spec["local_output_root"],
        folds=[fold],
        claim_boundary=spec["claim_boundary"],
        fixed_holdout=spec["holdout"],
        fixed_protocol=PROTOCOL.copy(),
    )
    experiment_config["authorization"].update(auth)
    experiment_config["authorization"]["scope"] = (
        "Fresh full MobileNet and DINO only, four TRAIN sources and fixed Kennedy evaluation."
    )
    experiment_config["segmenter"]["planned_shared_inference_cases"] = 0
    experiment_config["planned_budget"] = {
        "source_folds": 1,
        "shared_yolo_trainings": 0,
        "new_shared_yolo_inference_cases": 0,
        "classifier_trainings": 2,
        "epochs_per_classifier": 30,
        "total_classifier_epochs": 60,
    }
    return experiment_config


@contextmanager
def historical_runtime():
    """Redirect only output/provenance globals, restoring them even on failure."""
    previous = fine_tuning.CONFIG, fine_tuning.OUT
    fine_tuning.CONFIG, fine_tuning.OUT = CONFIG, OUT
    try:
        yield
    finally:
        fine_tuning.CONFIG, fine_tuning.OUT = previous


@contextmanager
def no_model_execution():
    """Preparation and saved-result checks must never construct/run models."""
    with (
        patch.object(
            fine_tuning, "build_model", side_effect=RuntimeError("No models during preparation/review")
        ),
        patch.object(fine_tuning.hybrid, "load_segmenter", side_effect=RuntimeError("No new YOLO execution")),
        patch.object(
            fine_tuning.torch.nn.Module,
            "_call_impl",
            side_effect=RuntimeError("No forward during preparation/review"),
        ),
    ):
        yield


def audit_split(c, folds):
    config = c
    require(len(folds) == 1, "Only fixed Kennedy is prepared")
    fold = folds[0]
    train_sources = {r["source_file"] for r in fold["train"]}
    evaluation_sources = {r["source_file"] for r in fold["val"]}
    require(train_sources == set(config["fixed_holdout"]["train_sources"]), "Four TRAIN sources changed")
    require(evaluation_sources == {config["fixed_holdout"]["source"]} and train_sources.isdisjoint(evaluation_sources),
            "Orthomosaic leakage")
    require((len(fold["train"]), len(fold["val"])) == (2254, 988), "Complete building population changed")
    # The historical common audit separately checks group, raw-hash and alpha isolation.
    train_ids = {r["sample_id"] for r in fold["train"]}
    require(train_ids.isdisjoint(r["sample_id"] for r in fold["val"]), "Building leakage")
    return {"train_sources": sorted(train_sources), "evaluation_sources": sorted(evaluation_sources),
            "train_buildings": 2254, "evaluation_buildings": 988, "inner_selection_sources": 0,
            "source_and_building_overlap": 0}


def prepare(c):
    config = c
    with historical_runtime(), no_model_execution():
        audit = fine_tuning.prepare(config)
        folds, targets, _, _ = fine_tuning.data(config)
        split = audit_split(config, folds)
        # Verify complete historical masks. There is no segmenter fallback.
        for fold in folds:
            fine_tuning.verify_cache(config, fold, targets)
        registration = read_json(OUT / "registration.json")
        for name in (*SOURCE_FILES, HISTORICAL_CONFIG.relative_to(ROOT).as_posix()):
            registration["sources"][name] = sha256(ROOT / name)
        audit.update(
            fixed_holdout_audit=split,
            protocol=PROTOCOL,
            new_yolo_inference=0,
            repeat_not_improvement_evidence=True,
            previous_outputs_overwritten=False,
        )
        write_json(OUT / "preparation_audit.json", audit)
        registration["input_reference_pins"][(OUT / "preparation_audit.json").relative_to(ROOT).as_posix()] = sha256(
            OUT / "preparation_audit.json"
        )
        write_json(OUT / "registration.json", registration)
    return audit


def registration_check(c):
    config = c
    with historical_runtime(), no_model_execution():
        registration = fine_tuning.registration_check(config)
        folds, targets, _, _ = fine_tuning.data(config)
        audit_split(config, folds)
        for fold in folds:
            fine_tuning.verify_cache(config, fold, targets)
    return folds, targets, registration


def comparison(c, folds, targets):
    config = c
    with historical_runtime(), no_model_execution():
        report = fine_tuning.comparison(config, folds, targets)
    text = report.read_text()
    text += ("\nProtocolo 4+1 fijo: San Carlos, Ft. Myers, Ida e Idalia para entrenar; "
             "Kennedy Green completo para evaluar (2.254 / 988 edificios). No hay partición interna.\n"
             "Sin parada anticipada: siempre época30; la pérdida de evaluación solo se registra. "
             "No se elige una época, umbral o modelo durante la ejecución.\n"
             "YOLO y sus máscaras se reutilizan; los dos clasificadores empiezan desde los pesos "
             "preentrenados originales. Los modelos UAV anteriores se conservan.\n"
             "Esta repetición de la misma receta no incorpora nuevo control de sobreajuste ni "
             "demuestra mejora. Resultados limitados a Kennedy, ya utilizado en desarrollo; "
             "no son una evaluación conjunta de los cinco ni del evento final.\n")
    report.write_text(text)
    return report
