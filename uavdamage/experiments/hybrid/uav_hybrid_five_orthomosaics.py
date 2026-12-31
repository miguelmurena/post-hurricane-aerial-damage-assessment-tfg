"""Complete five source holdouts without repeating finished scientific work."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import io
from contextlib import redirect_stdout

from uavdamage.experiments.hybrid import uav_hybrid_finetune as fine_tuning
from uavdamage.experiments.hybrid.uav_hybrid_fixed_kennedy import no_model_execution

ft = fine_tuning  # Historical module alias.

ROOT, STATE = fine_tuning.ROOT, fine_tuning.STATE
CONFIG = ROOT / "configs/uav_hybrid_five_orthomosaics_seed17.json"
OUT = ROOT / "outputs/local_context/uav_hybrid_five_orthomosaics_seed17"
HISTORICAL_CONFIG = ROOT / "configs/uav_hybrid_finetune_seed17.json"
HISTORICAL_OUT = ROOT / "outputs/local_context/uav_hybrid_finetune_seed17"
KENNEDY_CONFIG = ROOT / "configs/uav_hybrid_fixed_kennedy_seed17.json"
KENNEDY_OUT = ROOT / "outputs/local_context/uav_hybrid_fixed_kennedy_seed17"
EXPERIMENT, NAMESPACE = "UAV-HYBRID-FIVE-ORTHO-R160-S17", "hybrid_five_orthomosaics_seed17"
read_json, write_json, require, sha256 = (
    fine_tuning.read_json,
    fine_tuning.write_json,
    fine_tuning.require,
    fine_tuning.sha256,
)
PROTOCOL = {"source_folds": 5, "training_sources_per_fold": 4, "evaluation_sources_per_fold": 1,
            "evaluation_buildings": 3242, "each_building_evaluated_once": True, "inner_sources": 0,
            "epochs": 30, "checkpoint_epoch": 30, "early_stopping": False, "seed": 17,
            "device": "cpu", "threads": 4, "new_yolo_trainings": 0, "new_yolo_inference": 0,
            "new_mobilenet_trainings": 0, "new_dino_trainings": 4, "new_classifier_epochs": 120}
SOURCE_FILES = (
    "configs/uav_hybrid_five_orthomosaics_seed17.json",
    "uavdamage/experiments/hybrid/uav_hybrid_five_orthomosaics.py",
    "uavdamage/experiments/hybrid/run_uav_hybrid_five_orthomosaics.py",
    "scripts/run_uav_hybrid_five_orthomosaics.sh",
    "tests/test_uav_hybrid_five_orthomosaics.py",
    "docs/preprocessing/uav_hybrid_five_orthomosaics_seed17.md",
)


def load_config():
    spec = read_json(CONFIG)
    require(
        spec["experiment_id"] == EXPERIMENT and spec["protocol"] == PROTOCOL,
        "Only five fixed30 source holdouts are prepared",
    )
    for name, path in (("historical", HISTORICAL_CONFIG), ("kennedy", KENNEDY_CONFIG)):
        require(
            ROOT / spec[name + "_config"] == path and sha256(path) == spec[name + "_config_sha256"],
            "Pinned recipe changed",
        )
    require(ROOT / spec["local_output_root"] == OUT, "Independent output root required")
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
        "Manual/local scope changed",
    )
    require(fine_tuning.CONFIG == HISTORICAL_CONFIG, "Historical module already redirected")
    experiment_config = deepcopy(fine_tuning.load_config())
    require(
        len(experiment_config["folds"]) == 5
        and sum(f["validation_crops"] for f in experiment_config["folds"]) == 3242,
        "Five-source population changed",
    )
    experiment_config.update(
        experiment_id=EXPERIMENT,
        local_output_root=spec["local_output_root"],
        claim_boundary=spec["claim_boundary"],
        five_source_protocol=PROTOCOL.copy(),
    )
    experiment_config["authorization"].update(auth)
    for i, fold in enumerate(experiment_config["folds"]):
        fold["reuse_cache"] = (
            "outputs/local_context/uav_hybrid_single_kennedy_seed17"
            if i == 0
            else (HISTORICAL_OUT / "folds" / fold["fold_id"]).relative_to(ROOT).as_posix()
        )
        fold["reuse_cache_config"] = (
            experiment_config["frozen_reference_config"] if i == 0 else HISTORICAL_CONFIG.relative_to(ROOT).as_posix()
        )
    experiment_config["planned_budget"] = PROTOCOL.copy()
    experiment_config["segmenter"]["planned_shared_inference_cases"] = 0
    return experiment_config


def planned_folds(c):
    config = c
    return [f["fold_id"] for f in config["folds"][1:]]


@contextmanager
def cache_context(c, fold):
    config = c
    spec = next(f for f in config["folds"] if f["fold_id"] == fold["info"]["fold_id"])
    previous = fine_tuning.hybrid.CONFIG, fine_tuning.hybrid.OUT
    fine_tuning.hybrid.CONFIG, fine_tuning.hybrid.OUT = ROOT / spec["reuse_cache_config"], ROOT / spec["reuse_cache"]
    try:
        yield fine_tuning.fold_config(config, fold)
    finally:
        fine_tuning.hybrid.CONFIG, fine_tuning.hybrid.OUT = previous


@contextmanager
def runtime(*, config=None, out=None):
    """Restore per-run checkpoint and per-cache mask provenance on every exit."""
    previous = fine_tuning.CONFIG, fine_tuning.OUT, fine_tuning.cache_context
    fine_tuning.CONFIG, fine_tuning.OUT, fine_tuning.cache_context = config or CONFIG, out or OUT, cache_context
    try:
        yield
    finally:
        fine_tuning.CONFIG, fine_tuning.OUT, fine_tuning.cache_context = previous


def result_location(c, model, fold):
    config = c
    first = fold["info"]["fold_id"] == config["folds"][0]["fold_id"]
    if first:
        return KENNEDY_CONFIG, KENNEDY_OUT
    return (HISTORICAL_CONFIG, HISTORICAL_OUT) if model == "mobilenet" else (CONFIG, OUT)


def audit_coverage(c, folds):
    config = c
    sources = {f["held_out_source"] for f in config["folds"]}
    seen = set()
    populations = []
    require(len(folds) == 5 and len(sources) == 5, "All five source holdouts required")
    for f in folds:
        train_sources = {r["source_file"] for r in f["train"]}
        val_sources = {r["source_file"] for r in f["val"]}
        held_out = f["info"]["held_out_source"]
        require(
            val_sources == {held_out} and train_sources == sources - {held_out},
            "Four-plus-one source isolation changed",
        )
        train_ids = {r["sample_id"] for r in f["train"]}
        val_ids = {r["sample_id"] for r in f["val"]}
        require(
            train_ids.isdisjoint(val_ids) and seen.isdisjoint(val_ids),
            "Building leakage or duplicate evaluation",
        )
        require(len(val_ids) == len(f["val"]), "Duplicate evaluation rows")
        seen.update(val_ids)
        populations.append(
            {
                "fold_id": f["info"]["fold_id"],
                "train": len(train_ids),
                "evaluation": len(val_ids),
                "held_out_source": held_out,
            }
        )
    require(len(seen) == 3242, "Whole-set metric must cover all3242 buildings exactly once")
    return {
        "evaluation_buildings": len(seen),
        "each_building_evaluated_once": True,
        "source_folds": populations,
    }


def verify_result(c, model, fold, targets):
    experiment_config = c
    config, out = result_location(experiment_config, model, fold)
    with runtime(config=config, out=out), no_model_execution():
        return fine_tuning.verify_fold(experiment_config, model, fold, targets)


def prepare(c):
    # Check consumed historical evidence without reopening its state gate.
    experiment_config = c
    historical = fine_tuning.registration_check(fine_tuning.load_config())
    with runtime(), no_model_execution(), redirect_stdout(io.StringIO()):
        audit = fine_tuning.prepare(experiment_config)
        folds, targets, _, _ = fine_tuning.data(experiment_config)
    coverage = audit_coverage(experiment_config, folds)
    registration = read_json(OUT / "registration.json")
    registration["input_reference_pins"].update(historical["input_reference_pins"])
    for name in (
        *SOURCE_FILES,
        HISTORICAL_CONFIG.relative_to(ROOT).as_posix(),
        KENNEDY_CONFIG.relative_to(ROOT).as_posix(),
        "uavdamage/experiments/hybrid/uav_hybrid_fixed_kennedy.py",
    ):
        registration["sources"][name] = sha256(ROOT / name)
    for f in folds:
        for model in fine_tuning.MODELS:
            config, result_root = result_location(experiment_config, model, f)
            if result_root == OUT:
                continue
            verify_result(experiment_config, model, f, targets)
            folder = result_root / "models" / model / f["info"]["fold_id"]
            for p in folder.rglob("*"):
                if p.is_file():
                    registration["input_reference_pins"][p.relative_to(ROOT).as_posix()] = sha256(p)
    audit.update(
        coverage=coverage,
        classifier_trainings=4,
        epochs=120,
        new_yolo_inference=0,
        new_mobilenet_trainings=0,
        reused_mobilenet_folds=5,
        reused_dino_folds=1,
        protocol=PROTOCOL,
        original_cancelled_directories_unchanged=True,
    )
    write_json(OUT / "preparation_audit.json", audit)
    registration["input_reference_pins"][(OUT / "preparation_audit.json").relative_to(ROOT).as_posix()] = sha256(
        OUT / "preparation_audit.json"
    )
    write_json(OUT / "registration.json", registration)
    return audit


def registration_check(c):
    config = c
    with runtime(), no_model_execution():
        registration = fine_tuning.registration_check(config)
        folds, targets, _, _ = fine_tuning.data(config)
        audit_coverage(config, folds)
        for f in folds: fine_tuning.verify_cache(config, f, targets)
    return folds, targets, registration


def comparison(c, folds, targets):
    """Never label a partial DINO population as the five-source macro F1."""
    experiment_config = c
    reference = [
        r for f in folds for r in read_json(OUT / "folds" / f["info"]["fold_id"] / "reference_predictions.json")
    ]
    summaries = {"yolov8n": fine_tuning.hybrid.common.grouped_metrics(reference, experiment_config)}
    completed = {}
    provenance = {}
    for model in fine_tuning.MODELS:
        records, conditional, done = [], [], []
        for f in folds:
            config, result_root = result_location(experiment_config, model, f)
            folder = result_root / "models" / model / f["info"]["fold_id"]
            if not (folder / "complete.json").exists():
                continue
            r, q = verify_result(experiment_config, model, f, targets)
            records.extend(r)
            conditional.extend(q)
            done.append(f["info"]["fold_id"])
            provenance[model + "/" + f["info"]["fold_id"]] = {
                "root": result_root.relative_to(ROOT).as_posix(),
                "config_sha256": sha256(config),
                "completion_sha256": sha256(folder / "complete.json"),
            }
        completed[model] = done
        if len(done) == 5:
            require(
                len(records) == 3242 and len({r["sample_id"] for r in records}) == 3242,
                "Incomplete/duplicate whole-set metric",
            )
            summaries[model] = fine_tuning.hybrid.common.grouped_metrics(records, experiment_config)
            summaries[model].update(
                conditional_classifier=fine_tuning.hybrid.shared.metrics.grouped_metrics(conditional),
                conditional_classifier_denominator=len(conditional),
                conditional_classifier_excluded_misses=len(records) - len(conditional),
            )
    guards = {
        model: fine_tuning.hybrid.common.safeguards(summaries["yolov8n"], result, experiment_config)
        for model, result in summaries.items()
        if model != "yolov8n"
    }
    write_json(
        OUT / "comparison.json",
        {
            "evaluation_buildings": 3242,
            "evaluation_sources": 5,
            "models": summaries,
            "completed_folds": completed,
            "provenance": provenance,
            "guardrails_vs_yolo": guards,
            "scientific_decision": "PENDING",
            "claim_boundary": experiment_config["claim_boundary"],
        },
    )
    lines = [
        "# Comparación de los cinco ortomosaicos",
        "",
        "3.242 edificios; cada uno se evalúa una vez, con un modelo entrenado en los otros cuatro ortomosaicos.",
        "Semilla17,30 épocas fijas; siempre última época. Misma partición y máscaras en los tres sistemas.",
        "",
        "| Sistema | Macro F1 conjunto | Media macro F1 por ortomosaico | Recall grave | Graves no reconocidos |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, result in summaries.items():
        p = result["pooled"]
        lines.append(
            f"| {model} | {p['macro_f1']:.4f} | {result['equal_source_macro_f1']:.4f} | "
            f"{p['combined_major_destroyed_recall']:.4f} | {p['severe_false_negatives']} |"
        )
    if "dinov3" not in summaries:
        lines.append(f"| dinov3 | PENDIENTE ({len(completed['dinov3'])}/5 fuentes) | — | — | — |")
    lines += [
        "",
        "Macro F1 conjunto se calcula agrupando todas las predicciones; no es solo Kennedy ni la media "
        "de los cinco F1.",
        "MobileNet/YOLO completos y Kennedy DINO se reutilizan; solo se preparan cuatro entrenamientos nuevos de DINO.",
        "Se cuentan omisiones y detecciones extra. Métricas por fuente/evento/modalidad, clases, "
        "confusión, calibración y segmentación en comparison.json.",
        "Decisión PENDING. Fuentes de desarrollo conocidas, una semilla, sin control independiente de "
        "sobreajuste; Laura aislado.",
    ]
    path = OUT / "resultado_es.md"
    path.write_text("\n".join(lines) + "\n")
    return path
