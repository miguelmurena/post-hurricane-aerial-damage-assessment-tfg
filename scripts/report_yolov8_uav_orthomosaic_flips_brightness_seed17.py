"""Paired five-fold flips_brightness report with fixed epoch/threshold and a provisional decision."""
from __future__ import annotations

import html
from pathlib import Path

from scripts import yolov8_uav_orthomosaic_flips_brightness_runtime as rt
from scripts.report_yolov8_uav_repeat_factor_seed17 import condition_metrics, compare_conditions, damage

ROOT, OUTPUT = rt.ROOT, rt.OUTPUT


def selected_comparison(control, candidate, rule):
    rt.require(rule["primary_metric"] == "pooled_binary_severe_safety_recall"
               and rule["macro_f1_aggregation"] == "equal_orthomosaic_mean", "Unregistered decision rule")
    diagnostics = compare_conditions(control, candidate, rule)
    selected = next(s for s in diagnostics["conditional_rule_scenarios"]
                    if s["primary"] == "combined_major_destroyed_recall"
                    and s["macro_f1_aggregation"] == "equal_orthomosaic_mean_macro_f1")
    # Avoid rejecting an exactly permitted one-/five-point boundary because of
    # floating-point subtraction. The tolerance is smaller than one building.
    tolerance = 1e-12
    for cell in diagnostics["severe_source_class_guardrails"]:
        cell["pass"] = not cell["supported"] or cell["recall_delta"] >= rule["supported_exact_class_recall_drop_guardrail"]-tolerance
    selected["checks"]["macro_f1_floor"] = diagnostics["deltas"]["equal_orthomosaic_mean_macro_f1"] >= rule["macro_f1_floor_delta"]-tolerance
    selected["checks"]["supported_severe_cells"] = all(c["pass"] for c in diagnostics["severe_source_class_guardrails"])
    return {"deltas": diagnostics["deltas"], "severe_source_class_guardrails": diagnostics["severe_source_class_guardrails"],
            "registered_rule": rule, "numerical_boundary_tolerance": tolerance, "checks": selected["checks"],
            "pilot_screen": "PASS_REGISTERED_CRITERIA" if all(selected["checks"].values()) else "FAIL_REGISTERED_CRITERIA",
            "scientific_decision": "PENDING", "keep_allowed": False,
            "reason": "Single-seed strict-source flips plus brightness screen only. No automatic KEEP or unseen-event generalization; historical within-source decisions remain unchanged."}


def combined_comparison(metrics, rule):
    rt.require(rule["both_comparisons_must_pass"] is True and rule["primary_comparator"] == "flips"
               and rule["absolute_comparator"] == "control", "Comparator plan changed")
    incremental = selected_comparison(metrics["flips"], metrics["flips_brightness"], rule)
    total = selected_comparison(metrics["control"], metrics["flips_brightness"], rule)
    passes = all(item["pilot_screen"] == "PASS_REGISTERED_CRITERIA" for item in (incremental, total))
    return {"incremental_vs_flips": incremental, "total_vs_control": total,
            "pilot_screen": "PASS_REGISTERED_CRITERIA" if passes else "FAIL_REGISTERED_CRITERIA",
            "scientific_decision": "PENDING", "keep_allowed": False}


def visual_evidence(samples):
    selection = rt.read_json(ROOT / "outputs/local_context/yolov8_uav_severe_positive_seed17/control_visual_selection.json")
    old = rt.read_json(ROOT / "configs/yolov8_uav_orthomosaic_resampling_seed17.json")
    manifest = ROOT / old["base_r160_manifest"]
    rows = {r["sample_id"]: r for r in rt.qa.read_csv(manifest)}
    indices = {key: {s["sample_id"]: s for s in values} for key, values in samples.items()}
    panels = []
    rt.require(len(selection["rows"]) == 50, "Visual selection changed")
    for item in selection["rows"]:
        sid = item["sample_id"]
        row = rows[sid]
        path = (manifest.parent / row["image_path"]).resolve()
        rt.require(path.is_relative_to(manifest.parent.resolve()), "Visual input outside approved R160")
        rt.require(rt.sha256(path) == row["image_file_sha256"], "Representative input changed")
        labels = []
        for condition, index in indices.items():
            predictions = sorted((p for p in index[sid]["predictions"] if p["confidence"] >= .5),
                                 key=lambda p: (-p["confidence"], p["class_id"]))
            matched = next((p for p in predictions if p["mask_iou_ignore"] >= .5), None)
            label = "sin edificio emparejado" if matched is None else f"{rt.qa.CLASS_NAMES[matched['class_id']]} ({matched['confidence']:.2f})"
            labels.append(f"<p>{html.escape(condition)}: {html.escape(label)}</p>")
        panels.append(f'<article><img src="{html.escape(path.as_uri(), quote=True)}" width="160" height="160" alt="R160 original"><p>Referencia: {html.escape(row["label"])}</p>{"".join(labels)}</article>')
    page = ('<!doctype html><html lang="es"><meta charset="utf-8"><title>R160 + flips + brillo</title>'
            '<style>body{font:16px system-ui;margin:32px;background:#f4f5f7;color:#172033}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}article{background:white;padding:18px}p{line-height:1.5}</style>'
            '<h1>R160 + flips + brillo: las mismas 50 imágenes</h1><p>Imágenes intactas; R160, R160 + flips y R160 + flips + brillo a época 30, confianza 0,50 e IoU 0,50. '
            'Selección anterior al piloto. Las etiquetas aquí mostradas usan el emparejamiento de evaluación; no se emplean para combinar modelos. '
            'La revisión humana de los nuevos resultados queda pendiente.</p><main>' + ''.join(panels) + '</main></html>')
    (OUTPUT / "comparacion_visual.html").write_text(page)
    return {"same_representative_samples": 50, "image_hashes_unchanged": True,
            "human_review_of_new_predictions": "PENDING", "selection_limitation": "Prior error-review sample; not a prevalence estimate."}


def aggregate(config, prep, audit, schedules, references, guard=lambda: None):
    samples = {"control": [], "flips": [], "flips_brightness": []}
    traces, provenance, minutes, updates = [], [], 0., 0
    resolved = None
    for fold, prior in zip(prep["folds"], audit["folds"], strict=True):
        guard()
        fid = fold["fold_id"]
        rt.require(prior["fold_id"] == fid, "Fold order differs")
        resolved = rt.resolved_config(config, fold)
        output = ROOT / resolved["output_root"]
        training = rt.verify_training(resolved, schedules[fid])
        candidate = rt.evaluate_run(config, fold, resolved, training, cached_only=True)
        # These calls reuse complete fixed-evaluation files. This report never
        # trains, picks a checkpoint or selects a threshold.
        control = rt.reference_summary(config, fold, prior)
        rt.require(control == references[fid], "Paired reference changed during execution")
        trace = rt.read_json(output / "runtime_trace.json")
        updates += trace["optimizer_updates"]
        minutes += training["timing"]["total_wall_minutes"]
        traces.append({"fold": fid, **trace})
        flips = rt.flips_reference(config, fold, schedules[fid])
        for condition, summary in (("control", control), ("flips", flips), ("flips_brightness", candidate)):
            records = rt.qa.load_prediction_records(Path(summary["prediction_record"]))
            rt.validate_records(records, rt.qa.read_csv(ROOT / fold["materialized_manifest"]))
            samples[condition].extend(records)
            provenance.append({"fold": fid, "condition": condition,
                               "prediction_sha256": rt.sha256(Path(summary["prediction_record"])),
                               "checkpoint_sha256": summary["checkpoint_sha256"]})
    for records in samples.values():
        rt.require(len(records) == len({s["sample_id"] for s in records}) == 3242, "OOF population is incomplete or duplicated")
    rt.require(updates == 6672, "Five-run optimizer budget differs")
    guard()
    metrics = {key: condition_metrics(records, resolved) for key, records in samples.items()}
    comparison = combined_comparison(metrics, config["decision_rule"])
    result = {"experiment_id": config["experiment_id"], "status": "COMPLETE", "scientific_decision": "PENDING",
              "pilot_screen": comparison["pilot_screen"], "comparison": comparison, "metrics": metrics,
              "training_runs": 5, "reused_controls": 5, "reused_flips": 5, "scientific_epochs_completed": 150,
              "fixed_evaluations": 5, "fixed_checkpoint_epoch": 30, "fixed_confidence_threshold": .5,
              "paired_OOF_buildings": 3242, "actual_optimizer_updates": updates, "runtime_traces": traces,
              "training_wall_minutes": minutes, "provenance": provenance, "visual_evidence": visual_evidence(samples),
              "claim_boundary": config["claim_boundary"], "final_event_source_reads": 0, "external_accesses": 0,
              "next_action": "Review the five-fold result; no next seed/candidate is started automatically",
              "ensemble_evaluated": False,
              "limitations": ["One seed per fold in this pilot; all five sources have been used in development.",
                              "Five sources are development data, not an untouched final test; Hurricane Laura remains sealed.",
                              "Idalia has one destroyed case; unsupported source/class cells are descriptive.",
                              "No brightness-alone arm: the incremental effect is conditional on flips; interactions cannot be identified.",
                              "No new statistical confidence-interval bootstrap or final-event evaluation."]}
    rt.write_json(OUTPUT / "summary.json", result)
    rt.write_json(OUTPUT / "validation.json", {"status": "PASS", "summary_sha256": rt.sha256(OUTPUT / "summary.json"),
                  "independent_classification_metrics": "PASS", "paired_buildings": 3242,
                  "actual_optimizer_budget": "PASS", "final_event_source_reads": 0})
    conditions = ("control", "flips", "flips_brightness")
    lines = ["# Resultado R160 + flips + brillo con ortomosaicos separados", "",
             "Cinco entrenamientos y cinco evaluaciones nuevos completos. Diez evaluaciones anteriores reutilizadas.", "",
             f"Entrenamiento: {minutes:.1f} minutos. Comparación emparejada de 3.242 edificios.", "",
             "| Medida | R160 | R160 + flips | R160 + flips + brillo |", "|---|---:|---:|---:|"]
    for title, key in (("Macro F1 global", "macro_f1"), ("F1 ponderado", "weighted_f1"),
                       ("Exactitud equilibrada", "balanced_accuracy"), ("Reconocimiento de cualquier daño grave", "combined_major_destroyed_recall")):
        values = " | ".join(f"{damage(metrics[k])[key]:.5f}" for k in conditions)
        lines.append(f"| {title} | {values} |")
    for title, key in (("Macro F1 con igual peso por zona", "equal_orthomosaic_mean_macro_f1"),
                       ("Edificios graves que pasan inadvertidos", "dangerous_false_negative_count")):
        values = " | ".join(f"{metrics[k][key]:.5f}" for k in conditions)
        lines.append(f"| {title} | {values} |")
    for label, title in (("major damage", "Recall exacto de daño mayor"), ("destroyed", "Recall exacto de destruido")):
        values = " | ".join(f"{damage(metrics[k])['class_metrics'][label]['recall']:.5f}" for k in conditions)
        lines.append(f"| {title} | {values} |")
    lines.extend(["", "## Criterios fijados antes de los resultados", ""])
    for key, title in (("incremental_vs_flips", "Efecto adicional del brillo frente a flips"),
                       ("total_vs_control", "Combinación frente a R160 sin augmentación")):
        item = comparison[key]
        lines.append(f"- {title}: **{item['pilot_screen']}**.")
        failed = [f"{c['source']} / {c['class']}" for c in item["severe_source_class_guardrails"]
                  if c["supported"] and not c["pass"]]
        if failed:
            lines.append("  Celdas con caída de recall superior a 5 puntos: " + "; ".join(failed) + ".")
    lines.extend(["", f"**Resultado conjunto: {comparison['pilot_screen']}. Decisión científica: PENDING.**", "",
                  "Ambas comparaciones deben mejorar el recall binario grave, mantener la caída de macro F1 medio por zona dentro de 0,01 y respetar el recall exacto de categorías graves en zonas con al menos 20 casos.", "",
                  "El ensayo mide el efecto del brillo añadido a flips y el efecto total de la combinación. No incluye brillo solo: no permite separar una interacción ni concluir que brillo funciona independientemente.", "",
                  "Una sola semilla no confirma una mejora generalizable. Las decisiones históricas se conservan. Laura permanece aislado. No se inicia ningún candidato o semilla adicional.", "",
                  "[Métricas completas por clase, zona y evento](summary.json). [Validación](validation.json). [Las mismas 50 imágenes](comparacion_visual.html).", ""])
    (OUTPUT / "resultado_es.md").write_text("\n".join(lines))
    record_completion(result)
    return result


def record_completion(result):
    registry = ROOT / "UAV_PREPROCESSING_EXPERIMENTS.md"
    marker = "<!-- ORTHO-FLIPS-BRIGHTNESS-S17-COMPLETE-2026-09-28 -->"
    original = registry.read_text()
    if marker not in original:
        registry.write_text(original + f"\n\n{marker}\n## R160 + flips + brillo seed17 pilot completion\n\n"
                            f"Five trainings and fixed evaluations completed; 3,242 paired OOF buildings and 6,672 optimizer updates verified. Individual pilot screen: `{result['pilot_screen']}`. "
                            "Single-seed scientific decision remains PENDING until result review; no automatic KEEP or next seed. "
                            "See the ignored local strict-source flips_brightness summary and execution state. No external or final-event access.\n")
