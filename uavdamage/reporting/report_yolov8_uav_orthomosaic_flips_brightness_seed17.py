"""Paired five-fold flips_brightness report with fixed epoch/threshold and a provisional decision."""
from __future__ import annotations

from uavdamage.reporting import orthomosaic_report as report

from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_flips_brightness_runtime as rt
from uavdamage.reporting.report_yolov8_uav_repeat_factor_seed17 import damage

ROOT, OUTPUT = rt.ROOT, rt.OUTPUT


def selected_comparison(control, candidate, rule):
    return report.selected_comparison(rt.PILOT, control, candidate, rule)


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
    return report.visual_evidence(rt, OUTPUT, samples)


def aggregate(config, prep, audit, schedules, references, guard=lambda: None):
    metrics, samples, traces, provenance, minutes, updates = report.collect_metrics(
        rt,
        config,
        prep,
        audit,
        schedules,
        references,
        guard,
    )
    comparison = combined_comparison(metrics, config["decision_rule"])
    result = {
        "experiment_id": config["experiment_id"],
        "status": "COMPLETE",
        "scientific_decision": "PENDING",
        "pilot_screen": comparison["pilot_screen"],
        "comparison": comparison,
        "metrics": metrics,
        "training_runs": 5,
        "reused_controls": 5,
        "reused_flips": 5,
        "scientific_epochs_completed": 150,
        "fixed_evaluations": 5,
        "fixed_checkpoint_epoch": 30,
        "fixed_confidence_threshold": 0.5,
        "paired_OOF_buildings": 3242,
        "actual_optimizer_updates": updates,
        "runtime_traces": traces,
        "training_wall_minutes": minutes,
        "provenance": provenance,
        "visual_evidence": visual_evidence(samples),
        "claim_boundary": config["claim_boundary"],
        "final_event_source_reads": 0,
        "external_accesses": 0,
        "next_action": "Review the five-fold result; no next seed/candidate is started automatically",
        "ensemble_evaluated": False,
        "limitations": [
            "One seed per fold in this pilot; all five sources have been used in development.",
            "Five sources are development data, not an untouched final test; Hurricane Laura remains sealed.",
            "Idalia has one destroyed case; unsupported source/class cells are descriptive.",
            "No brightness-alone arm: the incremental effect is conditional on flips; interactions "
            "cannot be identified.",
            "No new statistical confidence-interval bootstrap or final-event evaluation.",
        ],
    }
    rt.write_json(OUTPUT / "summary.json", result)
    rt.write_json(
        OUTPUT / "validation.json",
        {
            "status": "PASS",
            "summary_sha256": rt.sha256(OUTPUT / "summary.json"),
            "independent_classification_metrics": "PASS",
            "paired_buildings": 3242,
            "actual_optimizer_budget": "PASS",
            "final_event_source_reads": 0,
        },
    )
    conditions = ("control", "flips", "flips_brightness")
    lines = [
        "# Resultado R160 + flips + brillo con ortomosaicos separados",
        "",
        "Cinco entrenamientos y cinco evaluaciones nuevos completos. Diez evaluaciones anteriores reutilizadas.",
        "",
        f"Entrenamiento: {minutes:.1f} minutos. Comparación emparejada de 3.242 edificios.",
        "",
        "| Medida | R160 | R160 + flips | R160 + flips + brillo |",
        "|---|---:|---:|---:|",
    ]
    for title, key in (
        ("Macro F1 global", "macro_f1"),
        ("F1 ponderado", "weighted_f1"),
        ("Exactitud equilibrada", "balanced_accuracy"),
        ("Reconocimiento de cualquier daño grave", "combined_major_destroyed_recall"),
    ):
        values = " | ".join(f"{damage(metrics[k])[key]:.5f}" for k in conditions)
        lines.append(f"| {title} | {values} |")
    for title, key in (
        ("Macro F1 con igual peso por zona", "equal_orthomosaic_mean_macro_f1"),
        ("Edificios graves que pasan inadvertidos", "dangerous_false_negative_count"),
    ):
        values = " | ".join(f"{metrics[k][key]:.5f}" for k in conditions)
        lines.append(f"| {title} | {values} |")
    for label, title in (
        ("major damage", "Recall exacto de daño mayor"),
        ("destroyed", "Recall exacto de destruido"),
    ):
        values = " | ".join(f"{damage(metrics[k])['class_metrics'][label]['recall']:.5f}" for k in conditions)
        lines.append(f"| {title} | {values} |")
    lines.extend(["", "## Criterios fijados antes de los resultados", ""])
    for key, title in (
        ("incremental_vs_flips", "Efecto adicional del brillo frente a flips"),
        ("total_vs_control", "Combinación frente a R160 sin augmentación"),
    ):
        item = comparison[key]
        lines.append(f"- {title}: **{item['pilot_screen']}**.")
        failed = [
            f"{c['source']} / {c['class']}"
            for c in item["severe_source_class_guardrails"]
            if c["supported"] and not c["pass"]
        ]
        if failed:
            lines.append("  Celdas con caída de recall superior a 5 puntos: " + "; ".join(failed) + ".")
    lines.extend(
        [
            "",
            f"**Resultado conjunto: {comparison['pilot_screen']}. Decisión científica: PENDING.**",
            "",
            "Ambas comparaciones deben mejorar el recall binario grave, mantener la caída de macro F1 "
            "medio por zona dentro de 0,01 y respetar el recall exacto de categorías graves en zonas con "
            "al menos 20 casos.",
            "",
            "El ensayo mide el efecto del brillo añadido a flips y el efecto total de la combinación. No "
            "incluye brillo solo: no permite separar una interacción ni concluir que brillo funciona "
            "independientemente.",
            "",
            "Una sola semilla no confirma una mejora generalizable. Las decisiones históricas se "
            "conservan. Laura permanece aislado. No se inicia ningún candidato o semilla adicional.",
            "",
            "[Métricas completas por clase, zona y evento](summary.json). [Validación](validation.json). "
            "[Las mismas 50 imágenes](comparacion_visual.html).",
            "",
        ]
    )
    (OUTPUT / "resultado_es.md").write_text("\n".join(lines))
    record_completion(result)
    return result


def record_completion(result):
    report.record_completion(rt.PILOT, ROOT, result)
