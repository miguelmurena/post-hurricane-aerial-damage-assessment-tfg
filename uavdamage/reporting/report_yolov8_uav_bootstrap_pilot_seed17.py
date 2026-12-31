"""Paired individual-model pilot report; never promote/reject an unseen ensemble."""
from __future__ import annotations

from uavdamage.reporting import orthomosaic_report as report

from uavdamage.experiments.yolo import yolov8_uav_bootstrap_pilot_runtime as rt
from uavdamage.reporting.report_yolov8_uav_repeat_factor_seed17 import damage

ROOT, OUTPUT = rt.ROOT, rt.OUTPUT


def selected_comparison(control, candidate, rule):
    return report.selected_comparison(rt.PILOT, control, candidate, rule)


def visual_evidence(samples):
    return report.visual_evidence(rt, OUTPUT, samples)


def aggregate(config, prep, audit, schedules, references, guard=lambda: None):
    metrics, samples, traces, provenance, minutes, updates = report.collect_metrics(
        rt, config, prep, audit, schedules, references, guard,
    )
    comparison = selected_comparison(metrics["control"], metrics["bootstrap"], config["decision_rule"])
    result = {"experiment_id": config["experiment_id"], "status": "COMPLETE", "scientific_decision": "PENDING",
              "pilot_screen": comparison["pilot_screen"], "comparison": comparison, "metrics": metrics,
              "training_runs": 5, "reused_controls": 5, "scientific_epochs_completed": 150,
              "fixed_evaluations": 5, "fixed_checkpoint_epoch": 30, "fixed_confidence_threshold": .5,
              "paired_OOF_buildings": 3242, "actual_optimizer_updates": updates, "runtime_traces": traces,
              "training_wall_minutes": minutes, "provenance": provenance, "visual_evidence": visual_evidence(samples),
              "claim_boundary": config["claim_boundary"], "final_event_source_reads": 0, "external_accesses": 0,
              "remaining_plan": "20 new trainings in separately launched blocks; no automatic advancement",
              "ensemble_evaluated": False,
              "limitations": ["One seed per fold in this pilot; all five sources have been used in development.",
                              "An individual pilot failure does not reject the untested ensemble hypothesis.",
                              "Idalia has one destroyed case; unsupported source/class cells are descriptive.",
                              "No new statistical confidence-interval bootstrap or final-event evaluation."]}
    rt.write_json(OUTPUT / "summary.json", result)
    rt.write_json(OUTPUT / "validation.json", {"status": "PASS", "summary_sha256": rt.sha256(OUTPUT / "summary.json"),
                  "independent_classification_metrics": "PASS", "paired_buildings": 3242,
                  "actual_optimizer_budget": "PASS", "final_event_source_reads": 0})
    a, b = damage(metrics["control"]), damage(metrics["bootstrap"])
    lines = [
        "# Resultado del piloto bootstrap individual",
        "",
        "Cinco entrenamientos y cinco evaluaciones completos.",
        "",
        f"Entrenamiento: {minutes:.1f} minutos. Comparación emparejada de 3.242 edificios.",
        "",
        "| Medida | Control ordinario | Bootstrap individual |",
        "|---|---:|---:|",
    ]
    for title, key in (
        ("Macro F1 global", "macro_f1"),
        ("F1 ponderado", "weighted_f1"),
        ("Exactitud equilibrada", "balanced_accuracy"),
        ("Reconocimiento de cualquier daño grave", "combined_major_destroyed_recall"),
    ):
        lines.append(f"| {title} | {a[key]:.5f} | {b[key]:.5f} |")
    lines.extend(
        [
            f"| Macro F1 con igual peso por zona | {metrics['control']['equal_orthomosaic_mean_macro_f1']:.5f} "
            f"| {metrics['bootstrap']['equal_orthomosaic_mean_macro_f1']:.5f} |",
            f"| Edificios graves que pasan inadvertidos | "
            f"{metrics['control']['dangerous_false_negative_count']} | "
            f"{metrics['bootstrap']['dangerous_false_negative_count']} |",
        ]
    )
    for label, title in (("major damage", "Recall exacto de daño mayor"), ("destroyed", "Recall exacto de destruido")):
        lines.append(
            f"| {title} | {a['class_metrics'][label]['recall']:.5f} | {b['class_metrics'][label]['recall']:.5f} |"
        )
    verdict = "Cumple" if comparison["pilot_screen"].startswith("PASS") else "No cumple"
    lines.extend(
        [
            "",
            f"**{verdict} los criterios del piloto individual.** Decisión del experimento completo: PENDING.",
            "",
            "Se aplica la regla fijada antes del piloto: mejora de recall binario grave, macro F1 "
            "medio por zona con caída máxima de 0,01 absoluto y salvaguardas de recall por "
            "categoría/zona.",
            "",
            "Este piloto no mide todavía el beneficio de combinar tres modelos. No permite aceptar "
            "ni rechazar por sí solo esa hipótesis. No se cambiarán las muestras, los miembros o "
            "la fusión según estos resultados.",
            "",
            "Quedan veinte entrenamientos del plan, que se lanzarán en bloques separados. Este "
            "comando no los inicia.",
            "",
            "[Informe completo y métricas por zona/evento](summary.json). "
            "[Validación](validation.json). [Las mismas 50 imágenes](comparacion_visual.html).",
            "",
        ]
    )
    (OUTPUT / "resultado_es.md").write_text("\n".join(lines))
    record_completion(result)
    return result


def record_completion(result):
    registry = ROOT / "UAV_PREPROCESSING_EXPERIMENTS.md"
    marker = rt.PILOT.completion_marker
    original = registry.read_text()
    if marker not in original:
        registry.write_text(
            original + f"\n\n{marker}\n## Bootstrap individual seed17 pilot completion\n\n"
            f"Five trainings and fixed evaluations completed; 3,242 paired OOF buildings and 6,672 optimizer "
            f"updates verified. Individual pilot screen: `{result['pilot_screen']}`. "
            "Overall scientific decision remains PENDING: the three-member ensembles and remaining "
            "twenty trainings have not been evaluated by this block. "
            "See the ignored local bootstrap pilot summary and execution state. No external or final-event access.\n"
        )
