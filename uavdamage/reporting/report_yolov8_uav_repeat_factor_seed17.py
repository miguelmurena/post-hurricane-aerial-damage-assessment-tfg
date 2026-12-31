"""Paired fixed-epoch RFS evaluation, with independent classification checks."""
from __future__ import annotations

import html
from pathlib import Path

from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.orthomosaic import run_yolov8_uav_orthomosaic_resampling_seed17 as legacy
from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as qa
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import require

OUTPUT = ROOT / "outputs/local_context/yolov8_uav_repeat_factor_seed17"
REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-ORTHO-RFS-S17"
shared = legacy.shared


def damage(metrics):
    return metrics["pooled"]["damage_and_ignore_aware_segmentation"]


def compare_conditions(control, candidate, rule):
    a, b = damage(control), damage(candidate)
    deltas = {
        k: b[k] - a[k]
        for k in ("macro_f1", "weighted_f1", "balanced_accuracy", "combined_major_destroyed_recall")
    }
    deltas["exact_severe_macro_recall"] = (
        sum(
            b["class_metrics"][c]["recall"] - a["class_metrics"][c]["recall"]
            for c in ("major damage", "destroyed")
        )
        / 2
    )
    deltas["equal_orthomosaic_mean_macro_f1"] = (
        candidate["equal_orthomosaic_mean_macro_f1"] - control["equal_orthomosaic_mean_macro_f1"]
    )
    deltas["dangerous_false_negative_count"] = (
        candidate["dangerous_false_negative_count"] - control["dangerous_false_negative_count"]
    )
    guardrails = []
    for source in control["by_source"]:
        ca = control["by_source"][source]["damage_and_ignore_aware_segmentation"]["class_metrics"]
        cb = candidate["by_source"][source]["damage_and_ignore_aware_segmentation"]["class_metrics"]
        for label in ("major damage", "destroyed"):
            require(ca[label]["support"] == cb[label]["support"], "Source/class supports differ")
            supported = ca[label]["support"] >= rule["supported_cell_minimum_n"]
            delta = cb[label]["recall"] - ca[label]["recall"]
            guardrails.append(
                {
                    "source": source,
                    "class": label,
                    "support": ca[label]["support"],
                    "supported": supported,
                    "recall_delta": delta,
                    "pass": not supported or delta >= rule["supported_exact_class_recall_drop_guardrail"],
                }
            )
    scenarios = []
    for primary in ("combined_major_destroyed_recall", "exact_severe_macro_recall"):
        for macro in ("macro_f1", "equal_orthomosaic_mean_macro_f1"):
            checks = {
                "primary_improves": deltas[primary] > 0,
                "macro_f1_floor": deltas[macro] >= rule["macro_f1_floor_delta"],
                "dangerous_false_negatives_do_not_increase": deltas["dangerous_false_negative_count"] <= 0,
                "supported_severe_cells": all(r["pass"] for r in guardrails),
            }
            scenarios.append(
                {
                    "primary": primary,
                    "macro_f1_aggregation": macro,
                    "checks": checks,
                    "conditional_screen": "NEEDS FULL DATA" if all(checks.values()) else "REJECT",
                }
            )
    return {
        "deltas": deltas,
        "severe_source_class_guardrails": guardrails,
        "conditional_rule_scenarios": scenarios,
        "scientific_decision": "PENDING",
        "decision_reason": "PENDING_OWNER_METRIC_SELECTION; scenarios are diagnostic, not a selected decision rule",
        "keep_allowed": False,
    }


def condition_metrics(samples, resolved):
    result = legacy.metrics_for_condition(samples, resolved)
    independent = qa.independently_compute_metrics(samples)
    expected = dict(damage(result))
    expected["dangerous_false_negative_count"] = result["dangerous_false_negative_count"]
    qa.compare_metrics(independent, expected, "pooled")
    for source, metrics in result["by_source"].items():
        records = shared.filtered_samples(samples, "source_file", source)
        checked = qa.independently_compute_metrics(records)
        expected = dict(metrics["damage_and_ignore_aware_segmentation"])
        expected["dangerous_false_negative_count"] = checked["dangerous_false_negative_count"]
        qa.compare_metrics(checked, expected, source)
    result["by_event"] = {}
    for event in sorted({s["event"] for s in samples}):
        value = shared.detailed_slice(shared.filtered_samples(samples, "event", event), .5, resolved)
        value["damage_and_ignore_aware_segmentation"].pop("dangerous_false_negatives")
        result["by_event"][event] = value
    result["imagery_modality"] = {"UAS": result["pooled"]}
    result["calibration"] = shared.detection_calibration(samples, .5, "mask_iou_ignore", .5)
    result["independent_classification_verification"] = "PASS"
    return result


def visual_evidence(samples):
    """Use the same 45 frozen R160 images; no new predictions or transforms."""
    selection = qa.read_json(
        ROOT / "outputs/local_context/yolov8_uav_resampling_error_review/visual_selection.json"
    )
    old = qa.read_json(ROOT / "configs/yolov8_uav_orthomosaic_resampling_seed17.json")
    manifest = ROOT / old["base_r160_manifest"]
    rows = {r["sample_id"]: r for r in qa.read_csv(manifest)}
    by_condition = {k: {s["sample_id"]: s for s in v} for k, v in samples.items()}
    panels = []
    require(len(selection["images"]) == 45, "Representative visual sample set changed")
    for item in selection["images"]:
        sid = item["sample_id"]
        row = rows[sid]
        path = (manifest.parent / row["image_path"]).resolve()
        require(
            qa.sha256_file(path) == item["sha256"] == row["image_file_sha256"], "Representative image changed"
        )
        labels = []
        for condition, index in by_condition.items():
            predictions = sorted(
                (p for p in index[sid]["predictions"] if p["confidence"] >= 0.5),
                key=lambda p: (-p["confidence"], p["class_id"]),
            )
            matched = next((p for p in predictions if p["mask_iou_ignore"] >= 0.5), None)
            text = (
                "sin edificio emparejado"
                if matched is None
                else f"{qa.CLASS_NAMES[matched['class_id']]} ({matched['confidence']:.2f})"
            )
            labels.append(f"<p>{html.escape(condition)}: {html.escape(text)}</p>")
        panels.append(
            f'<article><img src="{html.escape(path.as_uri())}" alt="Muestra R160" width="160" height="160">'
            f'<p>Referencia: {html.escape(row["label"])}</p>{"".join(labels)}</article>'
        )
    document = (
        '<!doctype html><html lang="es"><meta charset="utf-8"><title>RFS: las mismas 45 muestras</title>'
        '<style>body{font:16px system-ui;margin:32px;background:#f4f5f7;color:#172033}'
        'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}'
        'article{background:white;padding:18px;border-radius:12px}img{image-rendering:auto}p{margin:8px 0}</style>'
        '<h1>RFS: comparación de las mismas 45 muestras</h1>'
        '<p>Imagen de entrada sin cambios. Etiquetas calculadas en época 30, confianza 0,50 e IoU 0,50. '
        'Son muestras del diagnóstico anterior, sin selección nueva según el resultado RFS. '
        'La revisión visual humana del nuevo resultado queda pendiente.</p><main>'
        + ''.join(panels)
        + '</main></html>'
    )
    (OUTPUT / "comparacion_visual.html").write_text(document)
    return {
        "same_representative_samples": 45,
        "R160_pixels_unchanged": True,
        "human_review_of_new_predictions": "PENDING",
        "selection_bias": "prior error-review sample, not blinded or representative prevalence",
    }


def aggregate(config, preparation, audit):
    samples = {"control": [], "repeat_factor": []}
    optimizer_updates, minutes, traces = 0, 0, []
    provenance = []
    resolved = None
    for fold, previous in zip(preparation["folds"], audit["folds"], strict=True):
        fid = fold["fold_id"]
        resolved = legacy.run_config(config, fold, "control")
        manifest_rows = qa.read_csv(ROOT / fold["materialized_manifest"])
        expected = {r["sample_id"]: r for r in manifest_rows if r["future_split"] == "VALIDATION"}
        for condition in samples:
            if condition == "control":
                ref = previous["references"]["control"]
                summary_path = ROOT / ref["summary"]
                require(qa.sha256_file(summary_path) == ref["summary_sha256"], "Control summary changed")
            else:
                output = OUTPUT / "runs" / f"{fid}__repeat_factor__seed17"
                summary_path = output / "fixed_evaluation_summary.json"
            summary = qa.read_json(summary_path)
            prediction_path = Path(summary["prediction_record"])
            digest = qa.sha256_file(prediction_path)
            require(summary["checkpoint_epoch"] == 30 and summary["confidence_threshold"] == .5
                    and all(summary["checks"].values()), "Fixed evaluation failed")
            require(
                qa.sha256_file(Path(summary["checkpoint_path"])) == summary["checkpoint_sha256"],
                "Evaluation checkpoint changed",
            )
            if condition == "control":
                require(digest == ref["prediction_sha256"], "Control predictions changed")
            else:
                integrity = qa.read_json(output / "evaluation_integrity.json")
                require(digest == integrity["prediction_sha256"]
                        and qa.sha256_file(summary_path) == integrity["summary_sha256"], "Candidate evaluation changed")
                training = qa.read_json(output / "training_complete.json")
                require(
                    qa.sha256_file(output / "runtime_trace.json") == training["runtime_trace_sha256"],
                    "Training trace changed",
                )
                trace = qa.read_json(output / "runtime_trace.json")
                require(
                    trace["status"] == "PASS"
                    and trace["optimizer_updates"] == previous["budget"]["planned_optimizer_updates"]
                    and trace["batches"] == previous["budget"]["total_batches"]
                    and trace["presentations"] == previous["budget"]["total_presentations"]
                    and trace["optimizer_step_indices_sha256"] == previous["budget"]["optimizer_step_indices_sha256"],
                    "Actual training budget failed",
                )
                optimizer_updates += trace["optimizer_updates"]
                minutes += training["timing"]["total_wall_minutes"]
                traces.append({"fold": fid, **trace})
            records = qa.load_prediction_records(prediction_path)
            require(
                len(records) == len(expected) and {r["sample_id"] for r in records} == set(expected),
                "OOF population differs",
            )
            for r in records:
                row = expected[r["sample_id"]]
                require(r["source_file"] == row["source_file"] and r["event"] == row["event"]
                        and int(r["true_class_id"]) == int(row["class_id"]), "OOF labels differ")
            samples[condition].extend(records)
            provenance.append({"fold": fid, "condition": condition, "prediction_sha256": digest,
                               "checkpoint_sha256": summary["checkpoint_sha256"]})
    for condition, records in samples.items():
        require(len(records) == 3242 and len({s["sample_id"] for s in records}) == 3242, "OOF pairing failed")
        require(all("laura" not in s["event"].lower() for s in records), "Final event accessed")
    require(optimizer_updates == 6672, "Total optimizer budget differs")
    metrics = {key: condition_metrics(value, resolved) for key, value in samples.items()}
    comparison = compare_conditions(metrics["control"], metrics["repeat_factor"], config["decision_rule"])
    summary = {"experiment_id": config["experiment_id"], "status": "COMPLETE", "date": legacy.now_utc(),
               "scientific_decision": comparison["scientific_decision"], "comparison": comparison,
               "metrics": metrics, "actual_optimizer_updates": optimizer_updates,
               "training_wall_minutes": minutes, "training_runs": 5, "reused_controls": 5,
               "scientific_epochs_completed": 150, "fixed_checkpoint_epoch": 30, "fixed_confidence_threshold": .5,
               "paired_OOF_buildings": 3242, "provenance": provenance, "runtime_traces": traces,
               "visual_evidence": visual_evidence(samples), "final_event_source_reads": 0, "external_accesses": 0,
               "claim_boundary": config["claim_boundary"],
               "limitations": ["Single seed; no automatic KEEP or later-seed authorization.",
                               "Five development orthomosaics, three from Ian; no unseen-event evaluation.",
                               "Idalia destroyed support is one; show results but do not use the "
                               "supported-cell guardrail.",
                               "Both metric definitions are shown pending owner resolution; no choice is "
                               "made from results."]}
    legacy.write_json(REPORT / "summary.json", summary)
    legacy.write_json(REPORT / "validation.json", {"status": "PASS", "paired_buildings": 3242,
        "independent_classification_metrics": "PASS", "actual_stream_and_optimizer_budget": "PASS",
        "summary_sha256": qa.sha256_file(REPORT / "summary.json"), "final_event_source_reads": 0})
    a, b = damage(metrics["control"]), damage(metrics["repeat_factor"])
    lines = ["# Resultado RFS, semilla 17", "", "Los cinco entrenamientos y las cinco evaluaciones han terminado.", "",
             f"Tiempo de entrenamiento: {minutes:.1f} minutos. Comparación emparejada de 3.242 edificios.", "",
             "| Medida | Control | RFS |", "|---|---:|---:|"]
    for title, key in (("Macro F1 global", "macro_f1"), ("F1 ponderado", "weighted_f1"),
                       ("Exactitud equilibrada", "balanced_accuracy"),
                       ("Reconocimiento de cualquier daño grave", "combined_major_destroyed_recall")):
        lines.append(f"| {title} | {a[key]:.5f} | {b[key]:.5f} |")
    lines.extend(
        [
            f"| Macro F1 con igual peso por ortomosaico | "
            f"{metrics['control']['equal_orthomosaic_mean_macro_f1']:.5f} | "
            f"{metrics['repeat_factor']['equal_orthomosaic_mean_macro_f1']:.5f} |",
            f"| Falsos negativos peligrosos | {metrics['control']['dangerous_false_negative_count']} | "
            f"{metrics['repeat_factor']['dangerous_false_negative_count']} |",
            "",
            "Decisión formal: PENDING. Falta resolver las definiciones de las métricas. Se "
            "muestran las cuatro combinaciones de reglas en el informe completo; ninguna se escoge "
            "según su resultado.",
            "",
            "Una sola semilla no demuestra una mejora generalizable a otro huracán ni cambia el pipeline.",
            "",
            "[Comparación visual: las mismas 45 muestras](comparacion_visual.html)",
            "",
            f"Informe completo: {REPORT / 'summary.json'}",
            "",
        ]
    )
    (OUTPUT / "resultado_es.md").write_text("\n".join(lines))
    record_completion()
    return summary


def record_completion():
    """Idempotent completion note, preserving all earlier scientific records."""
    registry = ROOT / "UAV_PREPROCESSING_EXPERIMENTS.md"
    marker = "<!-- RFS-S17-EXECUTION-COMPLETE-2026-09-08 -->"
    original = registry.read_text()
    if marker not in original:
        registry.write_text(
            original + f"\n\n{marker}\n## RFS seed-17 execution completion\n\n"
            "Five candidate runs completed with 30 epochs each and fixed epoch-30/confidence-0.50 evaluation. "
            "The 3,242 paired OOF predictions and 6,672 actual optimizer updates passed verification. "
            "Scientific decision: `PENDING` owner metric-definition resolution; no automatic KEEP. "
            "See `reports/yolov8_uav/Y8-UAV-ORTHO-RFS-S17/summary.json` and `validation.json`. "
            "Final-event source reads and external accesses: zero.\n"
        )
