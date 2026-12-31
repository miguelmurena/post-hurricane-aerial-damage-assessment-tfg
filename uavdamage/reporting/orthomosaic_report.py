"""Paired seed-17 pilot metrics and reports at the registered threshold and epoch."""
from __future__ import annotations

from dataclasses import dataclass
import html
from types import ModuleType
from pathlib import Path

from uavdamage.experiments.yolo.orthomosaic.orthomosaic_pilot import BOOTSTRAP, BRIGHTNESS
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import require
from uavdamage.reporting.report_yolov8_uav_repeat_factor_seed17 import condition_metrics, compare_conditions, damage


def selected_comparison(pilot, control, candidate, rule):
    """Apply the registered recall and per-source safeguards to a paired comparison."""
    require(
        rule["primary_metric"] == "pooled_binary_severe_safety_recall"
        and rule["macro_f1_aggregation"] == "equal_orthomosaic_mean",
        "Unregistered decision rule",
    )
    diagnostics = compare_conditions(control, candidate, rule)
    selected = next(
        s
        for s in diagnostics["conditional_rule_scenarios"]
        if s["primary"] == "combined_major_destroyed_recall"
        and s["macro_f1_aggregation"] == "equal_orthomosaic_mean_macro_f1"
    )
    # Avoid rejecting an exactly permitted one-/five-point boundary because of
    # floating-point subtraction. The tolerance is smaller than one building.
    tolerance = 1e-12
    for cell in diagnostics["severe_source_class_guardrails"]:
        cell["pass"] = (
            not cell["supported"]
            or cell["recall_delta"] >= rule["supported_exact_class_recall_drop_guardrail"] - tolerance
        )
    selected["checks"]["macro_f1_floor"] = (
        diagnostics["deltas"]["equal_orthomosaic_mean_macro_f1"] >= rule["macro_f1_floor_delta"] - tolerance
    )
    selected["checks"]["supported_severe_cells"] = all(
        c["pass"] for c in diagnostics["severe_source_class_guardrails"]
    )
    name = "flips plus brightness" if pilot == BRIGHTNESS else pilot.name
    reason = (
        f"Single-seed strict-source {name} screen only. No automatic KEEP or unseen-event generalization; "
        "historical within-source decisions remain unchanged."
    )
    if pilot == BOOTSTRAP:
        reason = (
            "Individual seed17 pilot only. Does not establish the performance of the registered "
            "three-member ensemble or unseen-event generalization."
        )
    return {
        "deltas": diagnostics["deltas"],
        "severe_source_class_guardrails": diagnostics["severe_source_class_guardrails"],
        "registered_rule": rule,
        "numerical_boundary_tolerance": tolerance,
        "checks": selected["checks"],
        "pilot_screen": "PASS_REGISTERED_CRITERIA"
        if all(selected["checks"].values())
        else "FAIL_REGISTERED_CRITERIA",
        "scientific_decision": "PENDING",
        "keep_allowed": False,
        "reason": reason,
    }


def visual_evidence(rt, output_dir, samples):
    """Render the same preselected samples for the control and treatment."""
    pilot = rt.PILOT
    selection = rt.read_json(
        rt.ROOT / "outputs/local_context/yolov8_uav_severe_positive_seed17/control_visual_selection.json"
    )
    old = rt.read_json(rt.ROOT / "configs/yolov8_uav_orthomosaic_resampling_seed17.json")
    manifest = rt.ROOT / old["base_r160_manifest"]
    rows = {r["sample_id"]: r for r in rt.qa.read_csv(manifest)}
    indices = {key: {s["sample_id"]: s for s in values} for key, values in samples.items()}
    panels = []
    require(len(selection["rows"]) == 50, "Visual selection changed")
    for item in selection["rows"]:
        sid = item["sample_id"]
        row = rows[sid]
        path = (manifest.parent / row["image_path"]).resolve()
        require(path.is_relative_to(manifest.parent.resolve()), "Visual input outside approved R160")
        require(rt.sha256(path) == row["image_file_sha256"], "Representative input changed")
        labels = []
        for condition, index in indices.items():
            predictions = sorted(
                (p for p in index[sid]["predictions"] if p["confidence"] >= 0.5),
                key=lambda p: (-p["confidence"], p["class_id"]),
            )
            matched = next((p for p in predictions if p["mask_iou_ignore"] >= 0.5), None)
            label = (
                "sin edificio emparejado"
                if matched is None
                else f"{rt.qa.CLASS_NAMES[matched['class_id']]} ({matched['confidence']:.2f})"
            )
            labels.append(f"<p>{html.escape(condition)}: {html.escape(label)}</p>")
        panels.append(
            f'<article><img src="{html.escape(path.as_uri(), quote=True)}" width="160" height="160" alt="R160 '
            f'original"><p>Referencia: {html.escape(row["label"])}</p>{"".join(labels)}</article>'
        )
    title = "Piloto bootstrap" if pilot == BOOTSTRAP else pilot.title
    conditions = {
        BOOTSTRAP: "control y bootstrap individual",
        BRIGHTNESS: "R160, R160 + flips y R160 + flips + brillo",
    }.get(pilot, f"control y {title}")
    page = (
        f'<!doctype html><html lang="es"><meta charset="utf-8"><title>{title}</title>'
        '<style>body{font:16px system-ui;margin:32px;background:#f4f5f7;color:#172033}main{display:grid;grid-'
        'template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}article{background:white;'
        'padding:18px}p{line-height:1.5}</style>'
        f'<h1>{title}: las mismas 50 imágenes</h1><p>Imágenes intactas; {conditions} a época 30, confianza 0,50 '
        f'e IoU 0,50. '
        'Selección anterior al piloto. Las etiquetas aquí mostradas usan el emparejamiento de '
        'evaluación; no se emplean para combinar modelos. '
        'La revisión humana de los nuevos resultados queda pendiente.</p><main>' + ''.join(panels) + '</main></html>'
    )
    (output_dir / "comparacion_visual.html").write_text(page)
    return {
        "same_representative_samples": 50,
        "image_hashes_unchanged": True,
        "human_review_of_new_predictions": "PENDING",
        "selection_limitation": "Prior error-review sample; not a prevalence estimate.",
    }


def collect_metrics(rt, config, prep, audit, schedules, references, guard):
    """Read verified fold outputs in the registered comparison order."""
    pilot = rt.PILOT
    samples = {"control": []}
    if pilot == BRIGHTNESS:
        samples["flips"] = []
    samples[pilot.name] = []
    traces, provenance, minutes, updates = [], [], 0.0, 0
    resolved = None
    for fold, prior in zip(prep["folds"], audit["folds"], strict=True):
        guard()
        fid = fold["fold_id"]
        require(prior["fold_id"] == fid, "Fold order differs")
        resolved = rt.resolved_config(config, fold)
        output = rt.ROOT / resolved["output_root"]
        training = rt.verify_training(resolved, schedules[fid])
        candidate = rt.evaluate_run(config, fold, resolved, training, cached_only=True)
        # These calls reuse complete fixed-evaluation files. This report never
        # trains, picks a checkpoint or selects a threshold.
        control = rt.reference_summary(config, fold, prior)
        require(control == references[fid], "Paired reference changed during execution")
        trace = rt.read_json(output / "runtime_trace.json")
        updates += trace["optimizer_updates"]
        minutes += training["timing"]["total_wall_minutes"]
        traces.append({"fold": fid, **trace})
        summaries = {"control": control}
        if pilot == BRIGHTNESS:
            summaries["flips"] = rt.flips_reference(config, fold, schedules[fid])
        summaries[pilot.name] = candidate
        for condition, summary in summaries.items():
            records = rt.qa.load_prediction_records(Path(summary["prediction_record"]))
            rt.validate_records(records, rt.qa.read_csv(rt.ROOT / fold["materialized_manifest"]))
            samples[condition].extend(records)
            provenance.append(
                {
                    "fold": fid,
                    "condition": condition,
                    "prediction_sha256": rt.sha256(Path(summary["prediction_record"])),
                    "checkpoint_sha256": summary["checkpoint_sha256"],
                }
            )
    for records in samples.values():
        require(
            len(records) == len({s["sample_id"] for s in records}) == 3242,
            "OOF population is incomplete or duplicated",
        )
    require(updates == 6672, "Five-run optimizer budget differs")
    guard()
    metrics = {key: condition_metrics(records, resolved) for key, records in samples.items()}
    return metrics, samples, traces, provenance, minutes, updates


def aggregate(config, prep, audit, schedules, references, guard, *, rt, output_dir, record_completion):
    """Combine the five verified folds without invoking new training or inference."""
    pilot = rt.PILOT
    metrics, samples, traces, provenance, minutes, updates = collect_metrics(
        rt,
        config,
        prep,
        audit,
        schedules,
        references,
        guard,
    )
    comparison = selected_comparison(pilot, metrics["control"], metrics[pilot.name], config["decision_rule"])
    result = {
        "experiment_id": config["experiment_id"],
        "status": "COMPLETE",
        "scientific_decision": "PENDING",
        "pilot_screen": comparison["pilot_screen"],
        "comparison": comparison,
        "metrics": metrics,
        "training_runs": 5,
        "reused_controls": 5,
        "scientific_epochs_completed": 150,
        "fixed_evaluations": 5,
        "fixed_checkpoint_epoch": 30,
        "fixed_confidence_threshold": 0.5,
        "paired_OOF_buildings": 3242,
        "actual_optimizer_updates": updates,
        "runtime_traces": traces,
        "training_wall_minutes": minutes,
        "provenance": provenance,
        "visual_evidence": visual_evidence(rt, output_dir, samples),
        "claim_boundary": config["claim_boundary"],
        "final_event_source_reads": 0,
        "external_accesses": 0,
        "next_action": "Review the five-fold result; no next seed/candidate is started automatically",
        "ensemble_evaluated": False,
        "limitations": [
            "One seed per fold in this pilot; all five sources have been used in development.",
            "Five sources are development data, not an untouched final test; Hurricane Laura remains sealed.",
            "Idalia has one destroyed case; unsupported source/class cells are descriptive.",
            "No new statistical confidence-interval bootstrap or final-event evaluation.",
        ],
    }
    rt.write_json(output_dir / "summary.json", result)
    rt.write_json(
        output_dir / "validation.json",
        {
            "status": "PASS",
            "summary_sha256": rt.sha256(output_dir / "summary.json"),
            "independent_classification_metrics": "PASS",
            "paired_buildings": 3242,
            "actual_optimizer_budget": "PASS",
            "final_event_source_reads": 0,
        },
    )
    write_summary(output_dir, pilot, metrics, comparison, minutes)
    record_completion(result)
    return result


def write_summary(output_dir, pilot, metrics, comparison, minutes):
    """Write the human-readable metrics from the same paired comparison."""
    control = damage(metrics["control"])
    candidate = damage(metrics[pilot.name])
    lines = [
        f"# Resultado R160 + {pilot.label} con ortomosaicos separados",
        "",
        "Cinco entrenamientos y cinco evaluaciones completos.",
        "",
        f"Entrenamiento: {minutes:.1f} minutos. Comparación emparejada de 3.242 edificios.",
        "",
        f"| Medida | Control ordinario | R160 + {pilot.label} |",
        "|---|---:|---:|",
    ]
    for title, key in (
        ("Macro F1 global", "macro_f1"),
        ("F1 ponderado", "weighted_f1"),
        ("Exactitud equilibrada", "balanced_accuracy"),
        ("Reconocimiento de cualquier daño grave", "combined_major_destroyed_recall"),
    ):
        lines.append(f"| {title} | {control[key]:.5f} | {candidate[key]:.5f} |")
    lines.extend(
        [
            f"| Macro F1 con igual peso por zona | {metrics['control']['equal_orthomosaic_mean_macro_f1']:.5f} "
            f"| {metrics[pilot.name]['equal_orthomosaic_mean_macro_f1']:.5f} |",
            f"| Edificios graves que pasan inadvertidos | "
            f"{metrics['control']['dangerous_false_negative_count']} | "
            f"{metrics[pilot.name]['dangerous_false_negative_count']} |",
        ]
    )
    for label, title in (
        ("major damage", "Recall exacto de daño mayor"),
        ("destroyed", "Recall exacto de destruido"),
    ):
        lines.append(
            f"| {title} | {control['class_metrics'][label]['recall']:.5f} | "
            f"{candidate['class_metrics'][label]['recall']:.5f} |"
        )
    verdict = "Cumple" if comparison["pilot_screen"].startswith("PASS") else "No cumple"
    lines.extend(
        [
            "",
            f"**{verdict} los criterios del screen de una semilla.** Decisión científica: PENDING hasta la revisión.",
            "",
            "Se aplica la regla fijada antes del piloto: mejora de recall binario grave, macro F1 medio "
            "por zona con caída máxima de 0,01 absoluto y salvaguardas de recall por categoría/zona.",
            "",
            f"Una sola semilla no confirma una mejora generalizable. Las decisiones históricas sobre "
            f"{pilot.name} bajo la división anterior se conservan; este experimento estudia transferencia entre "
            f"ortomosaicos.",
            "",
            "La continuación del bootstrap queda aplazada. Este comando no inicia más candidatos ni semillas.",
            "",
            "[Informe completo y métricas por zona/evento](summary.json). [Validación](validation.json). "
            "[Las mismas 50 imágenes](comparacion_visual.html).",
            "",
        ]
    )
    (output_dir / "resultado_es.md").write_text("\n".join(lines))


def record_completion(pilot, root, result):
    """Record the completed pilot once, leaving the scientific decision pending."""
    registry = root / "UAV_PREPROCESSING_EXPERIMENTS.md"
    marker = pilot.completion_marker
    original = registry.read_text()
    if marker not in original:
        registry.write_text(
            original + f"\n\n{marker}\n## R160 + {pilot.label} seed17 pilot completion\n\n"
            f"Five trainings and fixed evaluations completed; 3,242 paired OOF buildings and 6,672 optimizer "
            f"updates verified. Individual pilot screen: `{result['pilot_screen']}`. "
            "Single-seed scientific decision remains PENDING until result review; no automatic KEEP or next seed. "
            f"See the ignored local strict-source {pilot.name} summary and execution state. No external or "
            f"final-event access.\n"
        )


@dataclass(frozen=True)
class PilotReport:
    """Expose the paired report through each historical pilot module."""

    module: ModuleType

    def selected_comparison(self, control, candidate, rule):
        """Select the control comparison associated with this treatment."""
        return selected_comparison(self.module.rt.PILOT, control, candidate, rule)

    def visual_evidence(self, samples):
        """Assemble the registered side-by-side examples for the pilot report."""
        return visual_evidence(self.module.rt, self.module.OUTPUT, samples)

    def aggregate(self, config, prep, audit, schedules, references, guard=lambda: None):
        """Combine fold results and write the pilot's evaluation artifacts."""
        return aggregate(config, prep, audit, schedules, references, guard, rt=self.module.rt,
                         output_dir=self.module.OUTPUT, record_completion=self.module.record_completion)

    def record_completion(self, result):
        """Add the completed pilot to the registry once, pending scientific review."""
        record_completion(self.module.rt.PILOT, self.module.ROOT, result)
