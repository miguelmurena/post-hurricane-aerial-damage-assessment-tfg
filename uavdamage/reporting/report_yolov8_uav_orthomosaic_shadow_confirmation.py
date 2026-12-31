"""Paired seed reports; repeated seeds do not multiply independent buildings."""
from __future__ import annotations
import html
import statistics
from pathlib import Path
from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_shadow_confirmation_runtime as rt
from uavdamage.reporting.report_yolov8_uav_repeat_factor_seed17 import condition_metrics, damage
from uavdamage.reporting.report_yolov8_uav_orthomosaic_shadow_seed17 import selected_comparison


def seed_statistics(reports):
    keys = (
        "macro_f1",
        "weighted_f1",
        "balanced_accuracy",
        "combined_major_destroyed_recall",
        "equal_orthomosaic_mean_macro_f1",
        "dangerous_false_negative_count",
    )
    values = {key: [reports[str(s)]["comparison"]["deltas"][key] for s in (17, 29, 43)] for key in keys}
    return {
        "unique_buildings": 3242,
        "severe_buildings": 757,
        "independent_buildings_tripled": False,
        "seed_order": [17, 29, 43],
        "improving_severe_recall_seeds": sum(v > 0 for v in values["combined_major_destroyed_recall"]),
        "registered_screen_passes": sum(all(r["comparison"]["checks"].values()) for r in reports.values()),
        "paired_deltas": {
            k: {
                "values": v,
                "mean": statistics.mean(v),
                "sample_sd": statistics.stdev(v),
                "minimum": min(v),
                "maximum": max(v),
            }
            for k, v in values.items()
        },
        "confidence_interval": None,
        "scientific_decision": "PENDING",
        "keep_allowed": False,
        "interpretation": (
            "Descriptive seed variation on the same development buildings; original per-seed safeguards "
            "retained."
        ),
    }


def new_summary(config, fold, block, schedules):
    seed,_ = rt.BLOCKS[block]
    resolved = rt.resolved_config(config,fold,block)
    training = rt.verify_training(resolved,schedules[(seed,fold["fold_id"])])
    return rt.evaluate_run(config,fold,resolved,training,cached_only=True)


def seed_report(config, prep, schedules, seed, guard=lambda: None):
    samples = {"control": [], "shadow": []}
    provenance = []
    for fold in prep["folds"]:
        guard()
        control = rt.control_reference(config, fold, seed, schedules)
        candidate = (
            rt.reused_summary(config, fold, 17, "shadow10_25")
            if seed == 17
            else new_summary(config, fold, "shadow29" if seed == 29 else "shadow43", schedules)
        )
        rt.assert_control_arguments(
            candidate["training"]["resolved_training_arguments"],
            control["training"]["resolved_training_arguments"],
        )
        for condition, summary in (("control", control), ("shadow", candidate)):
            records = rt.qa.load_prediction_records(Path(summary["prediction_record"]))
            rt.validate_records(records, rt.qa.read_csv(rt.ROOT / fold["materialized_manifest"]))
            samples[condition].extend(records)
            provenance.append(
                {
                    "seed": seed,
                    "fold": fold["fold_id"],
                    "condition": condition,
                    "checkpoint_sha256": summary["checkpoint_sha256"],
                    "prediction_sha256": rt.sha256(Path(summary["prediction_record"])),
                }
            )
    for records in samples.values():
        rt.require(
            len(records) == len({r["sample_id"] for r in records}) == 3242,
            "Incomplete/duplicated OOF population",
        )
    rt.require(
        {r["sample_id"] for r in samples["control"]} == {r["sample_id"] for r in samples["shadow"]},
        "Paired populations differ",
    )
    resolved = rt.legacy.run_config(rt.for_seed(config, seed), prep["folds"][0], "control")
    metrics = {k: condition_metrics(v, resolved) for k, v in samples.items()}
    comparison = selected_comparison(metrics["control"], metrics["shadow"], config["decision_rule"])
    return {
        "seed": seed,
        "metrics": metrics,
        "comparison": comparison,
        "provenance": provenance,
        "scientific_decision": "PENDING",
        "keep_allowed": False,
    }, samples


def write_result(name, report):
    rt.write_json(rt.OUTPUT / (name + ".json"), report)
    lines = [
        "# Resultado de confirmación de sombras",
        "",
        "Época 30, confianza 0,50 e IoU de máscara 0,50 fijas.",
        "",
    ]
    if "comparison" in report:
        a, b = damage(report["metrics"]["control"]), damage(report["metrics"]["shadow"])
        lines += [
            f"Semilla {report['seed']}. Comparación emparejada de 3.242 edificios.",
            "",
            "| Métrica | Control | Sombras |",
            "|---|---:|---:|",
        ]
        for label, key in (
            ("Macro F1", "macro_f1"),
            ("F1 ponderado", "weighted_f1"),
            ("Balanced accuracy", "balanced_accuracy"),
            ("Recall binario grave", "combined_major_destroyed_recall"),
        ):
            lines.append(f"| {label} | {a[key]:.6f} | {b[key]:.6f} |")
        for condition in ("control", "shadow"):
            m = report["metrics"][condition]
            lines += [
                "",
                f"{condition}: omisiones graves {m['dangerous_false_negative_count']}; F1 medio por fuente "
                f"{m['equal_orthomosaic_mean_macro_f1']:.6f}.",
            ]
        lines += [
            "",
            f"Criterios registrados: **{report['comparison']['pilot_screen']}**.",
            "",
            "Las salvaguardas exactas de major/destroyed se conservan, aunque el recall grave agregado mejore.",
        ]
    lines += [
        "",
        "Decisión PENDING; no KEEP ni inicio automático de otro bloque. Métricas por "
        "clase/fuente/evento/UAS y calibración en el JSON.",
    ]
    (rt.OUTPUT / (name + "_resultado_es.md")).write_text("\n".join(lines) + "\n")
    register_report(name, [rt.OUTPUT / (name + suffix) for suffix in (".json", "_resultado_es.md")])


def register_report(name, paths):
    rt.write_json(rt.OUTPUT/(name+"_integrity.json"), {
        "artifact_hashes": {p.name: rt.sha256(p) for p in paths}})


def verify_report(name):
    registration = rt.read_json(rt.OUTPUT/(name+"_integrity.json"))
    for filename, digest in registration["artifact_hashes"].items():
        rt.require(Path(filename).name == filename, "Report path must remain local")
        rt.require(rt.sha256(rt.OUTPUT/filename) == digest, "Completed report changed; do not regenerate")


def block_report(config, prep, schedules, block, guard=lambda:None):
    seed,condition=rt.BLOCKS[block]
    if condition != "control":
        report,_=seed_report(config,prep,schedules,seed,guard)
    else:
        samples=[]
        for fold in prep["folds"]:
            guard()
            summary=new_summary(config,fold,block,schedules)
            samples.extend(rt.qa.load_prediction_records(Path(summary["prediction_record"])))
        rt.require(len(samples)==len({r["sample_id"] for r in samples})==3242,"Incomplete controls")
        resolved=rt.resolved_config(config,prep["folds"][0],block)
        report={"seed":seed,"condition":"control","metrics":condition_metrics(samples,resolved),
                "scientific_decision":"PENDING","interpretation":"Actual controls only; no shadow43 result yet."}
    write_result(block,report)
    return report


def aggregate(config, prep, schedules, guard=lambda: None):
    reports, samples = {}, {}
    for seed in (17, 29, 43):
        reports[str(seed)], samples[str(seed)] = seed_report(config, prep, schedules, seed, guard)
    stats = seed_statistics(reports)
    result = {
        "experiment_id": rt.EXPERIMENT,
        "status": "COMPLETE",
        "scientific_decision": "PENDING",
        "keep_allowed": False,
        "seeds": reports,
        "descriptive_confirmation": stats,
        "new_trainings": 15,
        "reused_trainings": 15,
        "new_scientific_epochs": 450,
        "new_fixed_evaluations": 15,
        "unique_OOF_buildings": 3242,
        "claim_boundary": config["claim_boundary"],
        "ensemble_evaluated": False,
        "final_event_source_reads": 0,
        "external_accesses": 0,
        "human_prediction_visual_review": "PENDING",
    }
    rt.write_json(rt.OUTPUT / "summary.json", result)
    lines = [
        "# Confirmación descriptiva de sombras: semillas 17, 29 y 43",
        "",
        "Se conservan los mismos 3.242 edificios. Las semillas no triplican la población independiente.",
        "",
        "| Semilla | Δ recall grave | Δ omisiones graves | Δ F1 medio por fuente | Criterios originales |",
        "|---|---:|---:|---:|---|",
    ]
    for seed, r in reports.items():
        d = r["comparison"]["deltas"]
        lines.append(
            f"| {seed} | {d['combined_major_destroyed_recall']:+.6f} | {d['dangerous_false_negative_count']:+d} "
            f"| {d['equal_orthomosaic_mean_macro_f1']:+.6f} | {r['comparison']['pilot_screen']} |"
        )
    lines += [
        "",
        f"Recall grave mejora en {stats['improving_severe_recall_seeds']}/3 semillas. Criterios completos pasan "
        f"en {stats['registered_screen_passes']}/3.",
        "",
        "Decisión PENDING. Revisar todos los daños graves por categoría y fuente, curvas y máscaras "
        "antes de cualquier adopción.",
        "No se elige la mejor semilla, otro umbral ni un checkpoint anterior. Laura sigue aislado.",
        "[Métricas completas](summary.json). [Las mismas 50 muestras en las tres semillas](comparacion_visual.html).",
    ]
    (rt.OUTPUT / "resultado_es.md").write_text("\n".join(lines) + "\n")
    selection = rt.read_json(
        rt.ROOT / "outputs/local_context/yolov8_uav_severe_positive_seed17/control_visual_selection.json"
    )
    old = rt.read_json(rt.ROOT / config["reference_config"])
    manifest = rt.ROOT / old["base_r160_manifest"]
    rows = {r["sample_id"]: r for r in rt.qa.read_csv(manifest)}
    indices = {
        seed: {cond: {r["sample_id"]: r for r in recs} for cond, recs in ss.items()}
        for seed, ss in samples.items()
    }
    cards = []
    rt.require(len(selection["rows"]) == 50, "Representative selection changed")
    for item in selection["rows"]:
        sid = item["sample_id"]
        row = rows[sid]
        path = (manifest.parent / row["image_path"]).resolve()
        rt.require(rt.sha256(path) == row["image_file_sha256"], "Representative RGB changed")
        labels = []
        for seed, conditions in indices.items():
            for cond, index in conditions.items():
                predictions = sorted(
                    (p for p in index[sid]["predictions"] if p["confidence"] >= 0.5),
                    key=lambda p: (-p["confidence"], p["class_id"]),
                )
                matched = next((p for p in predictions if p["mask_iou_ignore"] >= 0.5), None)
                label = "sin edificio emparejado" if matched is None else rt.qa.CLASS_NAMES[matched["class_id"]]
                labels.append(f"<p>{seed} {cond}: {html.escape(label)}</p>")
        cards.append(
            f'<article><img src="{html.escape(path.as_uri(), quote=True)}" alt="R160 original" width="160" '
            f'height="160"><p>{html.escape(row["label"])}</p>{"".join(labels)}</article>'
        )
    (rt.OUTPUT / "comparacion_visual.html").write_text(
        '<!doctype html><html lang="es"><meta charset="utf-8"><title>Sombras: tres '
        'semillas</title><style>body{font:16px '
        'system-ui;margin:32px}main{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}article{border:1px '
        'solid #ddd;padding:16px}</style><h1>Las mismas 50 muestras</h1><p>Emparejamiento de evaluación '
        'con referencia, sin nuevas inferencias. Revisión humana pendiente; muestra de errores, sin '
        'estimación de prevalencia.</p><main>'
        + ''.join(cards)
        + '</main></html>'
    )
    register_report(
        "summary", [rt.OUTPUT / name for name in ("summary.json", "resultado_es.md", "comparacion_visual.html")]
    )
    return result
