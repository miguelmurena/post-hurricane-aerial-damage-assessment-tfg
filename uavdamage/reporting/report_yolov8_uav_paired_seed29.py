"""Both paired seeds and a frozen crop-alert endpoint; no model calls."""
from __future__ import annotations
import statistics
from pathlib import Path
from uavdamage.experiments.yolo import yolov8_uav_paired_seed29_runtime as rt
from uavdamage.reporting.report_yolov8_uav_repeat_factor_seed17 import condition_metrics, compare_conditions, damage
from uavdamage.reporting import evaluate_yolov8_uav_flips_or_alerts_seed17 as alerts
ROOT, OUTPUT = rt.ROOT, rt.OUTPUT

def selected_comparison(control, candidate, rule):
    rt.require(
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
        "reason": (
            "Single-seed strict-source flips screen only. No automatic KEEP or unseen-event "
            "generalization; historical within-source decisions remain unchanged."
        ),
    }


def paired_seed_statistics(seed_reports):
    """Describe paired training variability; never pool repeated buildings as independent."""
    rt.require(set(seed_reports) == {'17', '29'}, 'Both preregistered seeds must be included')
    fields = ('additional_alerts', 'additional_severe_alerted', 'additional_false_alerts')
    values = {key: [seed_reports[seed]['alerts']['pooled']['versus_control'][key] for seed in ('17', '29')]
              for key in fields}
    return {'seeds': [17, 29], 'unique_buildings': 3242, 'severe_buildings': 757,
            'independent_sample_size_is_not_6484': True, 'confidence_interval': None,
            'paired_increment_vs_own_control': {key: {'mean': statistics.mean(v), 'minimum': min(v), 'maximum': max(v)}
                                               for key, v in values.items()},
            'selection_of_best_seed': False, 'cross_seed_ensemble': False, 'keep_allowed': False}


def verify_completed_report():
    path = OUTPUT / 'report_integrity.json'
    rt.require(path.is_file(), 'Completed report provenance missing')
    for name, digest in rt.read_json(path)['hashes'].items():
        rt.require(rt.sha256(OUTPUT / name) == digest, f'Completed report changed: {name}')


def aggregate(config, prep, schedules, conditions=('control', 'flips_hv'), guard=lambda: None):
    if len(conditions) == 2 and (OUTPUT / 'report_integrity.json').exists():
        verify_completed_report()
        return rt.read_json(OUTPUT / 'summary.json')
    samples, provenance, updates, minutes = {}, [], 0, 0.0
    manifests, folds = {}, {}
    resolved = None
    for fold in prep['folds']:
        fid = fold['fold_id']
        folds[fid] = fold
        rows = rt.qa.read_csv(ROOT / fold['materialized_manifest'])
        manifests[fid] = {r['sample_id']: r for r in rows}
        pair_args = None
        for condition in conditions:
            guard()
            resolved = rt.resolved_config(config, fold, condition)
            training = rt.verify_training(resolved, schedules[fid])
            if pair_args is None:
                pair_args = training['resolved_training_arguments']
            else:
                rt.assert_control_arguments(training['resolved_training_arguments'], pair_args)
            summary = rt.evaluate_run(config, fold, resolved, training, cached_only=True)
            records = rt.qa.load_prediction_records(Path(summary['prediction_record']))
            rt.validate_records(records, rows)
            for record in records:
                record['fold_id'] = fid
            key = 'flips' if condition == 'flips_hv' else 'control'
            samples.setdefault(key, []).extend(records)
            trace = rt.read_json(ROOT / resolved['output_root'] / 'runtime_trace.json')
            updates += trace['optimizer_updates']
            minutes += training['timing']['total_wall_minutes']
            provenance.append(
                {
                    'fold': fid,
                    'condition': condition,
                    'seed': 29,
                    'checkpoint_sha256': summary['checkpoint_sha256'],
                    'prediction_sha256': rt.sha256(Path(summary['prediction_record'])),
                }
            )
    for records in samples.values():
        rt.require(
            len(records) == len({r['sample_id'] for r in records}) == 3242,
            'Each seed/condition requires exactly 3242 OOF buildings',
        )
    rt.require(updates == 6672 * len(conditions), 'Optimizer budget changed')
    metrics = {key: condition_metrics(records, resolved) for key, records in samples.items()}
    if len(conditions) == 1:
        result = {
            'status': 'CONTROL_BLOCK_COMPLETE',
            'seed': 29,
            'new_training_runs': 5,
            'fixed_evaluations': 5,
            'metrics': metrics,
            'provenance': provenance,
            'actual_optimizer_updates': updates,
            'training_wall_minutes': minutes,
            'scientific_decision': 'PENDING',
        }
        rt.write_json(OUTPUT / 'control_summary.json', result)
        d = damage(metrics['control'])
        (OUTPUT / 'control_resultado_es.md').write_text(
            '# R160 — controles con semilla 29\n\nCinco entrenamientos y cinco evaluaciones completos.\n\n'
            f'Macro F1: {d["macro_f1"]:.5f}; media por zona: '
            f'{metrics["control"]["equal_orthomosaic_mean_macro_f1"]:.5f}. '
            f'Recall binario grave con emparejamiento: {d["combined_major_destroyed_recall"]:.5f}. '
            f'Graves inadvertidos: {metrics["control"]["dangerous_false_negative_count"]}.\n\n'
            f'Tiempo de entrenamiento: {minutes:.1f} minutos.\n\n'
            'El siguiente bloque entrenará los cinco modelos R160 + flips, también con semilla 29. '
            'Ejecuta el mismo comando cuando quieras iniciarlo. No ha empezado automáticamente.\n\n'
            '[Métricas completas por clase, zona y evento](control_summary.json).\n'
        )
        return result
    guard()
    classifier = selected_comparison(metrics['control'], metrics['flips'], config['decision_rule'])
    paired_rows, alert_result = alerts.evaluate(samples, {'metrics': metrics})
    historical = rt.read_json(ROOT / 'outputs/local_context/yolov8_uav_flips_or_alerts_seed17/summary.json')
    historical_flips = rt.read_json(
        ROOT / 'outputs/local_context/yolov8_uav_orthomosaic_flips_seed17/summary.json'
    )
    seed_reports = {
        '17': {
            'alerts': historical['alerts'],
            'metrics': historical['original_detector_metrics'],
            'classifier_screen': historical_flips['comparison'],
        },
        '29': {'alerts': alert_result, 'metrics': metrics, 'classifier_screen': classifier},
    }
    statistics_result = paired_seed_statistics(seed_reports)
    selection = rt.read_json(
        ROOT / 'outputs/local_context/yolov8_uav_orthomosaic_flips_error_review/visual_selection.json'
    )
    rt.require(len(selection['records']) == 56, 'Frozen representative set changed')
    pages = alerts.render_visuals(OUTPUT, paired_rows, manifests, folds, selection)
    rt.write_json(OUTPUT / 'paired_alerts_seed29.json', paired_rows)
    result = {
        'experiment_id': config['experiment_id'],
        'status': 'COMPLETE',
        'scientific_decision': 'PENDING',
        'keep_allowed': False,
        'seed_reports': seed_reports,
        'descriptive_seed_statistics': statistics_result,
        'fixed_alert_rule': config['alert_rule'],
        'new_training_runs': 10,
        'fixed_evaluations': 10,
        'scientific_epochs_completed': 300,
        'actual_optimizer_updates': updates,
        'paired_OOF_unique_buildings': 3242,
        'training_wall_minutes': minutes,
        'provenance_seed29': provenance,
        'visual_evidence': {
            'examples': 56,
            'pages': pages,
            'review': 'PENDING',
            'same_previous_selection': True,
        },
        'limitations': [
            'Two seeds on the same development sources; no untouched-event confirmation.',
            'OR recall and false positives cannot decrease relative to either constituent by construction.',
            'Crop alerts presume existing building crops; they do not establish full-scene building discovery.',
            'Classification/segmentation metrics remain separate from crop-alert metrics.',
            'Three Ian orthomosaics are not three independent hurricane events.',
            'Idalia has only one destroyed building; small class/source cells remain descriptive.',
            'No approved false-alarm budget, threshold search, selected best seed or cross-seed ensemble.',
        ],
        'claim_boundary': config['claim_boundary'],
        'final_event_source_reads': 0,
        'external_accesses': 0,
    }
    rt.write_json(OUTPUT / 'summary.json', result)
    (OUTPUT / 'resultado_es.md').write_text(spanish_report(result))
    artifacts = ['paired_alerts_seed29.json', 'summary.json', 'resultado_es.md', *pages]
    rt.write_json(
        OUTPUT / 'report_integrity.json',
        {
            'status': 'PASS',
            'config_sha256': rt.sha256(rt.CONFIG),
            'hashes': {name: rt.sha256(OUTPUT / name) for name in artifacts},
        },
    )
    return result


def spanish_report(result):
    lines = [
        '# R160, flips y alertas OR — semillas 17 y 29',
        '',
        'Diez entrenamientos nuevos y diez evaluaciones de la semilla 29 completos. '
        'Se incluyen las dos semillas, sin escoger la más favorable.',
        '',
        '## Clasificación original de daños',
        '',
        '| Semilla | Modelo | Macro F1 | Macro F1 medio por zona | F1 ponderado | Exactitud equilibrada '
        '| Recall grave emparejado | Graves inadvertidos |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for seed in ('17', '29'):
        for condition in ('control', 'flips'):
            metrics = result['seed_reports'][seed]['metrics'][condition]
            d = damage(metrics)
            lines.append(
                f'| {seed} | {condition} | {d["macro_f1"]:.5f} | {metrics["equal_orthomosaic_mean_macro_f1"]:.5f} | '
                f'{d["weighted_f1"]:.5f} | {d["balanced_accuracy"]:.5f} | '
                f'{100 * d["combined_major_destroyed_recall"]:.2f}% | '
                f'{metrics["dangerous_false_negative_count"]} |'
            )
    lines += [
        '',
        '## Alertas por recorte de edificio',
        '',
        'Activa una alerta cualquier propuesta de daño mayor o destruido con confianza ≥0,50. '
        'OR combina ambos modelos de la misma semilla. Ni la etiqueta real ni el solapamiento con la '
        'máscara real deciden la alerta.',
        '',
        '| Semilla | Estrategia | Recall grave | Precisión | Graves inadvertidos | Falsas alertas | '
        'Recortes a revisar |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for seed in ('17', '29'):
        for strategy in ('control', 'flips', 'combined'):
            v = result['seed_reports'][seed]['alerts']['pooled']['metrics'][strategy]
            precision = 'N/A' if v['precision'] is None else f'{100 * v["precision"]:.2f}%'
            lines.append(
                f'| {seed} | {strategy} | {100 * v["recall"]:.2f}% | {precision} | {v["fn"]} | {v["fp"]} | '
                f'{v["alerts"]} |'
            )
    lines += [
        '',
        '| Semilla | OR: graves adicionales vs R160 | Falsas alertas adicionales | Revisiones adicionales |',
        '|---|---:|---:|---:|',
    ]
    for seed in ('17', '29'):
        v = result['seed_reports'][seed]['alerts']['pooled']['versus_control']
        lines.append(
            f'| {seed} | {v["additional_severe_alerted"]} | {v["additional_false_alerts"]} | {v["additional_alerts"]} |'
        )
    lines += [
        '',
        '## Resultados por zona',
        '',
        '| Semilla | Zona | Macro F1 R160 → flips | Recall OR | Graves añadidos vs R160 | Falsas alertas añadidas |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for seed in ('17', '29'):
        report = result['seed_reports'][seed]
        for source, v in report['alerts']['by_source'].items():
            a = report['metrics']['control']['by_source'][source]['damage_and_ignore_aware_segmentation'][
                'macro_f1'
            ]
            b = report['metrics']['flips']['by_source'][source]['damage_and_ignore_aware_segmentation'][
                'macro_f1'
            ]
            recall = v['metrics']['combined']['recall']
            recall_text = 'N/A' if recall is None else f'{100 * recall:.2f}%'
            delta = v['versus_control']
            lines.append(
                f'| {seed} | {source} | {a:.4f} → {b:.4f} | {recall_text} | '
                f'{delta["additional_severe_alerted"]} | {delta["additional_false_alerts"]} |'
            )
    lines += [
        '',
        '## Interpretación',
        '',
        'La ganancia de recall con OR y su posible aumento de falsas alarmas son consecuencias de la unión de alertas. '
        'Lo que se replica es la magnitud del beneficio y la carga de revisión. La combinación no cambia '
        'el macro F1 del clasificador.',
        '',
    ]
    for seed in ('17', '29'):
        lines.append(
            f'- Semilla {seed}: screen individual de flips '
            f'`{result["seed_reports"][seed]["classifier_screen"]["pilot_screen"]}`.'
        )
    stats = result['descriptive_seed_statistics']['paired_increment_vs_own_control']
    lines += [
        '',
        f'Graves adicionales recuperados por OR frente al R160 de su semilla: media '
        f'{stats["additional_severe_alerted"]["mean"]:.1f}, '
        f'rango {stats["additional_severe_alerted"]["minimum"]}–{stats["additional_severe_alerted"]["maximum"]}. '
        f'Falsas alertas adicionales: media {stats["additional_false_alerts"]["mean"]:.1f}, '
        f'rango {stats["additional_false_alerts"]["minimum"]}–{stats["additional_false_alerts"]["maximum"]}.',
        '',
        '**Decisión: PENDING.** Falta revisar el coste de las falsas alertas y los ejemplos. '
        'Las dos semillas evalúan los mismos 3.242 edificios; no son 6.484 casos independientes. '
        'No se calculan intervalos de confianza ni se afirma generalización a un huracán nuevo. Laura sigue aislado.',
        '',
        '[Métricas completas por clase, evento y modalidad; calibración, matrices de confusión y '
        'salvaguardas](summary.json).',
        '',
        'Los mismos 56 ejemplos anteriores (cajas de propuestas y máscara real solo para revisión):',
        '',
    ]
    lines += [f'- [Ejemplos {i}]({name})' for i, name in enumerate(result['visual_evidence']['pages'], 1)]
    return '\n'.join(lines) + '\n'
