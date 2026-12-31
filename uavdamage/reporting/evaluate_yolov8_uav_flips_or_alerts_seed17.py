#!/usr/bin/env python3
"""Fixed OR safety alerts from cached predictions, never model inference.

Classification remains the original flips detector output. Binary alerts are
generated from prediction fields only; target masks are used only in scoring
and illustrations. This is a post-hoc development analysis, not confirmation.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as qa

logger = get_logger(__name__)

CONFIG = ROOT / 'configs/yolov8_uav_flips_or_alerts_seed17.json'
THRESHOLD = .5
STRATEGIES = ('control', 'flips', 'combined')
DISPLAY = {'control': 'R160', 'flips': 'R160 + flips', 'combined': 'Alerta combinada'}


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def generate_alert(predictions):
    """Only class/confidence/rank/box may enter the decision; no target fields."""
    drivers = []
    for p in predictions:
        cls, confidence = int(p['class_id']), float(p['confidence'])
        qa.require(cls in range(4) and math.isfinite(confidence) and 0 <= confidence <= 1,
                   'Invalid prediction class/confidence')
        if cls in (2, 3) and confidence >= THRESHOLD:
            drivers.append({k: p[k] for k in ('rank', 'class_id', 'confidence', 'box_xyxy')})
    drivers.sort(key=lambda p: (-p['confidence'], p['class_id'], p['rank']))
    return {'alert': bool(drivers), 'drivers': drivers}


def paired_decision(control_predictions, flips_predictions):
    control, flips = generate_alert(control_predictions), generate_alert(flips_predictions)
    return {'control': control, 'flips': flips,
            'combined': {'alert': control['alert'] or flips['alert']}}


def ratio(n, d):
    return n / d if d else None


def binary_metrics(rows, strategy):
    counts = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
    for r in rows:
        truth, alarm = r['true_class_id'] >= 2, r['alerts'][strategy]['alert']
        counts[('tp' if alarm else 'fn') if truth else ('fp' if alarm else 'tn')] += 1
    tp, fp, tn, fn = (counts[k] for k in ('tp', 'fp', 'tn', 'fn'))
    recall, specificity = ratio(tp, tp+fn), ratio(tn, tn+fp)
    return {
        'n': len(rows), **counts, 'severe_support': tp+fn, 'nonsevere_support': tn+fp,
        'alerts': tp+fp, 'alert_fraction': ratio(tp+fp, len(rows)),
        'recall': recall, 'precision': ratio(tp, tp+fp), 'f1': ratio(2*tp, 2*tp+fp+fn),
        'false_positive_rate': ratio(fp, fp+tn), 'specificity': specificity,
        'balanced_accuracy': (recall+specificity)/2 if recall is not None and specificity is not None else None,
        'confusion_matrix': [[tn, fp], [fn, tp]],
        'confusion_matrix_order': 'rows: true nonsevere,severe; columns: no alert,alert',
        'true_severe_alerts_without_any_qualified_severe_mask': sum(
            r['true_class_id'] >= 2 and r['alerts'][strategy]['alert'] and
            not r['geometry_evaluation_only'][strategy] for r in rows),
    }


def incremental(rows, baseline):
    extra = [r for r in rows if r['alerts']['combined']['alert'] and not r['alerts'][baseline]['alert']]
    recovered = sum(r['true_class_id'] >= 2 for r in extra)
    false = len(extra)-recovered
    return {'additional_alerts': len(extra), 'additional_severe_alerted': recovered,
            'additional_false_alerts': false, 'additional_false_alerts_per_severe_recovered': ratio(false, recovered),
            'lost_severe_alerts': sum(r['true_class_id'] >= 2 and r['alerts'][baseline]['alert'] and
                                     not r['alerts']['combined']['alert'] for r in rows)}


def aggregate(rows):
    metrics = {s: binary_metrics(rows, s) for s in STRATEGIES}
    for base in ('control', 'flips'):
        qa.require(metrics['combined']['tp'] >= metrics[base]['tp'] and
                   metrics['combined']['fp'] >= metrics[base]['fp'], 'OR monotonicity failed')
    return {'metrics': metrics, 'versus_control': incremental(rows, 'control'),
            'versus_flips': incremental(rows, 'flips')}


def preflight():
    from PIL import ImageFont

    ImageFont.truetype(_platform.arial_font(), 16)
    branch = subprocess.run(
        ['git', 'branch', '--show-current'], cwd=ROOT, check=True, text=True, capture_output=True
    ).stdout.strip()
    qa.require(branch == 'miguel/uav-preprocessing', 'Unexpected branch. No branch change made.')
    cfg = qa.read_json(CONFIG)
    gate = qa.read_json(ROOT / 'outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json')[
        'current_review_gate'
    ]
    qa.require(
        gate['candidate'] == cfg['experiment_id'] and gate.get('cached_evaluation_authorized') is True,
        'The current local state does not authorize alert evaluation.',
    )
    qa.require(
        cfg['confidence_threshold'] == THRESHOLD
        and cfg['severe_class_ids'] == [2, 3]
        and cfg['alert_rule'] == 'any_cached_severe_prediction_at_or_above_threshold'
        and cfg['fusion'] == 'logical_or'
        and cfg['checkpoint_epoch'] == 30
        and not cfg['ground_truth_used_to_generate_alerts']
        and not cfg['geometry_used_to_generate_alerts'],
        'Fixed protocol changed',
    )
    out = qa.project_path(cfg['output_root'])
    qa.require(
        out == ROOT / 'outputs/local_context/yolov8_uav_flips_or_alerts_seed17', 'Unexpected output root'
    )
    subprocess.run(['git', 'check-ignore', '-q', str(out / 'summary.json')], cwd=ROOT, check=True)
    registration = qa.read_json(qa.project_path(cfg['registration']))
    for p, sha in registration['hashes'].items():
        qa.require(qa.sha256_file(ROOT / p) == sha, 'Registered analysis input/source changed: ' + p)
    parent = qa.project_path(cfg['parent_output'])
    frozen = qa.read_json(parent / 'runtime_registration.json')['source_hashes']
    for p, sha in frozen.items():
        qa.require(qa.sha256_file(ROOT / p) == sha, 'Frozen training input/source changed: ' + p)
    parent_cfg = qa.read_json(qa.project_path(cfg['parent_config']))
    ref_cfg = qa.read_json(qa.project_path(parent_cfg['reference_config']))
    prep = qa.read_json(qa.project_path(parent_cfg['reference_preparation']))
    manifests, isolation = qa.validate_split(ref_cfg, prep)
    original = qa.read_json(parent / 'summary.json')
    qa.require(
        original['status'] == 'COMPLETE'
        and original['fixed_checkpoint_epoch'] == 30
        and original['fixed_confidence_threshold'] == THRESHOLD,
        'Parent evaluation changed',
    )
    expected = {(p['fold'], p['condition']): p['prediction_sha256'] for p in original['provenance']}
    all_samples = {'control': [], 'flips': []}
    provenance = []
    for fold in prep['folds']:
        fid = fold['fold_id']
        for condition in ('control', 'flips'):
            folder = qa.project_path(ref_cfg['local_output_root']) if condition == 'control' else parent
            run_condition = 'control' if condition == 'control' else 'flips_hv'
            path = folder / 'runs' / f'{fid}__{run_condition}__seed17' / 'predictions/epoch30_fixed.jsonl.gz'
            sha = qa.sha256_file(path)
            qa.require(sha == expected[(fid, condition)], 'Prediction cache hash changed')
            records = qa.load_prediction_records(path)
            qa.require(
                len(records) == len({r['sample_id'] for r in records}) == len(manifests[fid])
                and {r['sample_id'] for r in records} == set(manifests[fid]),
                'OOF IDs changed',
            )
            for rec in records:
                meta = manifests[fid][rec['sample_id']]
                qa.require(
                    (rec['true_class_id'], rec['source_file'], rec['event'])
                    == (int(meta['class_id']), meta['source_file'], meta['event']),
                    'Pair metadata changed',
                )
                qa.require(
                    rec['imagery_modality'] == 'UAS' and 'laura' not in json.dumps(rec).lower(),
                    'Unexpected event/modality',
                )
                rec['fold_id'] = fid
            all_samples[condition].extend(records)
            provenance.append({'fold_id': fid, 'condition': condition, 'path': str(path), 'sha256': sha})
    for records in all_samples.values():
        qa.require(
            len(records) == len({r['sample_id'] for r in records}) == cfg['expected_oof_buildings'],
            'Population mismatch',
        )
        qa.require(
            sum(r['true_class_id'] >= 2 for r in records) == cfg['expected_severe_buildings'],
            'Severe population mismatch',
        )
    visual = qa.read_json(qa.project_path(cfg['visual_reference']))
    qa.require(visual['count'] == len(visual['records']) == 56, 'Representative samples changed')
    folds = {f['fold_id']: f for f in prep['folds']}
    for selected in visual['records']:
        fid, sid = selected['fold_id'], selected['sample_id']
        meta, fold = manifests[fid][sid], folds[fid]
        image = (qa.project_path(fold['fold_root']) / meta['image_path']).resolve()
        qa.require(
            image.is_relative_to(ROOT / 'outputs/local_context/yolov8_uav_phase10/resolution_160'),
            'Image outside approved root',
        )
        qa.require(
            qa.sha256_file(image) == selected['image_sha256'] == meta['image_file_sha256'],
            'Representative image changed',
        )
        target = qa.project_path(fold['fold_root']) / 'evaluation_targets' / f'{sid}.png'
        target_hash = next(
            r['mask_sha256'] for r in fold['evaluation_target_summary']['records'] if r['sample_id'] == sid
        )
        qa.require(
            qa.sha256_file(target) == target_hash == selected['target_sha256'], 'Original target changed'
        )
    return (
        cfg,
        out,
        original,
        all_samples,
        manifests,
        folds,
        visual,
        {
            'status': 'PASS',
            'registered_analysis_hashes': len(registration['hashes']),
            'historical_hashes': len(frozen),
            'split_isolation': isolation,
            'prediction_caches': provenance,
            'paired_oof_buildings': 3242,
            'severe_buildings': 757,
            'verified_visual_examples': 56,
            'registration_sha256': qa.sha256_file(qa.project_path(cfg['registration'])),
        },
    )


def evaluate(samples, original):
    # Reproduce the old metric before adding a separate, target-independent alert.
    for condition, records in samples.items():
        qa.compare_metrics(
            qa.independently_compute_metrics(records),
            original['metrics'][condition]['pooled']['damage_and_ignore_aware_segmentation'],
            condition,
        )
    indexed = {c: {r['sample_id']: r for r in rr} for c, rr in samples.items()}
    rows = []
    for sid in sorted(indexed['control']):
        c, f = indexed['control'][sid], indexed['flips'][sid]
        decisions = paired_decision(c['predictions'], f['predictions'])
        # Only after generation: compare qualifying alert proposals with target geometry.
        geometry = {
            name: any(
                p['class_id'] in (2, 3) and p['confidence'] >= THRESHOLD and p['mask_iou_ignore'] >= 0.5
                for p in rec['predictions']
            )
            for name, rec in [('control', c), ('flips', f)]
        }
        geometry['combined'] = geometry['control'] or geometry['flips']
        rows.append(
            {
                'sample_id': sid,
                'fold_id': c['fold_id'],
                'event': c['event'],
                'source_file': c['source_file'],
                'imagery_modality': c['imagery_modality'],
                'true_class_id': c['true_class_id'],
                'alerts': decisions,
                'geometry_evaluation_only': geometry,
            }
        )
    result = {
        'pooled': aggregate(rows),
        'by_source': {
            key: aggregate([r for r in rows if r['source_file'] == key])
            for key in sorted({r['source_file'] for r in rows})
        },
        'by_event': {
            key: aggregate([r for r in rows if r['event'] == key]) for key in sorted({r['event'] for r in rows})
        },
        'by_true_damage_class': {
            qa.CLASS_NAMES[c]: aggregate([r for r in rows if r['true_class_id'] == c]) for c in range(4)
        },
    }
    result['equal_source_mean'] = {
        strategy: {
            field: sum(v['metrics'][strategy][field] for v in result['by_source'].values())
            / len(result['by_source'])
            for field in ('recall', 'precision', 'false_positive_rate', 'alert_fraction')
            if all(v['metrics'][strategy][field] is not None for v in result['by_source'].values())
        }
        for strategy in STRATEGIES
    }
    return rows, result


def render_visuals(out, rows, manifests, folds, selection):
    from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

    by_id = {r['sample_id']: r for r in rows}
    font = ImageFont.truetype(_platform.arial_font(), 16)
    pages = []
    for fid in sorted(folds):
        selected = [x for x in selection['records'] if x['fold_id'] == fid]
        for page, start in enumerate(range(0, len(selected), 8), 1):
            batch = selected[start : start + 8]
            sheet = Image.new('RGB', (1080, 82 + 340 * ((len(batch) + 1) // 2)), '#f5f3ed')
            draw = ImageDraw.Draw(sheet)
            draw.text(
                (12, 10),
                fid + ' | same 56 previous representatives | no label changes',
                font=font,
                fill='#15232f',
            )
            draw.text(
                (12, 33),
                'Cyan: original target. Orange: highest-confidence severe alert proposal BOX, not mask.',
                font=font,
                fill='#15232f',
            )
            draw.text(
                (12, 56),
                'Alert uses predictions only. Label/target shown for review, never to select an alert.',
                font=font,
                fill='#15232f',
            )
            for i, item in enumerate(batch):
                sid = item['sample_id']
                row = by_id[sid]
                meta = manifests[fid][sid]
                base = qa.project_path(folds[fid]['fold_root'])
                im = Image.open(base / meta['image_path']).convert('RGB')
                target = (
                    Image.open(base / 'evaluation_targets' / f'{sid}.png')
                    .convert('L')
                    .point(lambda x: 255 if x else 0)
                )
                edge = ImageChops.subtract(target, target.filter(ImageFilter.MinFilter(3)))
                im.paste((0, 255, 255), mask=edge)
                x, y = 12 + (i % 2) * 540, 82 + (i // 2) * 340
                draw.text(
                    (x, y),
                    sid[:12] + ' | label: ' + qa.CLASS_NAMES[row['true_class_id']],
                    font=font,
                    fill='#15232f',
                )
                draw.text(
                    (x, y + 23),
                    'Combined severe alert: ' + ('YES' if row['alerts']['combined']['alert'] else 'NO'),
                    font=font,
                    fill='#862c20',
                )
                for j, condition in enumerate(('control', 'flips')):
                    decision = row['alerts'][condition]
                    tile = im.resize((232, 232), Image.Resampling.NEAREST)
                    p = decision['drivers'][0] if decision['drivers'] else None
                    if p:
                        ImageDraw.Draw(tile).rectangle(
                            [max(0, min(231, v * 232 / 160)) for v in p['box_xyxy']], outline='#ff9600', width=2
                        )
                    px = x + 260 * j
                    draw.text(
                        (px, y + 46),
                        DISPLAY[condition] + ': ' + ('ALERT' if decision['alert'] else 'no alert'),
                        font=font,
                        fill='#15232f',
                    )
                    sheet.paste(tile, (px, y + 68))
                    description = (
                        (('major' if p['class_id'] == 2 else 'destroyed') + f" | conf {p['confidence']:.3f}")
                        if p
                        else 'No severe proposal >= 0.50'
                    )
                    draw.text((px, y + 305), description, font=font, fill='#15232f')
            target_path = out / f'{fid}_alerts_{page:02d}.png'
            sheet.save(target_path)
            pages.append(target_path.name)
    return pages


def pct(x):
    return 'N/A' if x is None else f'{100*x:.2f} %'.replace('.', ',')


def spanish_report(summary, out):
    a = summary['alerts']; pooled = a['pooled']; lines = [
        '# R160 + flips y alerta combinada de daño grave', '',
        'Análisis exploratorio de predicciones guardadas. **Decisión científica: PENDING.**', '',
        'Se conserva íntegra la salida original del detector con flips. Se añade una alerta por recorte '
        'de edificio cuando R160 o R160 + flips tienen alguna propuesta «daño mayor» o «destruido» con '
        'confianza ≥ 0,50. Una propuesta grave basta aunque otra categoría tenga más confianza. No se '
        'buscan umbrales ni se elige el modelo usando la etiqueta real.', '',
        '**Esta alerta por recorte no exige un emparejamiento correcto de máscara.** Puede activarse por '
        'una propuesta mal situada o por otro objeto dentro del recorte. Las etiquetas reales sirven '
        'únicamente para puntuar y el encaje de máscara se informa como diagnóstico. Por ello, estos '
        'recalls no son directamente la métrica histórica de reconocimiento grave del detector.', '',
        '## Alertas por recorte: comparación con la misma regla', '',
        '| Sistema | Graves alertados / 757 | Recall grave | Graves sin alerta | Falsas alertas | '
        'Precisión | Recortes a revisar |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for strategy in STRATEGIES:
        m = pooled['metrics'][strategy]
        lines.append(
            f"| {DISPLAY[strategy]} | {m['tp']} | {pct(m['recall'])} | {m['fn']} | {m['fp']} | "
            f"{pct(m['precision'])} | {m['alerts']} ({pct(m['alert_fraction'])}) |"
        )
    lines += ['', (
        'Una falsa alerta es un recorte etiquetado «sin daño» o «daño menor» que se envía a revisión. No '
        'es el conteo total de falsos positivos del detector.'
    ), '', '## Beneficio y coste adicional', '']
    for base in ('control', 'flips'):
        d = pooled['versus_'+base]
        cost = (
            'N/A'
            if d['additional_false_alerts_per_severe_recovered'] is None
            else f"{d['additional_false_alerts_per_severe_recovered']:.2f}"
        )
        lines.append(
            f"- Frente a {DISPLAY[base]}: {d['additional_severe_alerted']} graves adicionales con alerta, "
            f"{d['additional_false_alerts']} falsas alertas adicionales y {d['additional_alerts']} revisiones "
            f"adicionales. Falsas alertas por grave recuperado: {cost}."
        )
    lines += [
        '',
        '**Por construcción, la unión de alertas no puede perder alertas existentes ni reducir las falsas '
        'alertas de ninguno de los dos sistemas.** El aumento de recall por sí solo no demuestra que la '
        'combinación sea mejor; hay que valorar el coste de revisión. No se ha fijado un presupuesto aceptable '
        'de falsas alarmas ni se concede KEEP automáticamente.',
        '',
        '## Resultados por zona',
        '',
        '| Zona | Recall R160 | Recall flips | Recall combinado | Falsas alertas R160 / flips / combinación |',
        '|---|---:|---:|---:|---:|',
    ]
    for source, data in a['by_source'].items():
        mm = data['metrics']
        lines.append(
            f"| {source} | {pct(mm['control']['recall'])} | {pct(mm['flips']['recall'])} | "
            f"{pct(mm['combined']['recall'])} | {mm['control']['fp']} / {mm['flips']['fp']} / "
            f"{mm['combined']['fp']} |"
        )
    lines += [
        '',
        '## Resultados por evento',
        '',
        '| Evento | Recall R160 | Recall flips | Recall combinado | Falsas alertas combinadas |',
        '|---|---:|---:|---:|---:|',
    ]
    for event, data in a['by_event'].items():
        mm = data['metrics']
        lines.append(
            f"| {event} | {pct(mm['control']['recall'])} | {pct(mm['flips']['recall'])} | "
            f"{pct(mm['combined']['recall'])} | {mm['combined']['fp']} |"
        )
    lines += [
        '',
        '## Efectos sobre cada clase',
        '',
        '| Clase real | Edificios | Alertados R160 | Alertados flips | Alertados combinación |',
        '|---|---:|---:|---:|---:|',
    ]
    for cls, data in a['by_true_damage_class'].items():
        mm = data['metrics']
        lines.append(
            f"| {cls} | {mm['control']['n']} | {mm['control']['alerts']} | {mm['flips']['alerts']} | "
            f"{mm['combined']['alerts']} |"
        )
    lines += [
        '',
        '## Clasificación y segmentación originales: sin cambios',
        '',
        '| Métrica original | R160 | R160 + flips, también con alerta añadida |',
        '|---|---:|---:|',
    ]
    parent = summary['original_detector_metrics']
    for key, label in [
        ('macro_f1', 'Macro F1'),
        ('weighted_f1', 'F1 ponderado'),
        ('balanced_accuracy', 'Exactitud equilibrada'),
        ('combined_major_destroyed_recall', 'Recall grave con emparejamiento de máscara'),
        ('building_coverage', 'Cobertura de edificios'),
        ('ignore_aware_dice', 'Dice'),
        ('ignore_aware_mean_iou', 'IoU medio'),
        ('ignore_aware_foreground_mean_iou', 'IoU de edificio'),
    ]:
        vals = [parent[c]['pooled']['damage_and_ignore_aware_segmentation'][key] for c in ('control', 'flips')]
        lines.append(f'| {label} | {vals[0]:.5f} | {vals[1]:.5f} |')
    lines += ['', (
        'Se conservan por identidad las predicciones originales: mantener su macro F1 no demuestra una '
        'mejora conjunta de un único clasificador. Las métricas completas originales (por clase, matriz '
        'de confusión, segmentación y diagnóstico de calibración), así como las matrices binarias de '
        'alertas y los promedios por zona, están en summary.json.'
    ), '', '## Límites y siguiente paso', '']
    for strategy in STRATEGIES:
        count = pooled['metrics'][strategy]['true_severe_alerts_without_any_qualified_severe_mask']
        lines.append(
            f'- {DISPLAY[strategy]}: {count} recortes graves alertados sin ninguna propuesta grave activadora '
            f'con IoU de máscara ≥ 0,50. Son alertas del recorte, no detecciones graves correctamente '
            f'localizadas.'
        )
    lines += [
        '',
        'La regla usa solo predicciones. La evaluación es posterior a haber visto los resultados de desarrollo '
        'y usa una sola semilla; no confirma generalización a eventos nuevos. Laura permanece aislada. Los '
        'scores de confianza y la alerta OR no son probabilidades calibradas. La propuesta no mejora las '
        'máscaras ni se ha probado como detector de una escena completa.',
        '',
        'Usar ambos modelos en el futuro requeriría dos inferencias; este análisis solo reutiliza sus '
        'predicciones. Los flips individuales siguen sin superar sus criterios anteriores. Revisar graves '
        'recuperados, falsas alarmas y carga por zona antes de autorizar una confirmación independiente. No se '
        'inicia automáticamente otra semilla, entrenamiento o inferencia.',
        '',
        '## Evidencia visual',
        '',
        'Se muestran exactamente los mismos 56 ejemplos de la revisión anterior. La selección es ilustrativa y '
        'depende de los errores anteriores; no estima prevalencia. Cian: contorno real. Naranja: caja de la '
        'propuesta grave que activa la alerta, no máscara predicha. Las máscaras predichas completas no están '
        'guardadas. Los ejemplos nuevos necesitan revisión humana.',
        '',
    ]
    lines.extend(f'- [{name}]({out/name})' for name in summary['visual_evidence']['pages'])
    lines += [
        '',
        f"Comprobaciones: {summary['validation']['historical_hashes']} huellas históricas intactas, diez caches "
        f"verificadas, 3.242 edificios emparejados, separación por fuente/grupo y 56 imágenes/contornos "
        f"originales verificados. Sin modelos, entrenamientos, inferencias ni servicios externos nuevos.",
        '',
    ]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--check-only', action='store_true', help='Validate local inputs without calculating new results.'
    )
    args = parser.parse_args()
    started = time.monotonic()
    logger.info('1/3 — Checking saved predictions, protocol and orthomosaic isolation.', extra={"flush": True})
    cfg, out, original, samples, manifests, folds, visual, validation = preflight()
    if args.check_only:
        logger.info(
            f"PASS: ten caches, 3,242 buildings and 56 examples. No new results calculated. "
            f"{time.monotonic() - started:.2f} s."
        )
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.analysis.lock').open('a') as lock:
        try:
            _platform.lock_exclusive(lock)
        except BlockingIOError as exc:
            raise RuntimeError('This analysis is already running in another terminal.') from exc
        complete = out / 'execution_state.json'
        if complete.exists():
            previous = qa.read_json(complete)
            qa.require(previous['status'] == 'COMPLETE', 'Previous output is incomplete')
            qa.require(
                previous['registration_sha256'] == validation['registration_sha256'],
                'Previous output belongs to a different protocol',
            )
            for name, sha in previous['artifact_hashes'].items():
                qa.require(qa.sha256_file(out / name) == sha, 'Existing completed output changed: ' + name)
            logger.info('COMPLETE: analysis already finished. Results intact.')
            logger.info('Report: ' + str(out / 'resultado_es.md'))
            return
        logger.info(
            '2/3 — Evaluating R160, flips and combined alerts. Original classification preserved.',
            extra={"flush": True},
        )
        rows, result = evaluate(samples, original)
        logger.info('3/3 — Preparing the report and the same 56 visual examples.', extra={"flush": True})
        pages = render_visuals(out, rows, manifests, folds, visual)
        summary = {
            'experiment_id': cfg['experiment_id'],
            'status': 'COMPLETE_EXPLORATORY_EVALUATION',
            'scientific_decision': 'PENDING',
            'keep_allowed': False,
            'protocol': cfg,
            'alerts': result,
            'original_detector_metrics': original['metrics'],
            'validation': validation,
            'visual_evidence': {'examples': 56, 'pages': pages, 'human_review': 'PENDING'},
            'classification_output': 'UNCHANGED_ORIGINAL_FLIPS_PREDICTION_SET',
            'new_training_runs': 0,
            'new_inference_calls': 0,
            'final_event_source_reads': 0,
            'external_accesses': 0,
            'elapsed_seconds': time.monotonic() - started,
        }
        write_json(out / 'paired_alerts.json', rows)
        write_json(out / 'summary.json', summary)
        (out / 'resultado_es.md').write_text(spanish_report(summary, out))
        artifacts = ['paired_alerts.json', 'summary.json', 'resultado_es.md', *pages]
        write_json(
            complete,
            {
                'status': 'COMPLETE',
                'registration_sha256': validation['registration_sha256'],
                'artifact_hashes': {name: qa.sha256_file(out / name) for name in artifacts},
                'elapsed_seconds': time.monotonic() - started,
                'next_action': 'MIGUEL_REVIEWS_ALERT_BENEFIT_FALSE_ALARMS_AND_VISUALS; NO_AUTOMATIC_CONFIRMATION',
            },
        )
        logger.info('COMPLETE: alert comparison using saved predictions.')
        logger.info('Report: ' + str(out / 'resultado_es.md'))
        logger.info(f'Time: {time.monotonic() - started:.1f} seconds. No training or inference started.')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit('ANALYSIS STOPPED: '+str(exc)) from exc
