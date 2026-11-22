"""One authorized fixed-rule evaluation using saved five-source predictions."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import fcntl
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/uav_hybrid_selective_margin_seed17.json'
STATE = ROOT / 'outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json'
OUT = ROOT / 'outputs/local_context/uav_hybrid_selective_margin_seed17'
EXPERIMENT = 'UAV-HYBRID-SELECTIVE-MARGIN020-R160-S17'
NAMESPACE = 'hybrid_selective_margin_seed17'
NAMES = ['no damage', 'minor damage', 'major damage', 'destroyed']
SOURCE_FILES = ['configs/uav_hybrid_selective_margin_seed17.json', 'scripts/uav_hybrid_selective_margin.py',
                'tests/test_uav_hybrid_selective_margin.py', 'docs/preprocessing/uav_hybrid_selective_margin_seed17.md']


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fuse_proposals(yolo, mobile):
    """Only prediction class/identity/score enter decisions; no target matching."""
    require(len(yolo) == len(mobile), 'Unpaired proposal counts')
    indexes = [p['proposal_index'] for p in mobile]
    require(set(indexes) == set(range(len(yolo))) and len(set(indexes)) == len(indexes), 'Unpaired proposal identities')
    result = []
    for prediction in mobile:
        index = prediction['proposal_index']; original = yolo[index]
        require(original['confidence'] == prediction['confidence'], 'Unpaired localization confidence')
        a, b = original['class_id'], prediction['class_id']
        require(a in range(4) and b in range(4), 'Invalid damage class')
        probabilities = prediction.get('probabilities')
        require(isinstance(probabilities, list) and len(probabilities) == 4 and
                all(isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p) and 0 <= p <= 1
                    for p in probabilities) and math.isclose(sum(probabilities), 1, abs_tol=1e-6),
                'Invalid MobileNet probability distribution')
        require(b == max(range(4), key=lambda i: probabilities[i]), 'MobileNet class does not match probabilities')
        margin = Decimal(str(probabilities[1])) - Decimal(str(probabilities[a])) if b == 1 and a >= 2 else None
        override = margin is not None and margin <= Decimal('0.20')
        fused = deepcopy(prediction)
        # A discrete override is not a calibrated four-class probability.
        if 'probabilities' in fused:
            fused['upstream_mobilenet_probabilities'] = fused.pop('probabilities')
        if 'classifier_probability' in fused:
            fused['upstream_mobilenet_probability'] = fused.pop('classifier_probability')
        fused.update(class_id=a if override else b, label=NAMES[a if override else b],
                     yolo_class_id=a, mobilenet_class_id=b, overridden_by_yolo=override,
                     mobile_minor_minus_yolo_class_probability=float(margin) if margin is not None else None)
        result.append(fused)
    return result


def fuse_records(yolo, mobile):
    require(len({r['sample_id'] for r in yolo}) == len(yolo), 'Duplicate YOLO building')
    require(len({r['sample_id'] for r in mobile}) == len(mobile), 'Duplicate MobileNet building')
    originals = {r['sample_id']: r for r in yolo}
    require(set(originals) == {r['sample_id'] for r in mobile}, 'Unpaired building population')
    result = []
    for row in mobile:
        source = originals[row['sample_id']]
        require(all(row[k] == source[k] for k in ['true_class_id', 'source_file', 'event', 'imagery_modality']),
                'Unpaired evaluation metadata')
        eligible_scores = [p['confidence'] for p in row['predictions'] if p['confidence'] >= .5]
        require(len(set(eligible_scores)) == len(eligible_scores), 'Tied localization scores require review')
        for prediction in row['predictions']:
            original = source['predictions'][prediction['proposal_index']]
            require(all(original[k] == prediction[k] for k in ['mask_iou_ignore', 'mask_iou_raw',
                    'background_iou_ignore', 'dice_ignore']), 'Unpaired proposal geometry')
        fused = deepcopy(row)
        fused['predictions'] = fuse_proposals(source['predictions'], row['predictions'])
        result.append(fused)
    return result


def verify_pins(pins):
    for filename, expected in pins.items():
        path = (ROOT / filename).resolve()
        require(path.is_relative_to(ROOT) and 'Laura' not in filename, 'Input outside local development scope')
        require(sha256(path) == expected, 'Changed pinned artifact: ' + filename)


def verify_outputs():
    receipt = read(OUT / 'complete.json')
    require(receipt['config_sha256'] == sha256(CONFIG), 'Completed config changed')
    verify_pins(read(OUT / 'registration.json')['sources'])
    verify_pins(read(CONFIG)['input_pins'])
    for filename, expected in receipt['artifacts'].items():
        require(sha256(OUT / filename) == expected, 'Completed output changed: ' + filename)
    return OUT / 'resultado_es.md'


def visuals(c, folds, targets, systems, baseline):
    from PIL import Image, ImageDraw
    lookup = {name: {r['sample_id']: r for r in rows} for name, rows in systems.items()}
    count = 0
    for fold in folds:
        fid = fold['info']['fold_id']
        ids = baseline.read_json(baseline.OUT / 'folds' / fid / 'registration.json')['representatives']
        rows = {r['sample_id']: r for r in fold['val']}
        sheet = Image.new('RGB', (800, 210 * len(ids) + 30), 'white'); draw = ImageDraw.Draw(sheet)
        draw.text((5, 5), 'Classes: 0 no damage; 1 minor; 2 major; 3 destroyed. Identical masks, changed labels.', fill='black')
        for k, sid in enumerate(ids):
            row = rows[sid]
            raw = baseline.ft.hybrid.read_instances(baseline.ft.cache_root(c, fold) / 'segmentation', sid)
            _, target, _ = baseline.ft.hybrid.common.load_supervision(row, fold['manifest'], targets[sid])
            panels = []
            for name in systems:
                labels_by_index = {i if name == 'yolov8n' else p['proposal_index']: p['class_id']
                                   for i, p in enumerate(lookup[name][sid]['predictions'])}
                predicted = [{**p, 'class_id': labels_by_index[i]} for i, p in enumerate(raw)]
                path = OUT / 'visuals' / fid / f'{sid}_{name}.png'
                baseline.ft.hybrid.common.save_visual(row, fold['manifest'], target, predicted, path)
                with Image.open(path) as panel:
                    panels.append(panel.copy())
            y = 30 + k * 210
            draw.text((5, y), f'{sid[:12]} | true class {row["class_id"]}', fill='black')
            labels = ['RGB', 'Ground truth', 'YOLO', 'MobileNet', 'Selective margin 0.20']
            for i, label in enumerate(labels):
                draw.text((i * 160 + 3, y + 17), label, fill='black')
                if i < 2:
                    panel = panels[0].crop((i * 160, 40, (i + 1) * 160, 200))
                else:
                    panel = panels[i - 2].crop((320, 40, 480, 200))
                sheet.paste(panel, (i * 160, y + 40))
            count += 1
        sheet.save(OUT / 'visuals' / f'{fid}_paired.png')
    return count


def evaluate():
    require(subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
            == 'miguel/uav-preprocessing', 'Unexpected branch; do not switch')
    spec = read(CONFIG)
    require(spec['experiment_id'] == EXPERIMENT and spec['rule'] == 'mobilenet_minor_yolo_severe_margin_le_020' and
            spec['probability_margin'] == 0.20 and spec['eligible_mobilenet_class'] == 1, 'Changed rule')
    require(spec['authorization']['assistant_cached_evaluation'] is True and
            all(spec['authorization'][k] is False for k in ['training', 'inference', 'final_event', 'external_services']), 'Scope changed')
    require(ROOT / spec['local_output_root'] == OUT, 'Independent local output required')
    verify_pins(spec['input_pins'])
    if (OUT / 'complete.json').exists():
        return verify_outputs()
    require(not (OUT / 'launch.json').exists(), 'Partial execution preserved; no automatic retry')
    state = read(STATE); gate = state[NAMESPACE]
    require(state['current_candidate']['candidate_id'] == EXPERIMENT and gate['status'] == 'PREPARED_NOT_STARTED'
            and gate['cached_evaluation_available'] and gate['config_sha256'] == sha256(CONFIG), 'Cached authorization unavailable')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'execution.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (OUT / 'launch.json').exists(), 'Concurrent/partial execution')
        write(OUT / 'registration.json', {'sources': {name: sha256(ROOT / name) for name in SOURCE_FILES}, 'input_pins': spec['input_pins']})
        started = time.perf_counter()
        write(OUT / 'launch.json', {'launched_on': datetime.now(ZoneInfo('Europe/Madrid')).isoformat(),
                                  'authorization_evidence': 'vale, prueba eso', 'config_sha256': sha256(CONFIG),
                                  'training': False, 'inference': False, 'cached_evaluation_only': True})
        gate.update(status='RUNNING_CACHED', cached_evaluation_available=False)
        state['status'] = 'HYBRID_SELECTIVE_MARGIN_RUNNING_CACHED'
        state['current_candidate']['status'] = state['current_review_gate']['status'] = 'RUNNING_CACHED'
        write(STATE, state)
        from scripts import uav_hybrid_five_orthomosaics as baseline
        from scripts.run_uav_hybrid_single import offline_execution
        with offline_execution(), baseline.no_model_execution():
            print('Verifying saved five-source inputs; models cannot run.', flush=True)
            c = baseline.load_config(); folds, targets, registration = baseline.registration_check(c)
            yolo, mobile = [], []
            for fold in folds:
                fid = fold['info']['fold_id']
                yolo.extend(read(baseline.OUT / 'folds' / fid / 'reference_predictions.json'))
                current, _ = baseline.verify_result(c, 'mobilenet', fold, targets); mobile.extend(current)
            require(len(yolo) == len(mobile) == 3242, 'Incomplete whole-set population')
            previous = read(ROOT / spec['baseline_comparison'])
            systems = {'yolov8n': yolo, 'mobilenet': mobile}
            summaries = {name: baseline.ft.hybrid.common.grouped_metrics(rows, c) for name, rows in systems.items()}
            for name in systems:
                for key in ['pooled', 'source_file', 'event', 'imagery_modality', 'equal_source_macro_f1']:
                    require(summaries[name][key] == previous['models'][name][key], 'Baseline changed: ' + name + '/' + key)
            print('Baselines reproduced; applying one prediction-only rule.', flush=True)
            systems['selective_margin'] = fuse_records(yolo, mobile)
            summaries['selective_margin'] = baseline.ft.hybrid.common.grouped_metrics(systems['selective_margin'], c)
            candidate = summaries['selective_margin']['pooled']
            geometry = ['building_coverage', 'missed_building_rate', 'matched_targets', 'missed_targets',
                        'unmatched_predictions', 'ignore_aware_mean_iou', 'ignore_aware_foreground_mean_iou', 'ignore_aware_dice']
            require(all(candidate[k] == summaries['yolov8n']['pooled'][k] for k in geometry), 'Unexpected geometry change')
            overrides = sum(p['overridden_by_yolo'] for r in systems['selective_margin'] for p in r['predictions'])
            eligible_overrides = sum(p['overridden_by_yolo'] and p['confidence'] >= .5 for r in systems['selective_margin'] for p in r['predictions'])
            success = {
                'macro_f1_exceeds_both': candidate['macro_f1'] > max(summaries[n]['pooled']['macro_f1'] for n in ['yolov8n', 'mobilenet']),
                'severe_recall_exceeds_both': candidate['combined_major_destroyed_recall'] > max(summaries[n]['pooled']['combined_major_destroyed_recall'] for n in ['yolov8n', 'mobilenet'])}
            success['both_objectives_met'] = all(success.values())
            panels = visuals(c, folds, targets, systems, baseline)
            guards = baseline.ft.hybrid.common.safeguards(summaries['yolov8n'], summaries['selective_margin'], c)
            deltas = {}
            for name in ['yolov8n', 'mobilenet']:
                a = summaries[name]['pooled']
                deltas[name] = {key: candidate[key] - a[key] for key in ['macro_f1', 'weighted_f1', 'balanced_accuracy',
                    'combined_major_destroyed_recall', 'severe_false_negatives', 'severe_false_positive_alerts_total']}
            audit = baseline.audit_coverage(c, folds)
            audit.update(source_pins_verified=len(registration['sources']), input_pins_verified=len(registration['input_reference_pins']),
                         saved_proposals=sum(len(r['predictions']) for r in yolo), overridden_proposals=overrides,
                         eligible_overridden_proposals=eligible_overrides, identical_proposal_geometry=True,
                         ground_truth_in_fusion=False, representative_buildings=panels, model_forwards=0,
                         scientific_trainings=0, final_event_asset_reads=0)
            write(OUT / 'predictions.json', systems['selective_margin'])
            write(OUT / 'comparison.json', {'experiment_id': EXPERIMENT, 'models': summaries, 'audit': audit,
                'guardrails_vs_yolo': guards, 'deltas': deltas, 'success': success, 'scientific_decision': 'PENDING',
                'classification_probability_calibration': {'status': 'NOT_APPLICABLE', 'reason': 'Fixed class override has no four-class probability distribution.'},
                'claim_boundary': spec['claim_boundary']})
            lines = ['# Combinación selectiva YOLO + MobileNet, margen 0,20', '', 'Cinco ortomosaicos, 3.242 edificios, mismas predicciones 4+1/semilla17/época30.',
                     'Solo corregir daño leve de MobileNet con grave/destruido de YOLO si p(leve) − p(clase de YOLO) ≤ 0,20.', '',
                     '| Sistema | Macro F1 global | Recall grave | Graves no reconocidos | Falsas alertas graves |',
                     '|---|---:|---:|---:|---:|']
            for name, summary in summaries.items():
                p = summary['pooled'];lines.append(f'| {name} | {p["macro_f1"]:.4f} | {p["combined_major_destroyed_recall"]:.4f} | {p["severe_false_negatives"]} | {p["severe_false_positive_alerts_total"]} |')
            lines += ['', f'Objetivo de superar ambos modelos en macro F1 y recall grave: {success["both_objectives_met"]}.', 'Mismo recall con correspondencia de máscara; no se sustituye por una alerta binaria por recorte.',
                      'Omisiones y detecciones extra incluidas. Máscaras, cobertura y umbrales idénticos.',
                      'Decisión PENDING: prueba exploratoria sobre fuentes de desarrollo conocidas y una semilla.',
                      'Margen 0,20 congelado antes de evaluar; ningún otro margen calculado. Laura aislado.',
                      'No se entrena ni ejecuta ningún modelo. Métricas completas por clase/fuente/evento/modalidad en comparison.json.']
            (OUT / 'resultado_es.md').write_text('\n'.join(lines) + '\n')
        verify_pins(spec['input_pins'])
        artifacts = {str(p.relative_to(OUT)): sha256(p) for p in sorted(OUT.rglob('*'))
                     if p.is_file() and p.name not in ['execution.lock', 'complete.json']}
        write(OUT / 'complete.json', {'config_sha256': sha256(CONFIG), 'artifacts': artifacts,
                                    'seconds': time.perf_counter() - started, 'scientific_decision': 'PENDING'})
        gate.update(status='COMPLETED_REVIEW_PENDING', cached_evaluation_available=False, report=str(OUT / 'resultado_es.md'))
        state['status'] = 'HYBRID_SELECTIVE_MARGIN_COMPLETED_REVIEW_PENDING'
        state['current_candidate']['status'] = state['current_review_gate']['status'] = 'COMPLETED_REVIEW_PENDING'
        write(STATE, state)
        return verify_outputs()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['evaluate', 'verify'])
    action = parser.parse_args().action
    try:
        path = evaluate() if action == 'evaluate' else verify_outputs()
        print(f'COMPLETADO: combinación selectiva 0,20, cinco ortomosaicos,3.242 edificios. Informe: {path}')
    except BaseException:
        if action == 'evaluate' and (OUT / 'launch.json').exists() and not (OUT / 'complete.json').exists():
            state = read(STATE)
            state[NAMESPACE].update(status='PARTIAL_REQUIRES_REVIEW', cached_evaluation_available=False)
            state['status'] = 'HYBRID_SELECTIVE_MARGIN_PARTIAL_REQUIRES_REVIEW'
            state['current_candidate']['status'] = state['current_review_gate']['status'] = 'PARTIAL_REQUIRES_REVIEW'
            write(STATE, state)
        raise
