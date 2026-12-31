#!/usr/bin/env python3
"""Read-only, paired error diagnosis of the completed orthomosaic seed-17 run.

Never loads a model, changes labels, selects a threshold or accesses a network.
All row-level data and visual evidence are written under ignored outputs/.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as qa

logger = get_logger(__name__)

OUT = ROOT / 'outputs/local_context/yolov8_uav_resampling_error_review'
NAMES = ('no damage', 'minor damage', 'major damage', 'destroyed', 'missed')
SHORT = ('no damage', 'minor', 'major', 'destroyed', 'missed')
STATES = ('severe', 'underclassified', 'missed')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def selected_prediction(record):
    """Exactly the registered confidence/ignore-aware mask matching rule."""
    predictions = sorted(record['predictions'],
                         key=lambda p: (-float(p['confidence']), int(p['class_id'])))
    return next((p for p in predictions if p['confidence'] >= .5
                 and p['mask_iou_ignore'] >= .5), None)


def severity_state(prediction):
    if prediction is None:
        return 'missed'
    return 'severe' if prediction['class_id'] >= 2 else 'underclassified'


def paired_category(control, candidate):
    cs, rs = severity_state(control), severity_state(candidate)
    if cs == 'severe' and rs != 'severe':
        return 'new_failure'
    if cs != 'severe' and rs == 'severe':
        return 'rescued'
    return 'both_flag_severe' if cs == rs == 'severe' else 'persistent_failure'


def summarize(rows):
    severe = [r for r in rows if r['true_class_id'] >= 2]
    transitions = {a: {b: 0 for b in STATES} for a in STATES}
    for r in severe:
        transitions[r['control_state']][r['candidate_state']] += 1
    counts = Counter(r['category'] for r in severe)
    result = {'n': len(rows), 'severe_n': len(severe),
              'new_failures': counts['new_failure'], 'rescued': counts['rescued'],
              'persistent_failures': counts['persistent_failure'],
              'both_flag_severe': counts['both_flag_severe'],
              'dangerous_fn_delta': counts['new_failure'] - counts['rescued'],
              'transitions': transitions}
    for name in ('control', 'candidate'):
        states = Counter(r[f'{name}_state'] for r in severe)
        result[name] = {'severe_detected': states['severe'],
                        'underclassified': states['underclassified'],
                        'missed_severe': states['missed'],
                        'dangerous_fn': states['underclassified'] + states['missed'],
                        'severe_recall': states['severe'] / len(severe) if severe else None,
                        'missed_all': sum(r[f'{name}_class'] == 4 for r in rows),
                        'nonsevere_flagged_severe': sum(r['true_class_id'] < 2 and
                                                      r[f'{name}_class'] in (2, 3) for r in rows)}
    return result


def select_visual_rows(rows):
    """Frozen before viewing: hash order, source x class x transition strata."""
    selected = []
    for fold in sorted({r['fold_id'] for r in rows}):
        for category, quota in [('new_failure', 2), ('rescued', 1),
                                ('persistent_failure', 1), ('both_flag_severe', 1)]:
            for cls in (2, 3):
                pool = sorted((r for r in rows if r['fold_id'] == fold and
                               r['category'] == category and r['true_class_id'] == cls),
                              key=lambda r: r['sample_id'])
                selected.extend(pool[:quota])
    return selected


def contact_sheets(selected, base, base_root):
    from PIL import Image, ImageDraw, ImageFont

    font_path = _platform.arial_font()
    font = ImageFont.truetype(font_path, 16)
    heading = ImageFont.truetype(font_path, 22)
    sheets, image_evidence = [], []
    colors = {
        'new_failure': '#a33125',
        'rescued': '#196751',
        'persistent_failure': '#926a13',
        'both_flag_severe': '#24496c',
    }
    for fold in sorted({r['fold_id'] for r in selected}):
        records = [r for r in selected if r['fold_id'] == fold]
        sheet = Image.new('RGB', (1200, 96 + 386 * ((len(records) + 3) // 4)), '#f5f3ed')
        draw = ImageDraw.Draw(sheet)
        draw.text((18, 14), fold.replace('_', ' '), fill='#16232a', font=heading)
        draw.text(
            (18, 47),
            'Same R160 input | C: ordinary control | R: resampling | annotation is not re-adjudicated',
            fill='#35434b',
            font=font,
        )
        draw.text(
            (18, 69),
            'Deterministic examples by class and transition; not a prevalence sample. Image enlarged '
            'with nearest pixels.',
            fill='#35434b',
            font=font,
        )
        for i, row in enumerate(records):
            meta = base[row['sample_id']]
            path = (base_root / meta['image_path']).resolve()
            qa.require(
                path.is_relative_to(ROOT / 'outputs/local_context/yolov8_uav_phase10/resolution_160'),
                'Image outside approved R160 inputs',
            )
            qa.require(qa.sha256_file(path) == meta['image_file_sha256'], 'Image hash changed')
            im = Image.open(path)
            qa.require(im.mode == 'RGB' and im.size == (160, 160), 'R160 format changed')
            x, y = (i % 4) * 300 + 10, 96 + (i // 4) * 386
            draw.rectangle((x, y, x + 280, y + 377), fill='white')
            draw.text((x + 7, y + 4), row['category'], fill=colors[row['category']], font=font)
            draw.text((x + 7, y + 26), f"Label: {SHORT[row['true_class_id']]}", fill='#16232a', font=font)
            sheet.paste(im.resize((240, 240), Image.Resampling.NEAREST), (x + 20, y + 51))
            for j, (prefix, name) in enumerate([('C', 'control'), ('R', 'candidate')]):
                conf = row[f'{name}_confidence']
                label = f"{prefix}: {SHORT[row[f'{name}_class']]}" + (
                    f' ({conf:.3f})' if conf is not None else ''
                )
                draw.text((x + 7, y + 299 + j * 23), label, fill='#16232a', font=font)
            draw.text((x + 7, y + 347), row['sample_id'][:16], fill='#637078', font=font)
            image_evidence.append(
                {
                    'sample_id': row['sample_id'],
                    'sha256': meta['image_file_sha256'],
                    'fold_id': fold,
                    'category': row['category'],
                    'true_class_id': row['true_class_id'],
                }
            )
        target = OUT / f'{fold}_examples.png'
        sheet.save(target)
        sheets.append(target.relative_to(ROOT).as_posix())
    write_json(
        OUT / 'visual_selection.json',
        {
            'selection_rule': (
                'First sample hashes within fold x true severe class x paired transition. Quota: two new '
                'failures, one rescued, one persistent failure and one stable severe flag per stratum.'
            ),
            'review_limit': (
                'Illustrative, outcome-stratified, not blinded, not an estimate of visual-pattern '
                'prevalence; no label correction.'
            ),
            'count': len(selected),
            'images': image_evidence,
            'sheets': sheets,
        },
    )
    return sheets


def _load_fold_predictions(fold_id, local, expected_hash, manifests, provenance, curves, by_condition):
    """Check the paired prediction files and append their provenance and training curves."""
    for condition in qa.CONDITIONS:
        rid = f'{fold_id}__{condition}__seed17'
        summary = qa.read_json(local / 'runs' / rid / 'fixed_evaluation_summary.json')
        path = Path(summary['prediction_record'])
        qa.require(
            summary['checkpoint_epoch'] == 30 and summary['confidence_threshold'] == 0.5, 'Evaluation changed'
        )
        sha = qa.sha256_file(path)
        qa.require(sha == expected_hash[rid], 'Predictions changed since independent QA')
        samples = qa.load_prediction_records(path)
        qa.require(len(samples) == len(manifests[fold_id]), 'Population mismatch')
        by_condition[condition] = {r['sample_id']: r for r in samples}
        qa.require(len(by_condition[condition]) == len(samples), 'Duplicate sample')
        qa.require(set(by_condition[condition]) == set(manifests[fold_id]), 'Validation IDs mismatch')
        metrics = qa.independently_compute_metrics(samples)
        qa.compare_metrics(metrics, summary['metrics']['pooled']['damage_and_ignore_aware_segmentation'], rid)
        provenance.append({'run_id': rid, 'records': len(samples), 'sha256': sha})
        results_path = Path(summary['training']['results_csv'])
        qa.require(
            qa.sha256_file(results_path) == summary['training']['results_csv_sha256'], 'Training log changed'
        )
        curve = qa.read_csv(results_path)
        qa.require(len(curve) == 30, 'Epoch count changed')
        for entry in curve:
            clean = {k.strip(): float(v) for k, v in entry.items()}
            curves.append({'fold_id': fold_id, 'condition': condition, **clean})


def _log_diagnosis(result):
    """Log the aggregate diagnosis and visual evidence paths."""
    logger.info(
        json.dumps(
            {
                k: result[k]
                for k in (
                    'total',
                    'by_fold',
                    'by_class',
                    'diagnostics',
                    'geometry_descriptive_only',
                    'sampling_audit',
                    'visual_sheets',
                )
            },
            indent=2,
        )
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg=qa.read_json(qa.CONFIG_PATH)
    local=qa.project_path(cfg['local_output_root'])
    prep=qa.read_json(local/'preparation_summary.json')
    original=qa.read_json(qa.REPORT_PATH)
    independent=qa.read_json(qa.VALIDATION_PATH)
    qa.require(independent['status']=='PASS', 'Existing independent QA did not pass')
    qa.require(qa.sha256_file(qa.CONFIG_PATH)==prep['config_sha256'], 'Config changed')
    manifests, split_profile=qa.validate_split(cfg,prep)
    base_path=qa.project_path(cfg['base_r160_manifest'])
    qa.require(qa.sha256_file(base_path)==cfg['expected_base_r160_manifest_sha256'], 'R160 manifest changed')
    base={r['sample_id']:r for r in qa.read_csv(base_path)}
    expected_hash={r['run_id']:r['sha256'] for r in independent['prediction_records']}
    records, provenance, sampling, curves=[],[],[],[]
    for fold in prep['folds']:
        fold_id=fold['fold_id']; by_condition={}
        _load_fold_predictions(fold_id, local, expected_hash, manifests, provenance, curves, by_condition)
        for sid in sorted(by_condition['control']):
            a,b=(by_condition[k][sid] for k in qa.CONDITIONS)
            meta=manifests[fold_id][sid]
            qa.require(
                (a['true_class_id'], a['event'], a['source_file'])
                == (b['true_class_id'], b['event'], b['source_file']),
                'Pair metadata mismatch',
            )
            qa.require(
                a['source_file'] == meta['source_file'] and a['true_class_id'] == int(meta['class_id']),
                'Manifest metadata mismatch',
            )
            qa.require(
                a['imagery_modality'] == 'UAS' and 'laura' not in json.dumps((meta, a, b)).lower(),
                'Unexpected event or modality',
            )
            ap,bp=selected_prediction(a),selected_prediction(b)
            row = {
                'sample_id': sid,
                'fold_id': fold_id,
                'source_file': a['source_file'],
                'event': a['event'],
                'true_class_id': a['true_class_id'],
                'category': paired_category(ap, bp) if a['true_class_id'] >= 2 else 'nonsevere',
                'polygon_area_fraction': float(meta['polygon_area_fraction']),
                'alpha_invalid_fraction': float(meta['native_polygon_alpha_invalid_fraction']),
                'source_crop_width': int(meta['source_crop_width']),
                'source_crop_height': int(meta['source_crop_height']),
            }
            for name,rec,pred in [('control',a,ap),('candidate',b,bp)]:
                row[f'{name}_class']=int(pred['class_id']) if pred else 4
                row[f'{name}_state']=severity_state(pred)
                row[f'{name}_confidence']=float(pred['confidence']) if pred else None
                row[f'{name}_mask_iou']=float(pred['mask_iou_ignore']) if pred else None
                severe_matches=[p for p in rec['predictions'] if p['class_id']>=2 and p['mask_iou_ignore']>=.5]
                row[f'{name}_max_severe_confidence']=max((p['confidence'] for p in severe_matches),default=None)
            records.append(row)
        schedule=fold['candidate_realized_30_epoch_schedule'];n=fold['train_rows']
        sampling.append(
            {
                'fold_id': fold_id,
                'train_n': n,
                'unique_per_epoch_mean': schedule['unique_samples_per_epoch_mean'],
                'unique_fraction_mean': schedule['unique_samples_per_epoch_mean'] / n,
                'ordinary_severe_exposure': sum(fold['train_class_counts'][k] for k in ('major damage', 'destroyed'))
                / n,
                'candidate_severe_exposure': sum(
                    schedule['class_proportions'][k] for k in ('major damage', 'destroyed')
                ),
                'train_class_counts': fold['train_class_counts'],
                'candidate_class_counts': schedule['class_counts'],
            }
        )
    qa.require(len(records)==len({r['sample_id'] for r in records})==3242,'OOF population mismatch')
    total=summarize(records)
    for c in ('control','candidate'):
        original_name='control' if c=='control' else 'class_only_resampling'
        qa.require(
            total[c]['dangerous_fn'] == original[original_name]['dangerous_false_negative_count'],
            'FN reconstruction failed',
        )
    by_fold={f:summarize([r for r in records if r['fold_id']==f]) for f in sorted({r['fold_id'] for r in records})}
    new=[r for r in records if r['category']=='new_failure']
    matched_new=[r for r in new if r['candidate_class']!=4]
    diagnostic = {
        'new_failures_matched_but_underclassified': len(matched_new),
        'new_failures_missed': len(new) - len(matched_new),
        'new_failures_underclassified_confidence_ge_0_7': sum(r['candidate_confidence'] >= 0.7 for r in matched_new),
        'new_failures_underclassified_with_severe_alternative_ge_0_5': sum(
            (r['candidate_max_severe_confidence'] or 0) >= 0.5 for r in matched_new
        ),
        'new_failures_alpha_invalid_nonzero': sum(r['alpha_invalid_fraction'] > 0 for r in new),
    }
    geometry={cat:{'n':len(rr),'median_polygon_area_fraction':statistics.median(r['polygon_area_fraction'] for r in rr),
                  'alpha_invalid_nonzero':sum(r['alpha_invalid_fraction']>0 for r in rr)}
              for cat in ('new_failure','rescued','persistent_failure','both_flag_severe')
              if (rr:=[r for r in records if r['category']==cat])}
    by_class={NAMES[c]:summarize([r for r in records if r['true_class_id']==c]) for c in (2,3)}
    by_event={e:summarize([r for r in records if r['event']==e]) for e in sorted({r['event'] for r in records})}
    selected=select_visual_rows(records)
    write_json(OUT/'paired_records.json',records)
    write_json(OUT/'training_curves.json',curves)
    sheets=contact_sheets(selected,base,base_path.parent)
    result = {
        'review_id': 'Y8-UAV-ORTHO-RESAMPLE-S17-ERROR-REVIEW-v1',
        'status': 'QUANTITATIVE_COMPLETE_VISUAL_REVIEW_PENDING',
        'comparison': {
            'seed': 17,
            'checkpoint_epoch': 30,
            'confidence_threshold': 0.5,
            'mask_iou': 0.5,
            'new_inference': False,
        },
        'total': total,
        'by_fold': by_fold,
        'by_class': by_class,
        'by_event': by_event,
        'diagnostics': diagnostic,
        'geometry_descriptive_only': geometry,
        'sampling_audit': sampling,
        'sampling_limit': (
            'Saved deterministic schedule audit; not an observed per-batch training trace. Per-epoch '
            'unique counts do not establish poor cumulative coverage or causal memorization.'
        ),
        'leakage': split_profile,
        'models_loaded': 0,
        'epochs_started': 0,
        'external_accesses': 0,
        'final_event_source_reads': 0,
        'methodology_conflict': original['methodology_wording_conflict'],
        'visual_sheets': sheets,
        'provenance': provenance,
        'source_hashes': {
            p.relative_to(ROOT).as_posix(): qa.sha256_file(p)
            for p in (
                qa.CONFIG_PATH,
                qa.REPORT_PATH,
                qa.VALIDATION_PATH,
                base_path,
                local / 'preparation_summary.json',
            )
        },
        'decision_unchanged': original['decision'],
        'next_action': (
            'Miguel reviews diagnosis and resolves metric wording before authorizing any new experiment.'
        ),
    }
    write_json(OUT/'diagnosis.json',result)
    _log_diagnosis(result)


if __name__=='__main__':
    main()
