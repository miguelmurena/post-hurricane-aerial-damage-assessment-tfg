#!/usr/bin/env python3
"""Diagnose frozen R160/flips caches; never load a model or select a threshold.

Run locally with: .venv/bin/python -m uavdamage.reporting.analyze_yolov8_uav_orthomosaic_flips_errors
All row-level records and images stay under ignored outputs/local_context/.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as qa
from uavdamage.reporting.analyze_yolov8_uav_resampling_errors import (
    paired_category, selected_prediction, severity_state, summarize,
)

logger = get_logger(__name__)

RUN = ROOT / 'outputs/local_context/yolov8_uav_orthomosaic_flips_seed17'
OUT = ROOT / 'outputs/local_context/yolov8_uav_orthomosaic_flips_error_review'
NAMES = ('no damage', 'minor', 'major', 'destroyed', 'missed')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def diagnose(record):
    """Partition saved-proposal availability, not the cause of training changes.

    'confidence_only' means a geometry-qualified proposal is available but all
    such proposals fail confidence. Other poorly localized proposals can still
    be confident; that separate flag must not be mistaken for a joint match.
    """
    ps = sorted(record['predictions'], key=lambda p: (-p['confidence'], p['class_id']))
    match = selected_prediction(record)
    geometric = [p for p in ps if p['mask_iou_ignore'] >= .5]
    confident = [p for p in ps if p['confidence'] >= .5]
    if match is not None:
        reason = 'matched'
    elif not ps:
        reason = 'no_cached_proposal'
    elif geometric:
        reason = 'confidence_only'
    elif confident:
        reason = 'geometry_only'
    else:
        reason = 'confidence_and_geometry'
    return {
        'reason': reason, 'selected': match,
        'best_geometric': geometric[0] if geometric else None,
        'displayed': match or (geometric[0] if geometric else (ps[0] if ps else None)),
        'confident_but_poor_geometry': any(p['mask_iou_ignore'] < .5 for p in confident),
        'has_geometric_severe_proposal': any(p['class_id'] >= 2 for p in geometric),
        'cached_proposals': len(ps),
    }


def miss_transition(control, candidate):
    a, b = control['reason'] == 'matched', candidate['reason'] == 'matched'
    return ('both_matched' if b else 'newly_missed') if a else (
        'recovered_match' if b else 'persistently_missed')


def confidence_profile(rows):
    proposals = [r['candidate_diagnostic']['best_geometric'] for r in rows
                 if r['candidate_diagnostic']['reason'] == 'confidence_only']
    return {
        'n': len(proposals),
        'confidence_min_median_max': [min(p['confidence'] for p in proposals),
            statistics.median(p['confidence'] for p in proposals),
            max(p['confidence'] for p in proposals)] if proposals else None,
        'best_geometric_class_counts': dict(sorted(Counter(NAMES[p['class_id']] for p in proposals).items())),
        'confident_poor_geometry_also_present': sum(
            r['candidate_diagnostic']['reason'] == 'confidence_only' and
            r['candidate_diagnostic']['confident_but_poor_geometry'] for r in rows),
    }


def aggregate(rows):
    new = [r for r in rows if r['miss_transition'] == 'newly_missed']
    missed = [r for r in rows if r['candidate_class'] == 4]
    return {
        'paired': summarize(rows),
        'miss_transitions': dict(sorted(Counter(r['miss_transition'] for r in rows).items())),
        'control_miss_reasons': dict(
            sorted(Counter(r['control_diagnostic']['reason'] for r in rows if r['control_class'] == 4).items())
        ),
        'candidate_miss_reasons': dict(
            sorted(Counter(r['candidate_diagnostic']['reason'] for r in missed).items())
        ),
        'newly_missed_reasons': dict(sorted(Counter(r['candidate_diagnostic']['reason'] for r in new).items())),
        'newly_missed_confidence_profile': confidence_profile(new),
        'all_missed_confidence_profile': confidence_profile(missed),
        'newly_missed_alpha_invalid_nonzero': sum(r['alpha_invalid_fraction'] > 0 for r in new),
    }


def select_visual_rows(rows):
    """Fixed before viewing: all new severe misses, recovered controls, Kennedy."""
    selected = [r for r in rows if r['true_class_id'] >= 2 and r['miss_transition'] == 'newly_missed']
    for fold in sorted({r['fold_id'] for r in rows}):
        pool = sorted((r for r in rows if r['fold_id'] == fold and
                       r['true_class_id'] >= 2 and r['miss_transition'] == 'recovered_match'),
                      key=lambda r: r['sample_id'])
        selected.extend(pool[:1])
    for cls in (0, 1):
        pool = sorted((r for r in rows if r['fold_id'] == 'fold_01_kennedy_green' and
                       r['true_class_id'] == cls and r['miss_transition'] == 'newly_missed'),
                      key=lambda r: r['sample_id'])
        selected.extend(pool[:4])
    return sorted(selected, key=lambda r: (r['fold_id'], r['miss_transition'], r['true_class_id'], r['sample_id']))


def render(selected, manifests, folds):
    from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

    font_path = _platform.arial_font()
    font = ImageFont.truetype(font_path, 16)
    title = ImageFont.truetype(font_path, 21)
    sheets, evidence = [], []
    for fid in sorted({r['fold_id'] for r in selected}):
        records = [r for r in selected if r['fold_id'] == fid]
        fold = folds[fid]
        target_hashes = {r['sample_id']: r['mask_sha256'] for r in fold['evaluation_target_summary']['records']}
        for page, start in enumerate(range(0, len(records), 8), 1):
            batch = records[start : start + 8]
            sheet = Image.new('RGB', (1120, 100 + 374 * ((len(batch) + 1) // 2)), '#f4f3ed')
            draw = ImageDraw.Draw(sheet)
            draw.text((15, 8), f'{fid} | page {page}', font=title, fill='#15232f')
            draw.text(
                (15, 38),
                'CYAN: original target contour | ORANGE: saved prediction BOX (not predicted mask)',
                font=font,
                fill='#15232f',
            )
            draw.text(
                (15, 61),
                'Valid match: confidence >= 0.50 AND mask IoU >= 0.50. R160 inputs enlarged with nearest pixels.',
                font=font,
                fill='#15232f',
            )
            for idx, row in enumerate(batch):
                sid = row['sample_id']
                meta = manifests[fid][sid]
                base = qa.project_path(fold['fold_root'])
                image_path = (base / meta['image_path']).resolve()
                qa.require(
                    image_path.is_relative_to(ROOT / 'outputs/local_context/yolov8_uav_phase10/resolution_160'),
                    'Unapproved image root',
                )
                qa.require(qa.sha256_file(image_path) == meta['image_file_sha256'], 'Image changed')
                target_path = base / 'evaluation_targets' / f'{sid}.png'
                qa.require(qa.sha256_file(target_path) == target_hashes[sid], 'Target changed')
                im = Image.open(image_path).convert('RGB')
                target = Image.open(target_path).convert('L').point(lambda p: 255 if p else 0)
                qa.require(im.size == target.size == (160, 160), 'Wrong image dimensions')
                outline = ImageChops.subtract(target, target.filter(ImageFilter.MinFilter(3)))
                annotated = im.copy()
                annotated.paste((0, 255, 255), mask=outline)
                x, y = 10 + (idx % 2) * 560, 100 + (idx // 2) * 374
                draw.text(
                    (x, y), f"{sid[:12]} | label: {NAMES[row['true_class_id']]}", font=font, fill='#15232f'
                )
                draw.text(
                    (x, y + 22),
                    row['miss_transition'] + ' | ' + row['candidate_diagnostic']['reason'],
                    font=font,
                    fill='#7c301f',
                )
                for j, name in enumerate(('control', 'candidate')):
                    diag = row[f'{name}_diagnostic']
                    pred = diag['displayed']
                    view = annotated.resize((256, 256), Image.Resampling.NEAREST)
                    if pred:
                        box = [max(0, min(255, v * 1.6)) for v in pred['box_xyxy']]
                        ImageDraw.Draw(view).rectangle(box, outline='#ff9600', width=2)
                    px = x + j * 278
                    sheet.paste(view, (px, y + 68))
                    status = 'matched' if diag['selected'] else 'MISSED'
                    draw.text(
                        (px, y + 46),
                        f"{'R160' if j == 0 else 'R160 + flips'}: {status}",
                        font=font,
                        fill='#15232f',
                    )
                    label = NAMES[pred['class_id']] if pred else 'no cached proposal'
                    draw.text((px, y + 327), 'Shown: ' + label, font=font, fill='#15232f')
                    if pred:
                        draw.text(
                            (px, y + 349),
                            f"conf {pred['confidence']:.3f} | mask IoU {pred['mask_iou_ignore']:.3f}",
                            font=font,
                            fill='#15232f',
                        )
                evidence.append(
                    {
                        'sample_id': sid,
                        'fold_id': fid,
                        'image_sha256': meta['image_file_sha256'],
                        'target_sha256': target_hashes[sid],
                        'transition': row['miss_transition'],
                    }
                )
            filename = f'{fid}_page{page:02d}.png'
            sheet.save(OUT / filename)
            sheets.append(filename)
    write_json(
        OUT / 'visual_selection.json',
        {
            'rule': (
                'All newly missed severe buildings; first hash of recovered severe matches per fold '
                'where available; first four newly missed hashes of each nonsevere class in Kennedy. '
                'Outcome-stratified, not a prevalence sample.'
            ),
            'display_rule': (
                'Operational selected prediction if matched, otherwise highest-confidence geometric '
                'match if present, otherwise highest-confidence cached proposal. Ties use ascending '
                'class ID.'
            ),
            'limits': (
                'Original annotations unchanged. Predicted masks are not cached; boxes are NOT mask '
                'overlays. Confidence is not a calibrated probability. No blinded label adjudication.'
            ),
            'count': len(selected),
            'records': evidence,
            'sheets': sheets,
            'assistant_visual_review': 'PENDING',
        },
    )
    return sheets


def main():
    cfg = qa.read_json(ROOT / 'configs/yolov8_uav_orthomosaic_flips_seed17.json')
    registered = qa.read_json(RUN / 'runtime_registration.json')['source_hashes']
    for path, sha in registered.items():
        qa.require(qa.sha256_file(ROOT / path) == sha, 'Frozen source changed: ' + path)
    previous = qa.read_json(RUN / 'postrun_review.json')
    for name, sha in previous['original_result_hashes'].items():
        qa.require(qa.sha256_file(RUN / name) == sha, 'Original result changed: ' + name)
    ref_cfg = qa.read_json(ROOT / cfg['reference_config'])
    prep = qa.read_json(ROOT / cfg['reference_preparation'])
    manifests, split_profile = qa.validate_split(ref_cfg, prep)
    original = qa.read_json(RUN / 'summary.json')
    hashes = {(r['fold'], r['condition']): r['prediction_sha256'] for r in original['provenance']}
    records, provenance = [], []
    folds = {f['fold_id']: f for f in prep['folds']}
    for fid, fold in folds.items():
        by_condition = {}
        for name, folder, condition in [
            ('control', ROOT / ref_cfg['local_output_root'], 'control'),
            ('candidate', RUN, 'flips_hv'),
        ]:
            path = folder / 'runs' / f'{fid}__{condition}__seed17' / 'predictions/epoch30_fixed.jsonl.gz'
            sha = qa.sha256_file(path)
            summary_condition = 'control' if name == 'control' else 'flips'
            qa.require(sha == hashes[(fid, summary_condition)], 'Frozen cache changed')
            samples = qa.load_prediction_records(path)
            by_condition[name] = {r['sample_id']: r for r in samples}
            qa.require(
                len(samples) == len(by_condition[name]) and set(by_condition[name]) == set(manifests[fid]),
                'OOF IDs differ',
            )
            provenance.append({'fold_id': fid, 'condition': condition, 'prediction_sha256': sha})
        for sid in sorted(manifests[fid]):
            meta = manifests[fid][sid]
            row = {
                'sample_id': sid,
                'fold_id': fid,
                'source_file': meta['source_file'],
                'event': meta['event'],
                'true_class_id': int(meta['class_id']),
                'alpha_invalid_fraction': float(meta['native_polygon_alpha_invalid_fraction']),
            }
            for name in ('control', 'candidate'):
                rec = by_condition[name][sid]
                qa.require(
                    (rec['true_class_id'], rec['event'], rec['source_file'])
                    == (row['true_class_id'], row['event'], row['source_file']),
                    'Pair metadata changed',
                )
                qa.require(
                    rec['imagery_modality'] == 'UAS' and 'laura' not in json.dumps(rec).lower(),
                    'Unapproved population',
                )
                d = diagnose(rec)
                pred = d['selected']
                row[f'{name}_diagnostic'] = d
                row[f'{name}_class'] = pred['class_id'] if pred else 4
                row[f'{name}_state'] = severity_state(pred)
            a, b = row['control_diagnostic'], row['candidate_diagnostic']
            row['miss_transition'] = miss_transition(a, b)
            row['category'] = (
                paired_category(a['selected'], b['selected']) if row['true_class_id'] >= 2 else 'nonsevere'
            )
            records.append(row)
    qa.require(len(records) == len({r['sample_id'] for r in records}) == 3242, 'OOF total mismatch')
    total = aggregate(records)
    for name, condition in [('control', 'control'), ('candidate', 'flips')]:
        metrics = original['metrics'][condition]['pooled']['damage_and_ignore_aware_segmentation']
        qa.require(total['paired'][name]['missed_all'] == metrics['missed_targets'], 'Miss count changed')
    severe = [r for r in records if r['true_class_id'] >= 2]
    qa.require(
        len(severe) == 757
        and total['paired']['control']['dangerous_fn'] == 272
        and total['paired']['candidate']['dangerous_fn'] == 274,
        'Severe count changed',
    )
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'paired_records.json', records)
    sheets = render(select_visual_rows(records), manifests, folds)
    result = {
        'review_id': 'Y8-UAV-ORTHO-FLIPS-S17-ERROR-REVIEW-v1',
        'date': '2026-09-14',
        'status': 'NUMERIC_REVIEW_COMPLETE_VISUAL_REVIEW_PENDING',
        'thresholds_unchanged': {'confidence': 0.5, 'mask_iou_ignore': 0.5, 'epoch': 30},
        'cache_limits': (
            'Post-native-NMS (0.70), confidence floor 0.001, cap 300; no cached proposal does not prove '
            'no network proposal. No saved mask pixels or calibrated class probabilities.'
        ),
        'interpretation': (
            'Counts describe which frozen matching criteria reject cached proposals. No threshold sweep, '
            'optimization, label change or causal claim.'
        ),
        'registered_hashes_verified': len(registered),
        'original_results_preserved': previous['original_result_hashes'],
        'split_isolation': split_profile,
        'provenance': provenance,
        'all': total,
        'severe': aggregate(severe),
        'by_fold': {
            fid: {
                'all': aggregate([r for r in records if r['fold_id'] == fid]),
                'severe': aggregate([r for r in severe if r['fold_id'] == fid]),
            }
            for fid in folds
        },
        'by_class': {NAMES[c]: aggregate([r for r in records if r['true_class_id'] == c]) for c in range(4)},
        'sheets': sheets,
        'new_models_loaded': 0,
        'new_training': 0,
        'new_inference': 0,
        'final_event_source_reads': 0,
        'external_accesses': 0,
        'scientific_decision': 'PENDING',
        'registered_screen': 'FAIL_REGISTERED_CRITERIA',
    }
    write_json(OUT / 'summary.json', result)
    logger.info(json.dumps({'all': total, 'severe': result['severe'], 'sheets': sheets}, indent=2))


if __name__ == '__main__':
    main()
