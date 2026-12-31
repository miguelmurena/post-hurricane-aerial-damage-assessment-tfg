#!/usr/bin/env python3
"""Cached severe crop ranking at equal review budgets. No model imports or inference."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time
from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as qa

logger = get_logger(__name__)

CONFIG=ROOT/'configs/yolov8_uav_matched_workload_seed17_29.json'
OUT=ROOT/'outputs/local_context/yolov8_uav_matched_workload_seed17_29'
NAMES={'r160_17':'R160 · semilla 17','flips_17':'Flips · semilla 17','mixed_17':'R160 + flips · semilla 17',
       'r160_29':'R160 · semilla 29','flips_29':'Flips · semilla 29','mixed_29':'R160 + flips · semilla 29',
       'ordinary_pair':'Dos R160 · semillas 17 y 29'}
SOURCES={'1001-Kennedy-Green-Mobile-Homes.geo.tif':'Kennedy','1001-San-Carlos-Island.geo.tif':'San Carlos',
         '1002-Ft-Myers-Beach-TFD.geo.tif':'Ft. Myers','20210902-LA-DIV-01.geo.tif':'Ida',
         '20230830-SteinhatcheeRiver.geo.tif':'Idalia'}


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def require(value,message):
    if not value: raise ValueError(message)


def score(predictions):
    """Prediction-only score: never use truth or target geometry."""
    values=[]
    for p in predictions:
        c,pred=int(p['class_id']),float(p['confidence'])
        require(c in range(4) and math.isfinite(pred) and 0<=pred<=1,'Invalid prediction')
        if c in (2,3): values.append(pred)
    return max(values) if values else None


def maximum(values):
    present=[v for v in values if v is not None]
    return max(present) if present else None


def rank_scores(scores):
    """IDs and scores only; missing scores are excluded, never padded as zero."""
    for sid,value in scores.items():
        require(isinstance(sid,str) and sid,'Invalid identity')
        require(value is None or (math.isfinite(value) and 0<=value<=1),'Invalid score')
    return sorted((sid for sid,value in scores.items() if value is not None),key=lambda sid:(-scores[sid],sid))


def select_top(scores, k):
    require(isinstance(k, int) and 0 <= k <= len(scores), 'Invalid review count')
    ordered = rank_scores(scores)
    if k > len(ordered):
        return set(), {
            'status': 'NOT_ATTAINABLE_WITH_CACHED_SCORES',
            'requested': k,
            'scored_crops': len(ordered),
        }
    selected = set(ordered[:k])
    boundary = scores[ordered[k - 1]] if k else None
    tied = [sid for sid in ordered if boundary is not None and scores[sid] == boundary]
    return selected, {
        'status': 'PASS',
        'requested': k,
        'scored_crops': len(ordered),
        'last_selected_score': boundary,
        'next_unselected_score': scores[ordered[k]] if k < len(ordered) else None,
        'boundary_tied_candidates': len(tied),
        'boundary_tied_selected': len(selected.intersection(tied)),
        'tie_break': 'sample_id_ASC',
        'requires_tie_break_at_cutoff': 0 < len(selected.intersection(tied)) < len(tied),
    }


def safe_ratio(n,d): return n/d if d else None


def binary(rows, selected):
    truth = {r['sample_id'] for r in rows if r['true_class_id'] in (2, 3)}
    population = {r['sample_id'] for r in rows}
    chosen = selected.intersection(population)
    tp = len(chosen.intersection(truth))
    fp = len(chosen) - tp
    fn = len(truth) - tp
    tn = len(population) - tp - fp - fn
    recall = safe_ratio(tp, tp + fn)
    specificity = safe_ratio(tn, tn + fp)
    return {
        'n': len(rows),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'severe_support': len(truth),
        'alerts': len(chosen),
        'recall': recall,
        'precision': safe_ratio(tp, tp + fp),
        'false_positive_rate': safe_ratio(fp, fp + tn),
        'f1': safe_ratio(2 * tp, 2 * tp + fp + fn),
        'balanced_accuracy': (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None,
        'confusion_matrix': [[tn, fp], [fn, tp]],
        'confusion_matrix_order': 'true nonsevere/severe x no alert/alert',
    }


def metrics(rows, selected):
    value = {'pooled': binary(rows, selected)}
    for category, field in (
        ('by_source', 'source_file'),
        ('by_event', 'event'),
        ('by_true_class', 'true_class_id'),
    ):
        value[category] = {
            str(v): binary([r for r in rows if r[field] == v], selected)
            for v in sorted({r[field] for r in rows})
        }
    value['equal_source_mean'] = {
        k: sum(v[k] for v in value['by_source'].values()) / len(value['by_source'])
        for k in ('recall', 'precision', 'false_positive_rate')
        if all(v[k] is not None for v in value['by_source'].values())
    }
    value['modality'] = 'UAS'
    return value


def matched_selection(rows,scores,quotas,mode):
    if mode=='global':
        chosen,info=select_top(scores,sum(quotas.values()))
        return chosen,{'global':info},info['status']=='PASS'
    require(mode=='source','Unknown matching mode')
    chosen=set();info={};complete=True
    for source,k in quotas.items():
        subset={r['sample_id']:scores[r['sample_id']] for r in rows if r['source_file']==source}
        part,detail=select_top(subset,k)
        chosen.update(part);info[source]=detail;complete=complete and detail['status']=='PASS'
    return chosen,info,complete


def curves(rows,scores):
    labels={r['sample_id']:r['true_class_id'] for r in rows};support=sum(c in (2,3) for c in labels.values())
    output=[{'reviews':0,'tp':0,'fp':0,'recall':0.,'precision':None}];tp=0
    for k,sid in enumerate(rank_scores(scores),1):
        tp+=labels[sid] in (2,3)
        output.append({'reviews':k,'tp':tp,'fp':k-tp,'recall':tp/support,'precision':tp/k})
    return output


def _validation_summary(isolation, inputs, scores):
    """Summarize input hashes and scored versus missing crops after the preflight checks."""
    validation = {
        'status': 'PASS',
        'config_sha256': qa.sha256_file(CONFIG),
        'registration_sha256': qa.sha256_file(OUT / 'registration.json'),
        'isolation': isolation,
        'prediction_caches': inputs,
        'unique_buildings': 3242,
        'severe_support': 757,
        'original_fixed_alerts_reproduced': True,
        'visual_example_hashes_verified': 56,
        'coverage': {
            k: {
                'scored_crops': sum(v is not None for v in s.values()),
                'absent_severe_score_crops': sum(v is None for v in s.values()),
            }
            for k, s in scores.items()
        },
        'new_training_runs': 0,
        'new_inference_calls': 0,
        'external_accesses': 0,
        'final_event_source_reads': 0,
    }
    return validation


def preflight():
    require(
        subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
        == 'miguel/uav-preprocessing',
        'Unexpected branch',
    )
    cfg=qa.read_json(CONFIG);require(cfg['experiment_id']=='Y8-UAV-MATCHED-WORKLOAD-S17-S29','Wrong experiment')
    gate=qa.read_json(ROOT/'outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json')['current_review_gate']
    require(
        gate['candidate'] == cfg['experiment_id'] and gate['cached_evaluation_authorized'] is True,
        'Current cached-analysis authorization missing',
    )
    require(
        cfg['authorization']['cached_analysis'] and cfg['authorization']['cross_seed_ordinary_or'], 'Incomplete scope'
    )
    require(
        not any(
            cfg['authorization'][k]
            for k in (
                'operational_threshold_change',
                'new_inference',
                'new_training',
                'new_member_selection',
                'external_access',
                'final_event_access',
            )
        ),
        'Forbidden scope',
    )
    registration=qa.read_json(OUT/'registration.json')
    for path,digest in registration['hashes'].items():
        require(qa.sha256_file(ROOT/path)==digest,'Frozen input/code changed: '+path)
    parent=ROOT/cfg['parent_output'];original=qa.read_json(parent/'summary.json')
    for path,digest in qa.read_json(parent/'runtime_registration.json')['source_hashes'].items():
        require(qa.sha256_file(ROOT/path)==digest,'Historical evidence changed: '+path)
    for path,digest in qa.read_json(parent/'report_integrity.json')['hashes'].items():
        require(qa.sha256_file(parent/path)==digest,'Completed parent report changed: '+path)
    ref=qa.read_json(ROOT/cfg['strict_reference_config']);prep=qa.read_json(ROOT/cfg['strict_preparation'])
    manifests,isolation=qa.validate_split(ref,prep)
    previous=qa.read_json(ROOT/cfg['seed17_output']/'summary.json')
    provenance={'17':{(p['fold'],p['condition']):p for p in previous['provenance']},
                '29':{(p['fold'],p['condition']):p for p in original['provenance_seed29']}}
    all_records={key:[] for key in ('r160_17','flips_17','r160_29','flips_29')};inputs=[];meta={}
    for fold in prep['folds']:
        fid=fold['fold_id']
        for seed in ('17','29'):
            for treatment in ('control','flips_hv'):
                key=('r160_' if treatment=='control' else 'flips_')+seed
                folder = (
                    parent
                    if seed == '29'
                    else ROOT / cfg['seed17_control_output' if treatment == 'control' else 'seed17_output']
                )
                rid=f'{fid}__{treatment}__seed{seed}';run=folder/'runs'/rid
                summary=qa.read_json(run/'fixed_evaluation_summary.json')
                p=provenance[seed][fid, ('flips' if treatment=='flips_hv' else 'control') if seed=='17' else treatment]
                require(
                    summary['status'] == 'PASS'
                    and summary['checkpoint_epoch'] == 30
                    and summary['confidence_threshold'] == 0.5,
                    'Fixed evaluation changed',
                )
                require(summary['run_id']==rid and all(summary['checks'].values()),'Run metadata/checks changed')
                require(summary['training']['resolved_training_arguments']['seed']==int(seed),'Wrong member seed')
                require(summary['training']['epochs_completed']==30,'Incomplete training')
                cache=Path(summary['prediction_record']);digest=qa.sha256_file(cache)
                require(digest==p['prediction_sha256'],'Prediction cache changed')
                require(
                    qa.sha256_file(Path(summary['checkpoint_path']))
                    == p['checkpoint_sha256']
                    == summary['checkpoint_sha256'],
                    'Checkpoint changed',
                )
                records=qa.load_prediction_records(cache)
                require(
                    len(records) == len({r['sample_id'] for r in records}) == len(manifests[fid]),
                    'Duplicate or missing rows',
                )
                require({r['sample_id'] for r in records}==set(manifests[fid]),'OOF IDs changed')
                for rec in records:
                    target=manifests[fid][rec['sample_id']]
                    require(
                        (rec['source_file'], rec['event'], rec['true_class_id'])
                        == (target['source_file'], target['event'], int(target['class_id'])),
                        'Label/source mismatch',
                    )
                    require(
                        rec['imagery_modality'] == 'UAS' and 'laura' not in json.dumps(rec).lower(),
                        'Final event or other modality referenced',
                    )
                    require(
                        all(p['confidence'] >= cfg['cached_confidence_floor'] for p in rec['predictions']),
                        'Prediction below registered floor',
                    )
                    metadata = {k: rec[k] for k in ('sample_id', 'source_file', 'event', 'true_class_id')}
                    metadata['fold_id'] = fid
                    if rec['sample_id'] in meta: require(meta[rec['sample_id']]==metadata,'Pair identity mismatch')
                    meta[rec['sample_id']]=metadata
                all_records[key].extend(records)
                inputs.append({'key':key,'fold':fid,'path':cache.relative_to(ROOT).as_posix(),'sha256':digest})
    require(len(meta)==3242 and sum(r['true_class_id'] in (2,3) for r in meta.values())==757,'Population changed')
    base_scores={key:{r['sample_id']:score(r['predictions']) for r in values} for key,values in all_records.items()}
    require(all(len(v)==3242 for v in base_scores.values()),'Unpaired member population')
    scores = {
        strategy: {sid: maximum(base_scores[m][sid] for m in members) for sid in meta}
        for strategy, members in cfg['strategies'].items()
    }
    rows=[meta[sid] for sid in sorted(meta)]
    # This is a reconstruction of already-reported points, not a new threshold selection.
    for seed in ('17','29'):
        for original_key,strategy in (('control','r160_'+seed),('flips','flips_'+seed),('combined','mixed_'+seed)):
            alert_ids={sid for sid,val in scores[strategy].items() if val is not None and val>=.5}
            m=metrics(rows,alert_ids);old_metrics=original['seed_reports'][seed]['alerts']
            for field in ('tp','fp','fn','tn','alerts','recall','precision'):
                require(
                    m['pooled'][field] == old_metrics['pooled']['metrics'][original_key][field],
                    'Original fixed alert not reproduced',
                )
            if original_key=='combined':
                anchor=cfg['anchors'][seed]
                require(anchor['global_budget']==len(alert_ids),'Anchor global workload changed')
                require(
                    anchor['source_budgets'] == {src: v['alerts'] for src, v in m['by_source'].items()},
                    'Anchor source workloads changed',
                )
    selection=qa.read_json(ROOT/cfg['visual_reference']);require(len(selection['records'])==56,'Visual set changed')
    folds={f['fold_id']:f for f in prep['folds']}
    for v in selection['records']:
        f=folds[v['fold_id']];row=manifests[v['fold_id']][v['sample_id']];base=ROOT/f['fold_root']
        require(qa.sha256_file((base/row['image_path']).resolve())==v['image_sha256'],'Representative input changed')
        require(
            qa.sha256_file(base / 'evaluation_targets' / f"{v['sample_id']}.png") == v['target_sha256'],
            'Representative target changed',
        )
    validation = _validation_summary(isolation, inputs, scores)
    return cfg,rows,scores,validation,selection,manifests,folds


def compute(cfg, rows, scores):
    fixed = {}
    matched = {}
    decisions = {}
    rank_curves = {}
    for key, values in scores.items():
        selected = {sid for sid, v in values.items() if v is not None and v >= cfg['fixed_threshold']}
        fixed[key] = metrics(rows, selected)
        rank_curves[key] = curves(rows, values)
        decisions['fixed_' + key] = sorted(selected)
    for seed, anchor in cfg['anchors'].items():
        matched[seed] = {}
        for mode in ('source', 'global'):
            matched[seed][mode] = {}
            for key, values in scores.items():
                chosen, boundaries, possible = matched_selection(rows, values, anchor['source_budgets'], mode)
                cell = {
                    'status': 'PASS' if possible else 'NOT_ATTAINABLE_WITH_CACHED_SCORES',
                    'boundaries': boundaries,
                }
                if possible:
                    cell['metrics'] = metrics(rows, chosen)
                    require(cell['metrics']['pooled']['alerts'] == anchor['global_budget'], 'Unequal budget')
                    if mode == 'source':
                        require(
                            {s: m['alerts'] for s, m in cell['metrics']['by_source'].items()}
                            == anchor['source_budgets'],
                            'Unequal source workloads',
                        )
                    decisions[f'{seed}_{mode}_{key}'] = sorted(chosen)
                    if key == anchor['strategy']:
                        require(
                            sorted(chosen) == decisions['fixed_' + key], 'Matching changed anchor decisions'
                        )
                matched[seed][mode][key] = cell
            reference = matched[seed][mode][anchor['strategy']]['metrics']['pooled']
            for key, cell in matched[seed][mode].items():
                if cell['status'] == 'PASS':
                    m = cell['metrics']['pooled']
                    cell['delta_vs_mixed_anchor'] = {
                        k: m[k] - reference[k] for k in ('tp', 'fn', 'fp', 'alerts', 'recall', 'precision')
                    }
                    require(
                        cell['delta_vs_mixed_anchor']['tp'] == -cell['delta_vs_mixed_anchor']['fp'],
                        'Same workload counts do not reconcile',
                    )
    result = {
        'experiment_id': cfg['experiment_id'],
        'status': 'COMPLETE_EXPLORATORY_ANALYSIS',
        'scientific_decision': 'PENDING',
        'keep_allowed': False,
        'protocol': cfg,
        'fixed_threshold_results': fixed,
        'matched_results': matched,
        'global_rank_curves': rank_curves,
        'classification_outputs': 'UNCHANGED_ORIGINAL_FOUR_CLASS_OUTPUTS',
        'new_training_runs': 0,
        'new_inference_calls': 0,
        'operational_threshold_selected': False,
        'external_accesses': 0,
        'final_event_source_reads': 0,
    }
    return result, decisions


def plots(result):
    os.environ['MPLCONFIGDIR'] = str(OUT / 'matplotlib_cache')
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 10,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'svg.fonttype': 'none',
            'axes.titleweight': 'bold',
        }
    )
    palette = {
        'r160': ('#8a8a8a', '--'),
        'flips': ('#b77700', ':'),
        'mixed': ('#176ba0', '-'),
        'ordinary': ('#343434', '-.'),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharex=True, sharey=True)
    for ax, seed in zip(axes, ('17', '29')):
        for key in result['protocol']['anchors'][seed]['primary_comparators']:
            family = 'ordinary' if key == 'ordinary_pair' else key.split('_')[0]
            color, style = palette[family]
            values = result['global_rank_curves'][key]
            ax.step(
                [v['reviews'] for v in values],
                [100 * v['recall'] for v in values],
                where='post',
                label=NAMES[key],
                color=color,
                linestyle=style,
                lw=1.8,
            )
        anchor = result['protocol']['anchors'][seed]
        budget = anchor['global_budget']
        ax.axvline(budget, color='#b8b8b8', lw=1, zorder=0)
        point = result['fixed_threshold_results'][anchor['strategy']]['pooled']
        ax.scatter([budget], [100 * point['recall']], color='#176ba0', marker='o', s=28, zorder=5)
        ax.text(budget + 35, 6, f'{budget} revisiones', rotation=90, va='bottom', fontsize=9, color='#555555')
        ax.set(
            title=f'Referencia: combinación de semilla {seed}',
            xlabel='Recortes revisados',
            xlim=(0, 3242),
            ylim=(0, 100),
        )
        ax.grid(axis='y', alpha=0.18)
        ax.legend(loc='lower right', frameon=False, fontsize=8)
    axes[0].set_ylabel('Daños graves recuperados (%)')
    fig.suptitle('Recuperación de daños graves y carga global de revisión', fontsize=15, x=0.06, ha='left')
    fig.text(
        0.06,
        0.90,
        '3.242 edificios de desarrollo · 757 graves · ranking de predicciones guardadas · 15 septiembre 2026',
        fontsize=10,
    )
    fig.text(
        0.06,
        0.035,
        'Curvas descriptivas globales; la comparación principal fija también las revisiones por zona. No '
        'se selecciona un umbral operativo.',
        fontsize=9,
    )
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.16, top=0.82, wspace=0.12)
    files = []
    for ext in ('png', 'svg'):
        name = 'curvas_revision_global.' + ext
        fig.savefig(OUT / name, dpi=160, facecolor='white')
        files.append(name)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), sharey=True)
    for ax, seed in zip(axes, ('17', '29')):
        keys = result['protocol']['anchors'][seed]['primary_comparators']
        cells = result['matched_results'][seed]['source']
        values = [cells[k]['metrics']['pooled']['tp'] if cells[k]['status'] == 'PASS' else 0 for k in keys]
        colors = [palette['ordinary' if k == 'ordinary_pair' else k.split('_')[0]][0] for k in keys]
        bars = ax.bar(range(len(keys)), values, color=colors, edgecolor='#333333', linewidth=0.5, width=0.65)
        for bar, k, value in zip(bars, keys, values):
            if cells[k]['status'] == 'PASS':
                fp = cells[k]['metrics']['pooled']['fp']
                label = f'{value} graves\n{fp} falsas'
            else:
                label = 'No alcanzable'
            ax.text(bar.get_x() + bar.get_width() / 2, value + 12, label, ha='center', va='bottom', fontsize=9)
        ax.set_xticks(range(4), ['R160', 'Flips', 'R160 + flips', 'Dos R160'])
        ax.set_title(
            f"Semilla {seed}: {result['protocol']['anchors'][seed]['global_budget']} revisiones", fontsize=12
        )
        ax.set_ylim(0, 757)
        ax.grid(axis='y', alpha=0.16)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Edificios graves recuperados (de 757)')
    fig.suptitle('Recuperación con el mismo número de revisiones por zona', fontsize=15, x=0.06, ha='left')
    fig.text(
        0.06,
        0.90,
        'Comparación principal · mismos cinco ortomosaicos y cupos por zona · cada grupo usa su control '
        'y flips de la misma semilla',
        fontsize=10,
    )
    fig.text(
        0.06,
        0.035,
        'Dos R160 usa semillas 17 y 29 en ambos paneles: es un único comparador compartido. Evaluación '
        'exploratoria; sin cambio operativo.',
        fontsize=9,
    )
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.15, top=0.82, wspace=0.13)
    for ext in ('png', 'svg'):
        name = 'comparacion_misma_carga_por_zona.' + ext
        fig.savefig(OUT / name, dpi=160, facecolor='white')
        files.append(name)
    plt.close(fig)
    return files


def visual_pages(cfg, rows, scores, result, decisions, selection, manifests, folds):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(_platform.arial_font(), 16)
    small = ImageFont.truetype(_platform.arial_font(), 14)
    sets = {k: set(v) for k, v in decisions.items()}
    pages = []
    for fid in sorted(folds):
        records = [v for v in selection['records'] if v['fold_id'] == fid]
        for page, start in enumerate(range(0, len(records), 6), 1):
            batch = records[start : start + 6]
            im = Image.new('RGB', (1500, 100 + 230 * len(batch)), 'white')
            draw = ImageDraw.Draw(im)
            draw.text(
                (16, 12),
                f'{fid} | Same frozen 56 examples | original crop; labels for scoring only',
                font=font,
                fill='#222222',
            )
            draw.text(
                (16, 38),
                'Fixed=confidence 0.50; Matched=same number of reviews IN EACH SOURCE. C/R=control; '
                'F=flips; MIX=control+flips; 2R=two controls.',
                font=small,
                fill='#222222',
            )
            draw.text(
                (16, 64),
                'Cells show severe alert decisions only. Exact damage class and segmentation predictions '
                'remain unchanged.',
                font=small,
                fill='#444444',
            )
            for j, rec in enumerate(batch):
                sid = rec['sample_id']
                meta = manifests[fid][sid]
                base = ROOT / folds[fid]['fold_root']
                y = 100 + j * 230
                crop = Image.open(base / meta['image_path']).convert('RGB')
                im.paste(crop.resize((200, 200), Image.Resampling.NEAREST), (16, y))
                draw.text(
                    (236, y),
                    sid[:14] + ' | true label: ' + qa.CLASS_NAMES[int(meta['class_id'])],
                    font=font,
                    fill='#222222',
                )
                for i, seed in enumerate(('17', '29')):
                    yy = y + 35 + i * 78
                    keys = cfg['anchors'][seed]['primary_comparators']

                    def cells(mode):
                        result = []
                        for key in keys:
                            name = 'fixed_' + key if mode == 'fixed' else f'{seed}_source_{key}'
                            result.append('N/A' if name not in sets else 'YES' if sid in sets[name] else 'no')
                        return ' / '.join(result)

                    draw.text(
                        (236, yy),
                        f'Seed {seed} | C / F / MIX / 2R:    Fixed: {cells("fixed")}    Matched: {cells("matched")}',
                        font=font,
                        fill='#222222',
                    )
                    values = ['NA' if scores[k][sid] is None else f'{scores[k][sid]:.5f}' for k in keys]
                    draw.text((236, yy + 27), 'Severe score: ' + ' / '.join(values), font=small, fill='#555555')
            name = f'{fid}_workload_{page:02d}.png'
            im.save(OUT / name)
            pages.append(name)
    return pages


def spanish_report(result, validation, pages):
    cfg = result['protocol']
    lines = [
        '# Comparación de alertas con igual carga de revisión',
        '',
        '**Análisis completado con predicciones guardadas.** Comparación principal: el mismo número de '
        'revisiones dentro de cada zona. '
        'Se mantienen las dos semillas y el mismo conjunto de 3.242 edificios, con 757 graves.',
        '',
    ]
    for seed in ('17', '29'):
        anchor = cfg['anchors'][seed]
        lines += [
            f'## Presupuesto de la semilla {seed}: {anchor["global_budget"]} revisiones',
            '',
            '| Método | Graves recuperados | Recall grave | Graves inadvertidos | Falsas alertas | '
            'Precisión | Recall medio por zona |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ]
        cells = result['matched_results'][seed]['source']
        for key in anchor['primary_comparators']:
            cell = cells[key]
            if cell['status'] != 'PASS':
                lines.append(f'| {NAMES[key]} | No alcanzable con las predicciones guardadas | | | | | |')
                continue
            m = cell['metrics']['pooled']
            e = cell['metrics']['equal_source_mean']
            lines.append(
                f'| {NAMES[key]} | {m["tp"]} | {100 * m["recall"]:.2f}% | {m["fn"]} | {m["fp"]} | '
                f'{100 * m["precision"]:.2f}% | {100 * e["recall"]:.2f}% |'
            )
        lines += [
            '',
            '| Zona | Revisiones | R160: graves | Flips: graves | Mixto: graves | Dos R160: graves |',
            '|---|---:|---:|---:|---:|---:|',
        ]
        for source, k in anchor['source_budgets'].items():
            counts = [
                str(cells[key]['metrics']['by_source'][source]['tp'])
                if cells[key]['status'] == 'PASS'
                else 'N/A'
                for key in anchor['primary_comparators']
            ]
            lines.append(f'| {SOURCES[source]} | {k} | ' + ' | '.join(counts) + ' |')
    lines += [
        '',
        '## Comprobación secundaria: mismo total de revisiones, libre reparto entre zonas',
        '',
        '| Presupuesto | Método | Graves recuperados | Falsas alertas | Recall medio por zona |',
        '|---|---|---:|---:|---:|',
    ]
    for seed in ('17', '29'):
        for key in cfg['anchors'][seed]['primary_comparators']:
            cell = result['matched_results'][seed]['global'][key]
            if cell['status'] == 'PASS':
                m = cell['metrics']['pooled']
                e = cell['metrics']['equal_source_mean']
                lines.append(
                    f'| {cfg["anchors"][seed]["global_budget"]} | {NAMES[key]} | {m["tp"]} | {m["fp"]} | '
                    f'{100 * e["recall"]:.2f}% |'
                )
    lines += [
        '',
        '## Los siete métodos con el umbral original de 0,50',
        '',
        '| Método | Revisiones | Graves recuperados | Falsas alertas | Recall | Precisión |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for key, value in result['fixed_threshold_results'].items():
        m = value['pooled']
        lines.append(
            f'| {NAMES[key]} | {m["alerts"]} | {m["tp"]} | {m["fp"]} | {100 * m["recall"]:.2f}% | '
            f'{100 * m["precision"]:.2f}% |'
        )
    lines += [
        '',
        '## Cómo se ha igualado el trabajo',
        '',
        'El presupuesto procede del número de alertas que ya producía OR a confianza 0,50 en cada zona: '
        '1.214 revisiones para el par de semilla 17 y 1.146 para el de semilla 29. '
        'Cada método ordena los edificios por la mayor confianza de sus propuestas de daño '
        'mayor/destruido y selecciona los primeros hasta cubrir ese presupuesto. '
        'Las combinaciones usan el máximo de sus dos miembros. Ni la etiqueta real ni el IoU intervienen '
        'en la selección. '
        'Los empates se resuelven por el identificador del edificio. Se muestran todos los métodos; no '
        'se elige una semilla favorable.',
        '',
        'Igualar revisiones no equivale a igualar falsas alarmas: aquí, a igual número de alertas, '
        'recuperar más graves implica menos falsas alertas. '
        'La comparación por zona controla también dónde se hace ese trabajo; la global permite que cada '
        'método lo redistribuya. '
        'El presupuesto no mide minutos reales de inspección ni incluye el coste adicional de ejecutar dos modelos.',
        '',
        '## Límites y decisión',
        '',
        '**PENDING: no se adopta ningún umbral o método nuevo.** Este análisis es exploratorio sobre '
        'datos ya usados en desarrollo. '
        'Los puntos de corte obtenidos al igualar el trabajo no son umbrales operativos validados ni '
        'instrucciones para desplegar reglas por zona. '
        'Una validación futura debe separar selección y evaluación. No hay prueba nueva sobre un huracán '
        'externo, ni 6.484 casos independientes, '
        'ni dos réplicas independientes del comparador de dos R160: sus miembros son los mismos en ambos presupuestos.',
        '',
        'Se usa la clase ganadora de cada propuesta ya guardada después de NMS, con confianza mínima 0,001. '
        'No se reconstruyen probabilidades completas ni propuestas suprimidas. Si un edificio no tiene '
        'propuesta grave guardada, queda sin puntuación: '
        'no se rellena con un cero para alcanzar artificialmente un presupuesto. Las curvas terminan '
        'donde acaba la cobertura disponible. '
        'No se cambian los resultados de clasificación exacta ni las máscaras; las métricas de esta '
        'comparación son alertas binarias por recorte.',
        '',
        '## Evidencia',
        '',
        '![Mismo presupuesto por zona](comparacion_misma_carga_por_zona.png)',
        '',
        '![Curvas globales](curvas_revision_global.png)',
        '',
        '[Métricas completas, puntos de corte descriptivos, cobertura y curvas](summary.json). '
        '[Selecciones por edificio](decisions.json). [Comprobación de datos](preflight.json). [Protocolo '
        'anterior al cálculo](protocol_before_analysis.json).',
        '',
        f'Se reutilizan los mismos 56 ejemplos visuales en {len(pages)} láminas, sin cambiar imágenes ni etiquetas.',
        '',
    ]
    lines += [f'- [Ejemplos {i}]({name})' for i, name in enumerate(pages, 1)]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'execution.lock').open('a') as lock:
        _platform.lock_exclusive(lock)
        cfg, rows, scores, validation, selection, manifests, folds = preflight()
        if args.check_only:
            save(OUT / 'preflight.json', validation)
            logger.info('PASS: 20 caches, 3,242 buildings. No new comparisons calculated.')
            return
        if (OUT / 'execution_state.json').exists():
            state = qa.read_json(OUT / 'execution_state.json')
            require(state['status'] == 'COMPLETE', 'Partial analysis requires review')
            require(
                state['registration_sha256'] == validation['registration_sha256'],
                'Completed registration differs',
            )
            for path, digest in state['artifact_hashes'].items():
                require(qa.sha256_file(OUT / path) == digest, 'Completed artifact changed')
            logger.info("%s %s", 'COMPLETE: existing results intact. Report:', OUT / 'resultado_es.md')
            return
        save(OUT / 'preflight.json', validation)
        result, decisions = compute(cfg, rows, scores)
        result['validation'] = validation
        save(OUT / 'summary.json', result)
        save(OUT / 'decisions.json', decisions)
        save(
            OUT / 'crop_scores.json',
            [dict(row, scores={k: values[row['sample_id']] for k, values in scores.items()}) for row in rows],
        )
        plot_files = plots(result)
        pages = visual_pages(cfg, rows, scores, result, decisions, selection, manifests, folds)
        (OUT / 'resultado_es.md').write_text(spanish_report(result, validation, pages))
        artifacts = [
            'summary.json',
            'decisions.json',
            'crop_scores.json',
            'preflight.json',
            'resultado_es.md',
            *plot_files,
            *pages,
        ]
        save(
            OUT / 'execution_state.json',
            {
                'status': 'COMPLETE',
                'scientific_decision': 'PENDING',
                'registration_sha256': validation['registration_sha256'],
                'artifact_hashes': {p: qa.sha256_file(OUT / p) for p in artifacts},
                'elapsed_seconds': time.monotonic() - start,
                'new_training_runs': 0,
                'new_inference_calls': 0,
                'external_accesses': 0,
                'final_event_source_reads': 0,
                'next_action': 'INDEPENDENT_NUMERICAL_AND_VISUAL_REVIEW; NO_OPERATIONAL_THRESHOLD_CHANGE',
            },
        )
        logger.info(f'COMPLETE in {time.monotonic() - start:.1f} s. Report: {OUT / "resultado_es.md"}')
        for seed in ('17', '29'):
            logger.info("%s %s %s",
                'PRIMARY',
                seed,
                {
                    k: v.get('metrics', {}).get('pooled')
                    for k, v in result['matched_results'][seed]['source'].items()
                    if k in cfg['anchors'][seed]['primary_comparators']
                },
            )


if __name__=='__main__':main()
