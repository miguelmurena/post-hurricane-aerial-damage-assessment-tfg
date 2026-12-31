#!/usr/bin/env python3
"""Prepare and audit one repeat-factor proposal; never train or infer."""
from __future__ import annotations

import gzip
import json
import math
import importlib.metadata
from itertools import chain
from pathlib import Path

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.orthomosaic import validate_yolov8_uav_orthomosaic_resampling_seed17_results as qa
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import (
    CLASSES, VERSION, build_index_loader, build_schedule, planned_budget,
    require, sequence_hash, summarize_schedule, validate_preparation_config,
)

logger = get_logger(__name__)

CONFIG = ROOT / 'configs/yolov8_uav_orthomosaic_repeat_factor_seed17.json'


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


class IdentityDataset:
    """Exercise the real batching implementation without opening any image."""
    def __init__(self, sample_ids):
        self.ids = tuple(reversed(sample_ids))
        self.im_files = [f'{sid}.png' for sid in self.ids]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self.ids[index]

    @staticmethod
    def collate_fn(batch):
        return batch


def audit_loader(schedule):
    loader = build_index_loader(schedule, IdentityDataset(schedule.sample_ids))
    n = len(schedule.sample_ids)
    sizes = [16] * (n // 16) + ([n % 16] if n % 16 else [])
    total_batches = 0
    for expected in schedule.epochs:
        batches = list(loader)
        require([len(b) for b in batches] == sizes, 'Loader batch sizes differ from ordinary control')
        require(tuple(chain.from_iterable(batches)) == expected, 'Loader lost/reordered/crossed epoch draws')
        total_batches += len(batches)
    require(loader.sampler.next_epoch == 30, 'Loader consumed an unexpected epoch count')
    return {'status': 'PASS', 'real_loader': 'Ultralytics InfiniteDataLoader',
            'dataset': 'identities only, reverse index order to verify remapping',
            'epochs_consumed': 30, 'batches_consumed': total_batches,
            'draws_consumed': 30 * n, 'source_images_opened': 0,
            'bit_exact_schedule_replay': True, 'model_trainer_executed': False}


def check_budget_against_numpy(n, args):
    """Cross-check interpolation against the pinned trainer's NumPy expression."""
    import numpy as np
    budget = planned_budget(n, epochs=args['epochs'], batch=args['batch'],
                            nbs=args['nbs'], warmup_epochs=args['warmup_epochs'])
    nb = math.ceil(n / args['batch'])
    nw = round(min(args['warmup_epochs'], args['epochs'] - 1) * nb)
    accumulate = max(round(args['nbs'] / args['batch']), 1)
    last = -1
    updates = []
    for ni in range(args['epochs'] * nb):
        if ni < nw:
            accumulate = max(1, int(np.interp(ni, [0, nw], [1, args['nbs'] / args['batch']]).round()))
        if ni - last >= accumulate:
            updates.append(ni)
            last = ni
    require(sequence_hash(updates) == budget['optimizer_step_indices_sha256'],
            'Gradient accumulation disagrees with pinned NumPy interpolation')
    return budget


def _log_schedule_comparison(folds, timing_control, timing_previous):
    """Report fold coverage and the historical training times for both schedules."""
    logger.info(
        json.dumps(
            {
                'status': 'PASS_WITH_RUNTIME_LIMITATIONS',
                'folds': [
                    {
                        'fold': f['fold_id'],
                        'previous_unique_fraction': f['schedule'][
                            'previous_replacement_mean_unique_fraction_per_budget_epoch'
                        ],
                        'new_unique_fraction': f['schedule']['mean_unique_fraction_per_budget_epoch'],
                        'full_cycles': f['schedule']['complete_cycles'],
                        'budget': f['budget'],
                    }
                    for f in folds
                ],
                'historical_five_run_minutes': [sum(timing_control), sum(timing_previous)],
            },
            indent=2,
        )
    )


def main():
    config = qa.read_json(CONFIG)
    validate_preparation_config(config)
    old_path = ROOT / config['reference_config']
    prep_path = ROOT / config['reference_preparation']
    require(qa.sha256_file(old_path) == config['reference_config_sha256'], 'Reference config changed')
    require(qa.sha256_file(prep_path) == config['reference_preparation_sha256'], 'Reference preparation changed')
    old, prep = qa.read_json(old_path), qa.read_json(prep_path)
    require(config['training'] == old['training'], 'Training settings changed')
    require(config['evaluation'] == old['evaluation'], 'Fixed evaluation changed')
    require(config['environment'] == old['environment'], 'Pinned environment changed')
    require(qa.sha256_file(ROOT / old['environment']['lock_file']) == old['environment']['lock_file_sha256'],
            'Dependency lock changed')
    for package in ('torch', 'torchvision', 'ultralytics'):
        require(importlib.metadata.version(package) == old['environment'][package], f'{package} version changed')
    _, isolation = qa.validate_split(old, prep)
    output = ROOT / config['local_output_root']
    output.mkdir(parents=True, exist_ok=True)
    base_path = ROOT / old['base_r160_manifest']
    require(qa.sha256_file(base_path) == old['expected_base_r160_manifest_sha256'], 'R160 manifest changed')
    base = {r['sample_id']: r for r in qa.read_csv(base_path)}
    validation = qa.read_json(qa.VALIDATION_PATH)
    require(validation['status'] == 'PASS', 'Reference scientific validation failed')
    hashes = {r['run_id']: r['sha256'] for r in validation['prediction_records']}
    source_paths = [CONFIG, ROOT / 'uavdamage/experiments/yolo/yolov8_uav_repeat_factor_sampling.py',
                    Path(__file__).resolve(), old_path, prep_path, qa.REPORT_PATH,
                    qa.VALIDATION_PATH, base_path,
                    ROOT / old['environment']['lock_file'],
                    ROOT / 'uavdamage/experiments/yolo/run_yolov8_uav_phase9_baseline.py',
                    ROOT / 'uavdamage/validity/yolov8_uav_validity.py',
                    _platform.protocol_packages(ROOT) / 'ultralytics/engine/trainer.py',
                    _platform.protocol_packages(ROOT) / 'ultralytics/data/build.py']
    folds, timing_control, timing_previous = [], [], []
    for fold in prep['folds']:
        fid = fold['fold_id']
        manifest = ROOT / fold['materialized_manifest']
        source_paths.append(manifest)
        rows = [r for r in qa.read_csv(manifest) if r['future_split'] == 'TRAIN']
        schedule = build_schedule(rows, fold['held_out_source'])
        require(schedule.counts == fold['train_class_counts'], 'TRAIN class counts changed')
        summary = summarize_schedule(schedule, rows)
        previous_expected = fold['candidate_expected_class_exposure']
        require(all(abs(summary['expected_class_exposure'][c] - previous_expected[c]) < 1e-12
                    for c in CLASSES), 'Target class exposure differs from previous resampling')
        max_delta = max(abs(summary['realized_class_exposure'][c] - previous_expected[c]) for c in CLASSES)
        require(max_delta <= .01, 'Finite-schedule exposure differs by more than one percentage point')
        summary['max_realized_exposure_error'] = max_delta
        summary['previous_replacement_mean_unique_fraction_per_budget_epoch'] = (
            fold['candidate_realized_30_epoch_schedule']['unique_samples_per_epoch_mean'] / fold['train_rows'])
        summary['previous_replacement_realized_class_exposure'] = fold['candidate_realized_30_epoch_schedule'][
            'class_proportions'
        ]
        references = {}
        for condition in ('control', 'class_only_resampling'):
            rid = f'{fid}__{condition}__seed17'
            path = prep_path.parent / 'runs' / rid / 'fixed_evaluation_summary.json'
            ref = qa.read_json(path)
            require(ref['checkpoint_epoch'] == 30 and ref['confidence_threshold'] == .5, 'Reference evaluation changed')
            require(qa.sha256_file(Path(ref['prediction_record'])) == hashes[rid], 'Reference predictions changed')
            require(
                ref['training']['status'] == 'PASS' and ref['training']['epochs_completed'] == 30,
                'Incomplete reference',
            )
            require(ref['training']['optimizer'] == 'AdamW', 'Reference optimizer changed')
            source_paths.extend([path, Path(ref['training']['results_csv'])])
            require(
                qa.sha256_file(Path(ref['training']['results_csv'])) == ref['training']['results_csv_sha256'],
                'Training log changed',
            )
            refs = {'summary': path.relative_to(ROOT).as_posix(), 'summary_sha256': qa.sha256_file(path),
                    'prediction_sha256': hashes[rid],
                    'historical_wall_minutes': ref['training']['timing']['total_wall_minutes']}
            references[condition] = refs
            (timing_control if condition == 'control' else timing_previous).append(refs['historical_wall_minutes'])
            if condition == 'control':
                args = ref['training']['resolved_training_arguments']
                for k in ['batch', 'epochs', 'imgsz', 'workers', 'seed', 'patience', 'optimizer', 'amp']:
                    require(args[k] == config['training'][k], f'Reference argument differs: {k}')
                budget = check_budget_against_numpy(fold['train_rows'], args)
        loader = audit_loader(schedule)
        require(loader['batches_consumed'] == budget['total_batches'], 'Actual loader budget mismatch')
        fold_output = output / fid
        fold_output.mkdir(exist_ok=True)
        indices = {sid: i for i, sid in enumerate(schedule.sample_ids)}
        local_schedule = {'version': VERSION, 'seed': 17, 'sample_ids': schedule.sample_ids,
                          'epoch_indices': [[indices[s] for s in epoch] for epoch in schedule.epochs],
                          'cycles': schedule.cycles, 'sequence_sha256': summary['sequence_sha256']}
        schedule_file = fold_output / 'schedule.json.gz'
        schedule_file.write_bytes(gzip.compress(json.dumps(local_schedule).encode(), mtime=0))
        profile = {'fold_id': fid, 'protocol_version': VERSION,
                   'held_out_source': fold['held_out_source'],
                   'materialized_manifest': fold['materialized_manifest'],
                   'materialized_manifest_sha256': fold['materialized_manifest_sha256'],
                   'schedule_file': schedule_file.relative_to(ROOT).as_posix(),
                   'schedule_file_sha256': qa.sha256_file(schedule_file),
                   'schedule_sha256': summary['sequence_sha256'],
                   'training_authorized': False, 'decision_rule': config['decision_rule']}
        write_json(fold_output / 'profile.json', profile)
        result = {'fold_id': fid, 'validation_buildings': fold['validation_rows'],
                  'schedule': summary, 'budget': budget, 'loader_audit': loader,
                  'references': references, 'profile': (fold_output / 'profile.json').relative_to(ROOT).as_posix()}
        folds.append(result)
    visual_path = ROOT / 'outputs/local_context/yolov8_uav_resampling_error_review/visual_selection.json'
    visual = qa.read_json(visual_path)
    require(len(visual['images']) == 45, 'Representative sample set changed')
    for sample in visual['images']:
        row = base[sample['sample_id']]
        image = (base_path.parent / row['image_path']).resolve()
        require(image.is_relative_to(base_path.parent), 'Visual image outside approved R160 inputs')
        require(
            qa.sha256_file(image) == row['image_file_sha256'] == sample['sha256'], 'Representative R160 input changed'
        )
    source_paths.append(visual_path)
    write_json(output / 'proposal_audit.json', {
        'preparation_id': config['preparation_id'], 'status': 'PASS_WITH_RUNTIME_LIMITATIONS',
        'scientific_decision': 'PENDING', 'config_sha256': qa.sha256_file(CONFIG),
        'folds': folds, 'isolation': isolation,
        'visual_evidence': {'same_representative_R160_samples': 45, 'pixel_source_hashes_unchanged': True,
                            'contact_sheets': visual['sheets'], 'new_candidate_predictions': False},
        'cost_estimate': {'method': 'sum of historical same-budget five-run wall times, no new timing',
                          'ordinary_reference_minutes': sum(timing_control),
                          'previous_resampling_reference_minutes': sum(timing_previous),
                          'fixed_evaluation_and_new_sampler_overhead_not_measured': True,
                          'not_a_confidence_interval_or_guarantee': True},
        'models_loaded': 0, 'epochs_started': 0, 'new_inference': False,
        'external_accesses': 0, 'final_event_source_reads': 0,
        'decision_rule': config['decision_rule'],
        'runtime_limit': (
            'Real InfiniteDataLoader replay passed with identities only; a registered model-trainer '
            'dispatch and actual optimizer-step trace remain required before claiming runtime '
            'equivalence.'
        ),
        'limitations': ['Full coverage is per longer repeat cycle, not guaranteed in each N-draw trainer epoch.',
                       'The final cycle is deliberately truncated at the exact training budget.',
                       'Expected class exposure matches; finite realized counts and sample order differ.',
                       'Reduced repetition variance is not a demonstrated cause of better predictions.',
                       'One seed, five development sources, three from Ian; Idalia destroyed support is one.'],
        'source_hashes': {p.relative_to(ROOT).as_posix(): qa.sha256_file(p) for p in source_paths}})
    _log_schedule_comparison(folds, timing_control, timing_previous)


if __name__ == '__main__':
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
