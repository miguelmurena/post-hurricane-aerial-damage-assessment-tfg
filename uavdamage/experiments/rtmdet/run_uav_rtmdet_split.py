"""Same frozen five-fold RTMDet experiment in two manual, fold-boundary sessions."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import math
import shutil
import signal
import time

import numpy as np
import torch

from uavdamage._logging import get_logger
from uavdamage.experiments.rtmdet import run_uav_rtmdet as engine
from uavdamage.experiments.rtmdet import uav_rtmdet_experiment as exp

logger = get_logger(__name__)

CONFIG = exp.ROOT / 'configs/uav_rtmdet_split_seed17.json'
SCOPE = 'split_execution_20261020'
SOURCES = ('configs/uav_rtmdet_split_seed17.json', 'uavdamage/experiments/rtmdet/run_uav_rtmdet_split.py',
           'scripts/run_uav_rtmdet_split.sh', 'tests/test_uav_rtmdet_split.py',
           'docs/preprocessing/uav_rtmdet_split_seed17.md')


def load_plan():
    p = exp.read_json(CONFIG)
    exp.require(p['base_config'] == exp.CONFIG.relative_to(exp.ROOT).as_posix()
                and exp.sha256(exp.CONFIG) == p['base_config_sha256'], 'Frozen scientific recipe changed')
    exp.require(not p['scientific_recipe_changed'] and p['epochs_per_fold'] == 30 and p['seed'] == 17
                and not p['reuse_technical_checkpoint'] and not p['within_fold_resume']
                and not p['partial_retry'] and not p['automatic_part2'], 'Only complete independent rounds allowed')
    exp.require(p['authorization']['manual_terminal_only']
                and not p['authorization']['assistant_scientific_execution']
                and not p['authorization']['final_event'], 'Manual-only/no-final-event scope required')
    exp.require(p['time_policy']['new_timing_epoch'] is False, 'No repeated technical epoch authorized')
    experiment_config = exp.load_config()
    prep = exp.read_json(exp.ROOT / experiment_config['reference_preparation'])
    ids = [f['fold_id'] for f in prep['folds']]
    exp.require(p['parts'] == {'parte1': ids[:3], 'parte2': ids[3:]} and len(ids) == 5,
                'Expected the original five rounds, in order, split3+2')
    out = (exp.ROOT / p['local_output_root']).resolve()
    exp.require(out == exp.OUT.parent / SCOPE, 'Unexpected split output directory')
    return p, experiment_config, out


def source_pins():
    return {**exp.source_pins(), **{name: exp.sha256(exp.ROOT / name) for name in SOURCES}}


def environment_check():
    exp.environment_check()
    for line in (exp.ROOT / 'requirements-rtmdet-feasibility-lock.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            name, version = line.split('==')
            exp.require(importlib.metadata.version(name) == version, f'Environment changed: {name}')


def immutable_json(path, value):
    if path.exists():
        exp.require(exp.read_json(path) == value, f'Preserve existing, changed artifact: {path.name}')
    else:
        exp.write_json(path, value)


def prepare(p, c, out):
    config = c
    environment_check()
    folds, targets, audit, _ = exp.verify(config)
    engine.check_ready(config)
    for key in ('base_registration', 'timing_receipt'):
        exp.require(exp.sha256(exp.ROOT / p[key]) == p[key + '_sha256'], f'Historical {key} changed')
    timing = exp.read_json(exp.ROOT / p['timing_receipt'])
    exp.require(timing['status'] == 'TIME_BUDGET_FAILED' and not (exp.OUT / 'scientific').exists(),
                'Expected only the preserved technical attempt')
    out.mkdir(parents=True, exist_ok=True)
    immutable_json(out / 'reference_metrics.json', exp.read_json(exp.OUT / 'reference_metrics.json'))
    registration = dict(plan_sha256=exp.sha256(CONFIG), source_pins=source_pins(),
                        base_registration_sha256=p['base_registration_sha256'],
                        reference_metrics_sha256=exp.sha256(out / 'reference_metrics.json'),
                        old_timing_receipt_sha256=p['timing_receipt_sha256'])
    immutable_json(out / 'registration.json', registration)
    immutable_json(out / 'preparation_audit.json', {**audit, 'parts': p['parts'], 'scientific_runs_started': 0})
    return folds, targets, audit


def verify(p, c, out):
    config = c
    environment_check()
    registration = exp.read_json(out / 'registration.json')
    exp.require(registration['plan_sha256'] == exp.sha256(CONFIG)
                and registration['source_pins'] == source_pins(), 'Prepared split source/plan changed')
    for key in ('base_registration', 'timing_receipt'):
        exp.require(exp.sha256(exp.ROOT / p[key]) == p[key + '_sha256'], f'Historical {key} changed')
    exp.require(exp.sha256(out / 'reference_metrics.json') == registration['reference_metrics_sha256'],
                'Global YOLO reference changed')
    exp.weight(config)
    return exp.verify(config)[:3]


def digest_state(value):
    """Semantic tensor digest; checkpoint ZIP bytes and wall time may differ."""
    h = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            h.update(str(item.dtype).encode())
            h.update(str(tuple(item.shape)).encode())
            h.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                h.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            h.update(repr(item).encode())
    visit(value)
    return h.hexdigest()


def train_fold(c, fold, targets, folder, representatives, on_epoch):
    """Identical initialization, loader, schedule and 30-epoch loop to the frozen runner."""
    config = c
    exp.require(not folder.exists(), 'Round already exists; partial retry is forbidden')
    folder.mkdir(parents=True)
    model, optimizer, transfer = engine.initialize(config)
    initial_hash = engine.model_hash(model)
    history = []
    steps = math.ceil(len(fold['train']) / 16)
    for epoch in range(1, 31):
        train = engine.run_epoch(model, optimizer, exp.loader(fold['train'], fold['manifest'], targets, epoch=epoch),
                                 epoch, steps, config, train=True)
        val = engine.run_epoch(model, optimizer, exp.loader(fold['val'], fold['manifest'], targets),
                               epoch, steps, config, train=False)
        history.append(dict(epoch=epoch, train=train, validation=val, model_sha256=engine.model_hash(model)))
        exp.write_json(folder / 'epoch_history.json', history)
        on_epoch(epoch)
        logger.info(
            f"{fold['info']['fold_id']} — epoch {epoch}/30 — TRAIN {sum(train['loss'].values()):.4f}. "
            f"VALIDATION {sum(val['loss'].values()):.4f}",
            extra={"flush": True},
        )
    torch.save(dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(), epoch=30, seed=17,
                    fold=fold['info']['fold_id'], config_sha256=exp.sha256(exp.CONFIG)), folder / 'epoch30.pt')
    exp.write_json(folder / 'checkpoint_hash.json', dict(sha256=exp.sha256(folder / 'epoch30.pt'),
                   model_sha256=engine.model_hash(model), epochs_completed=30, seed=17,
                   initial_model_sha256=initial_hash, optimizer_state_sha256=digest_state(optimizer.state_dict())))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(8, 4))
    for name in ('train', 'validation'):
        axis.plot(range(1, 31), [sum(h[name]['loss'].values()) for h in history], label=name)
    axis.set(xlabel='Epoch', ylabel='Native loss', title=fold['info']['fold_id'])
    axis.legend()
    fig.tight_layout()
    fig.savefig(folder / 'loss_curves.png', dpi=140)
    plt.close(fig)
    started = time.perf_counter()
    predictions = exp.evaluate(config, model, fold['val'], fold, targets, folder, representatives)
    timing = dict(fold=fold['info']['fold_id'], training_seconds=sum(h['train']['seconds'] for h in history),
                  validation_seconds=sum(h['validation']['seconds'] for h in history),
                  inference_scoring_saving_seconds=time.perf_counter() - started, native_transfer=transfer)
    exp.write_json(folder / 'timing.json', timing)
    del model, optimizer
    manifest = {path.relative_to(folder).as_posix(): exp.sha256(path)
                for path in sorted(folder.rglob('*')) if path.is_file()}
    exp.write_json(folder / 'fold_complete.json', dict(fold_id=fold['info']['fold_id'],
                   base_config_sha256=exp.sha256(exp.CONFIG), artifact_hashes=manifest))
    return predictions, timing


def verify_fold(c, fold, targets, folder):
    complete = exp.read_json(folder / 'fold_complete.json')
    exp.require(
        complete['fold_id'] == fold['info']['fold_id']
        and complete['base_config_sha256'] == exp.sha256(exp.CONFIG),
        'Completed round recipe changed',
    )
    actual = {path.relative_to(folder).as_posix() for path in folder.rglob('*') if path.is_file()}
    exp.require(
        actual == set(complete['artifact_hashes']) | {'fold_complete.json'}, 'Round artifact population changed'
    )
    for name, digest in complete['artifact_hashes'].items():
        exp.require(exp.sha256(folder / name) == digest, f'Completed round artifact changed: {name}')
    history = exp.read_json(folder / 'epoch_history.json')
    exp.require([h['epoch'] for h in history] == list(range(1, 31)), 'Incomplete epoch coverage')
    exp.require(
        all(
            h['train']['samples'] == len(fold['train'])
            and h['train']['optimizer_steps'] == math.ceil(len(fold['train']) / 16)
            and h['validation']['samples'] == len(fold['val'])
            and h['validation']['optimizer_steps'] == 0
            for h in history
        ),
        'Round sample/step counts changed',
    )
    checkpoint = exp.read_json(folder / 'checkpoint_hash.json')
    exp.require(
        checkpoint['sha256'] == exp.sha256(folder / 'epoch30.pt')
        and checkpoint['model_sha256'] == history[-1]['model_sha256'],
        'Final checkpoint differs',
    )
    mask_pins = exp.read_json(folder / 'mask_hashes.json')
    exp.require(
        set(mask_pins) == {f"masks/{r['sample_id']}.npz" for r in fold['val']}, 'Prediction population changed'
    )
    rebuilt = []
    for row in fold['val']:
        path = folder / 'masks' / f"{row['sample_id']}.npz"
        exp.require(exp.sha256(path) == mask_pins[path.relative_to(folder).as_posix()], 'Saved mask changed')
        with np.load(path, allow_pickle=False) as saved:
            masks = np.unpackbits(saved['masks'], axis=-1)[..., :160].astype(bool)
            exp.require(
                masks.shape == (int(saved['count']), 160, 160)
                and len(saved['labels']) == len(saved['scores']) == len(masks),
                'Invalid saved masks',
            )
            instances = [
                dict(mask=m, confidence=float(s), class_id=int(k))
                for m, s, k in zip(masks, saved['scores'], saved['labels'])
            ]
        _, target, valid = exp.common.load_supervision(row, fold['manifest'], targets[row['sample_id']])
        rebuilt.append(exp.common.evaluate_instances(row, instances, target, valid))
    exp.common.validate_records(rebuilt, fold['val'])
    exp.require(
        rebuilt == exp.read_json(folder / 'predictions.json'), 'Saved masks do not reconstruct predictions'
    )
    return rebuilt, exp.read_json(folder / 'timing.json')


def scope(p):
    s = exp.read_json(exp.STATE)
    exp.require(s['current_candidate']['candidate_id'] == p['experiment_id'], 'Another candidate is current')
    b = s['rtmdet_five_orthomosaics_seed17'][SCOPE]
    exp.require(b['manual_terminal_only'] and not b['assistant_scientific_execution_authorized']
                and not b['final_event_access_authorized'] and b['plan_sha256'] == exp.sha256(CONFIG),
                'Manual split scope changed')
    return s, b


def update(p, out, status, **details):
    s, b = scope(p)
    b.update(status=status, progress=details)
    if status in ('PARTIAL_REQUIRES_REVIEW', 'COMPLETED_REVIEW_PENDING'):
        for part in ('parte1', 'parte2'):
            b[part + '_authorized'] = False
        s['current_review_gate']['manual_launch_available'] = False
        s['current_candidate']['manual_launch_available'] = False
        s['rtmdet_five_orthomosaics_seed17']['manual_launch_available'] = False
    s['current_candidate']['status'] = status
    s['current_review_gate']['status'] = status
    s['rtmdet_five_orthomosaics_seed17']['status'] = status
    exp.write_json(exp.STATE, s)
    exp.write_json(out / 'status.json', dict(status=status, **details))


def part_folds(p, folds, part):
    return [f for f in folds if f['info']['fold_id'] in p['parts'][part]]


def verify_part(p, c, out, folds, targets, part):
    config = c
    receipt = exp.read_json(out / f'{part}_complete.json')
    exp.require(receipt['plan_sha256'] == exp.sha256(CONFIG)
                and receipt['registration_sha256'] == exp.sha256(out / 'registration.json')
                and list(receipt['folds']) == p['parts'][part], 'Completed session differs')
    for fold in part_folds(p, folds, part):
        folder = out / 'scientific' / fold['info']['fold_id']
        exp.require(exp.sha256(folder / 'fold_complete.json') == receipt['folds'][fold['info']['fold_id']],
                    'Completed round receipt changed')
        verify_fold(config, fold, targets, folder)
    return receipt


def admit(p, out, part):
    s, b = scope(p)
    exp.require(b.get(part + '_authorized') is True and not b.get(part + '_consumed', False),
                'Session permission missing/consumed; do not retry partial work')
    exp.require(not (out / f'{part}_started.json').exists(), 'Session already attempted; partial retry forbidden')
    if part == 'parte1':
        exp.require(not (out / 'scientific').exists() and not (out / 'parte2_started.json').exists(),
                    'Unexpected existing scientific work')
    else:
        exp.require((out / 'parte1_complete.json').exists(), 'Complete parte1 before parte2')
    minimum_gib = 4 if part == 'parte1' else 2
    exp.require(shutil.disk_usage(exp.ROOT).free >= minimum_gib*1024**3,
                f'Minimum required: {minimum_gib} GiB of free space for {part}')
    b[part + '_authorized'] = False
    b[part + '_consumed'] = True
    exp.write_json(exp.STATE, s)
    exp.write_json(out / f'{part}_started.json', dict(part=part, plan_sha256=exp.sha256(CONFIG)))


@contextmanager
def report_output(out):
    """Scope existing read-only evaluation helpers to this separate output root."""
    previous = exp.OUT
    exp.OUT = out
    try:
        yield
    finally:
        exp.OUT = previous


def aggregate(p, c, out, folds, targets):
    config = c
    records, timings = [], []
    for fold in folds:
        rows, timing = verify_fold(config, fold, targets, out / 'scientific' / fold['info']['fold_id'])
        records.extend(rows)
        timings.append(timing)
    exp.common.validate_records(records, folds[0]['rows'])
    exp.write_json(out / 'predictions.json', records)
    with report_output(out):
        result = exp.report(config, records, timings)
        engine.verify_saved(config, folds, targets)
    artifacts = [out/name for name in ('predictions.json','comparison.json','resultado_es.md',
                 'parte1_complete.json','parte2_complete.json','registration.json')]
    artifacts += [out/'scientific'/f['info']['fold_id']/'fold_complete.json' for f in folds]
    exp.write_json(out / 'complete.json', dict(config_sha256=exp.sha256(exp.CONFIG), source_pins=exp.source_pins(),
                   split_plan_sha256=exp.sha256(CONFIG), split_source_pins=source_pins(),
                   artifact_hashes={path.relative_to(out).as_posix():exp.sha256(path) for path in artifacts}))
    update(p, out, 'COMPLETED_REVIEW_PENDING', completed_folds=5, completed_epochs=150,
           macro_f1=result['rtmdet']['pooled']['macro_f1'], report=str(out/'resultado_es.md'))


def verify_complete(p, c, out, folds, targets):
    config = c
    r = exp.read_json(out / 'complete.json')
    exp.require(r['split_plan_sha256'] == exp.sha256(CONFIG) and r['split_source_pins'] == source_pins(),
                'Completed split provenance changed')
    for part in ('parte1','parte2'):
        verify_part(p,config,out,folds,targets,part)
    with report_output(out):
        engine.verify_saved(config,folds,targets)


def run_part(p, c, out, folds, targets, audit, part):
    config = c
    if (out / 'complete.json').exists():
        verify_complete(p,config,out,folds,targets)
        logger.info(f"Experiment already complete. Training will not repeat.\n{out/'resultado_es.md'}")
        return
    if (out / f'{part}_complete.json').exists():
        verify_part(p,config,out,folds,targets,part)
        logger.info(f'{part} already complete and verified. No rerun.')
        return
    if part == 'parte2':
        exp.require((out/'parte1_complete.json').exists(), 'Finish parte1 successfully first')
        verify_part(p,config,out,folds,targets,'parte1')
    admit(p,out,part)
    try:
        for fold in part_folds(p,folds,part):
            exp.require(shutil.disk_usage(exp.ROOT).free >= 1024**3, 'Insufficient space. Keep the partial output.')
            fid=fold['info']['fold_id']
            train_fold(config,fold,targets,out/'scientific'/fid,audit['representative_sample_ids'],
                       lambda epoch: update(p,out,'RUNNING_MANUAL',part=part,fold=fid,epoch=epoch))
            verify_fold(config,fold,targets,out/'scientific'/fid)
        receipt=dict(plan_sha256=exp.sha256(CONFIG),registration_sha256=exp.sha256(out/'registration.json'),
                     folds={fid:exp.sha256(out/'scientific'/fid/'fold_complete.json') for fid in p['parts'][part]})
        exp.write_json(out/f'{part}_complete.json',receipt)
        if part == 'parte1':
            update(p,out,'WAITING_FOR_PART2',completed_folds=3,completed_epochs=90)
            logger.info(
                'PART 1 COMPLETE: 3 rounds finished. You can close Terminal.\nWhen ready, run bash '
                'scripts/run_uav_rtmdet_split.sh parte2'
            )
        else:
            aggregate(p,config,out,folds,targets)
            logger.info(f"COMPLETE: 5 rounds, 150 epochs, 3,242 buildings.\n{out/'resultado_es.md'}")
    except BaseException:
        update(p,out,'PARTIAL_REQUIRES_REVIEW',part=part)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','verify','parte1','parte2','verify-results'))
    args=parser.parse_args()
    p,c,out=load_plan()
    with exp.offline(),engine.lock():
        if args.action=='prepare':
            prepare(p,c,out)
            logger.info('3+2 setup verified. No scientific training.')
            return
        logger.info('Checking the recipe, inputs, weights and saved files…', extra={"flush": True})
        folds,targets,audit=verify(p,c,out)
        if args.action=='verify':
            s,b=scope(p)
            if (out/'parte1_complete.json').exists():
                verify_part(p,c,out,folds,targets,'parte1')
            if (out/'complete.json').exists():
                verify_complete(p,c,out,folds,targets)
            logger.info('Verified the same recipe across 5 rounds in 2 sessions without running models.')
        elif args.action=='verify-results':
            verify_complete(p,c,out,folds,targets)
            logger.info('Results rebuilt from saved masks without running models.')
        else:
            run_part(p,c,out,folds,targets,audit,args.action)


if __name__=='__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()
