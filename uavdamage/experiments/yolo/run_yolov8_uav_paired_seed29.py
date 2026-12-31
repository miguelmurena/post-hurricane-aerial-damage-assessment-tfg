#!/usr/bin/env python3
"""One manual five-hour block: controls first, paired flips on a later invocation."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.orthomosaic.run_yolov8_uav_orthomosaic_flips_seed17 import (
    Deadline, BlockWindowEnd, next_run_action, supervise, write_json,
    HARD_LIMIT_SECONDS, STOP_RESERVE_SECONDS,
)

logger = get_logger(__name__)
OUTPUT = ROOT / 'outputs/local_context/yolov8_uav_paired_seed29'
CONFIG = ROOT / 'configs/yolov8_uav_paired_seed29.json'
STATE = OUTPUT / 'execution_state.json'
CONDITIONS = ('control', 'flips_hv')


def run_key(fid, condition):
    return f'{fid}__{condition}__seed29'


def choose_block(state):
    # Selected ONCE per invocation; completing controls cannot start flips here.
    for condition in CONDITIONS:
        if state['blocks'][condition] != 'COMPLETE':
            return condition
    return None


def synchronize_local_state(state):
    path = ROOT / 'outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json'
    current = json.loads(path.read_text())
    if current['current_review_gate']['candidate'] != 'Y8-UAV-PAIRED-S29':
        raise ValueError('The active candidate changed. Its state will not be overwritten.')
    values = list(state['runs'].values())
    trained = sum(v in {'TRAINED', 'EVALUATING', 'COMPLETE'} for v in values)
    evaluated = values.count('COMPLETE')
    current['status'] = 'PAIRED_SEED29_' + state['status']
    current['paired_seed29'].update(
        status=state['status'],
        trainings_verified=trained,
        evaluations_verified=evaluated,
        scientific_runs_started=sum(v != 'NOT_STARTED' for v in values),
        verified_scientific_epochs_completed=30 * trained,
        execution_state=STATE.relative_to(ROOT).as_posix(),
        blocks=state['blocks'],
        last_error=state.get('error'),
    )
    current['current_candidate'].update(
        current_run=state.get('active_run'), authorization_consumed=all(v != 'NOT_STARTED' for v in values)
    )
    action = (
        'REVIEW_BOTH_PAIRED_SEEDS_AND_FIXED_OR_TRADEOFF_NO_AUTOMATIC_KEEP_OR_NEXT_SEED'
        if state['status'] == 'COMPLETE'
        else 'REVIEW_PARTIAL_TRAINING_NO_AUTOMATIC_RETRY'
        if 'TRAINING' in values
        else 'MANUALLY_RUN_SAME_COMMAND_FOR_NEXT_UNFINISHED_AUTHORIZED_BLOCK'
    )
    current['current_review_gate'].update(
        status=current['status'],
        required_action=action,
        training_authorized='NOT_STARTED' in values and 'TRAINING' not in values,
        new_inference_authorized=evaluated < 10,
    )
    write_json(path, current)
    start, end = '<!-- PAIRED-SEED29-STATUS:START -->', '<!-- PAIRED-SEED29-STATUS:END -->'
    note = (
        f'{start}\nStatus: `{state["status"]}`. Verified training: {trained}/10; evaluations: {evaluated}/10.\n\n'
        'Authorized seed29: five R160 controls followed by five R160 + H/V flips, same strict-source folds, '
        'fixed epoch30/confidence0.50 and prediction-only crop OR alerts. One condition block per manual invocation, '
        'maximum five hours. No automatic partial-training retry/resume, next seed, threshold change or '
        'final-event access. '
        f'Next action: `{action}`. State: `{STATE.relative_to(ROOT)}`.\n{end}'
    )
    for name in ('yolov8_uav_execution_plan.md', 'yolov8_uav_phase11_individual_candidate_workflow.md'):
        document = path.parent / name
        text = document.read_text()
        if start not in text or end not in text:
            raise ValueError('Missing seed 29 continuity markers')
        before, rest = text.split(start, 1)
        _, after = rest.split(end, 1)
        document.write_text(before + note + after)


def write_progress(state):
    values = list(state['runs'].values())
    trained = sum(v in {'TRAINED', 'EVALUATING', 'COMPLETE'} for v in values)
    lines = [
        '# Estado R160 y R160 + flips — semilla 29',
        '',
        f"Estado: **{state['status']}**. Entrenamientos: **{trained}/10**. Evaluaciones: "
        f"**{values.count('COMPLETE')}/10**.",
        '',
        '| Modelo | Estado |',
        '|---|---|',
    ]
    lines += [f'| {key} | {value} |' for key, value in state['runs'].items()]
    if 'TRAINING' in values:
        lines += ['', (
            'Hay un entrenamiento iniciado sin finalización verificada. Comparte este estado; el comando '
            'no lo repetirá ni reanudará.'
        )]
    elif state['status'] != 'COMPLETE':
        lines += ['', (
            'Vuelve a lanzar el mismo comando cuando quieras completar el siguiente bloque pendiente. '
            'Máximo cinco horas por invocación.'
        )]
    if state.get('error'):
        lines += ['', state['error']]
    (OUTPUT / 'estado_es.md').write_text('\n'.join(lines) + '\n')


def execute(config, prep, audit, schedules, references, checked, deadline):
    from uavdamage.experiments.yolo import yolov8_uav_paired_seed29_runtime as rt
    from uavdamage.reporting import report_yolov8_uav_paired_seed29 as report
    expected_runs = {run_key(f['fold_id'], c) for c in CONDITIONS for f in prep['folds']}
    if STATE.exists():
        state = rt.read_json(STATE)
        rt.require(state['config_sha256'] == rt.sha256(CONFIG), 'Execution configuration changed')
    else:
        state = {'status': 'READY', 'config_sha256': rt.sha256(CONFIG),
                 'runs': {run_key(f['fold_id'], c): 'NOT_STARTED' for c in CONDITIONS for f in prep['folds']},
                 'blocks': {c: 'NOT_STARTED' for c in CONDITIONS}, 'invocations': 0,
                 'external_accesses': 0, 'final_event_source_reads': 0}
    rt.require(set(state['runs']) == expected_runs and set(state['blocks']) == set(CONDITIONS), 'Run scope changed')
    condition = choose_block(state)
    if condition is None:
        report.verify_completed_report()
        for c in CONDITIONS:
            for fold in prep['folds']:
                deadline.check()
                resolved = rt.resolved_config(config, fold, c)
                training = rt.verify_training(resolved, schedules[fold['fold_id']])
                rt.evaluate_run(config, fold, resolved, training, cached_only=True)
        logger.info(
            f"COMPLETE: all ten models and reports were already verified. {OUTPUT / 'resultado_es.md'}",
            extra={"flush": True},
        )
        return 0
    state.update(status='IN_PROGRESS', invocations=state['invocations']+1, active_run=None)
    state['blocks'][condition] = 'IN_PROGRESS'
    state.pop('error', None)

    def persist():
        write_json(STATE, state)
        synchronize_local_state(state)
        write_progress(state)

    try:
        persist()
        # A flips run requires an ACTUAL completed seed29 control, not just the seed17 argument template.
        paired_references = {}
        for fold in prep['folds']:
            fid = fold['fold_id']
            if condition == 'control':
                paired_references[fid] = references[fid]
            else:
                rt.require(
                    state['runs'][run_key(fid, 'control')] == 'COMPLETE', 'Complete paired seed29 control required'
                )
                resolved = rt.resolved_config(config, fold, 'control')
                training = rt.verify_training(resolved, schedules[fid])
                rt.assert_control_arguments(
                    training['resolved_training_arguments'],
                    references[fid]['training']['resolved_training_arguments'],
                )
                paired_references[fid] = rt.evaluate_run(config, fold, resolved, training, cached_only=True)
        for index, fold in enumerate(prep['folds'], 1):
            deadline.check()
            fid = fold['fold_id']; key = run_key(fid, condition)
            resolved = rt.resolved_config(config, fold, condition)
            output = ROOT / resolved['output_root']
            action = next_run_action(state['runs'][key], (output / 'training_complete.json').is_file())
            if action == 'REUSE_TRAINING':
                training = rt.verify_training(resolved, schedules[fid])
                rt.assert_control_arguments(
                    training['resolved_training_arguments'],
                    paired_references[fid]['training']['resolved_training_arguments'],
                )
                if state['runs'][key] == 'TRAINING':
                    state['runs'][key] = 'TRAINED'
                    persist()
                continue
            estimate = (paired_references[fid]['training']['timing']['total_wall_minutes']*60
                        * config['block_budget']['training_admission_multiplier']
                        + config['block_budget']['training_admission_extra_seconds'])
            if not deadline.can_start(estimate):
                logger.info('Too little time for another run. Evaluating completed models.', extra={"flush": True})
                break
            state['active_run'], state['runs'][key] = key, 'TRAINING'
            persist()
            output.mkdir(parents=True, exist_ok=True)
            write_json(output / 'resolved_config.json', resolved)
            logger.info(
                f'\nTRAINING {index}/5 — {condition}, seed 29, {fold["held_out_source"]}. '
                f'{deadline.remaining() / 60:.1f} minutes remaining.',
                extra={"flush": True},
            )
            rt.run_training(resolved, schedules[fid], paired_references[fid], checked, deadline.check)
            state['runs'][key] = 'TRAINED'
            persist()
        for index, fold in enumerate(prep['folds'], 1):
            deadline.check()
            fid = fold['fold_id']; key = run_key(fid, condition)
            status = state['runs'][key]
            if status == 'NOT_STARTED':
                continue
            if not deadline.can_start(config['block_budget']['minimum_seconds_before_evaluation']):
                raise BlockWindowEnd('Pending evaluations deferred to the next invocation.')
            resolved = rt.resolved_config(config, fold, condition)
            training = rt.verify_training(resolved, schedules[fid])
            # Never downgrade COMPLETE: corrupt completed artifacts must not be regenerated on a later invocation.
            if status != 'COMPLETE':
                state['active_run'], state['runs'][key] = key, 'EVALUATING'
                persist()
            logger.info(f'\nEVALUATION {index}/5 — {condition}, epoch 30, confidence 0.50.', extra={"flush": True})
            rt.evaluate_run(config, fold, resolved, training, cached_only=status == 'COMPLETE')
            state['runs'][key] = 'COMPLETE'
            persist()
        if not all(state['runs'][run_key(f['fold_id'], condition)] == 'COMPLETE' for f in prep['folds']):
            raise BlockWindowEnd('Completed models preserved. Some training runs have not started.')
        if not deadline.can_start(config['block_budget']['minimum_seconds_before_report']):
            raise BlockWindowEnd('Report generation from saved results is pending.')
        report.aggregate(config, prep, schedules, conditions=('control',) if condition == 'control' else CONDITIONS,
                         guard=deadline.check)
        state['blocks'][condition] = 'COMPLETE'
        state.update(status='COMPLETE' if condition == 'flips_hv' else 'CONTROL_BLOCK_COMPLETE', active_run=None)
        persist()
        filename = 'control_resultado_es.md' if condition == 'control' else 'resultado_es.md'
        logger.info(
            f'\nCOMPLETE: five training runs and five evaluations for {condition}, seed 29.\nReport: '
            f'{OUTPUT / filename}',
            extra={"flush": True},
        )
        logger.info('No other block will start automatically.' if condition == 'control' else
              'Comparison of seeds 17 and 29 complete. No more training will start.', extra={"flush": True})
        return 0
    except BlockWindowEnd as exc:
        state.update(status='PAUSED_BUDGET', error=str(exc))
        persist()
        logger.info(f'\nBLOCK PAUSED AT TIME LIMIT. Status: {OUTPUT / "estado_es.md"}', extra={"flush": True})
        return 75
    except BaseException as exc:
        state.update(status='STOPPED', error=f'{type(exc).__name__}: {exc}')
        persist()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--execute', action='store_true')
    group.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
        != 'miguel/uav-preprocessing'
    ):
        raise SystemExit('The active branch is not miguel/uav-preprocessing. No automatic branch change.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.worker:
        expires = float(os.environ.get('UAV_PAIRED29_BLOCK_DEADLINE', '0'))
        if not 0 < expires - time.time() <= HARD_LIMIT_SECONDS:
            raise SystemExit('The five-hour supervisor is required.')
        deadline = Deadline(expires)
        _platform.on_termination(
            lambda signum, frame: (_ for _ in ()).throw(BlockWindowEnd('Supervisor time limit reached.')),
        )
        from uavdamage.experiments.yolo import yolov8_uav_paired_seed29_runtime as rt

        config = rt.read_json(CONFIG)
        prep, audit, schedules, references, checked = rt.preflight(config, deadline.check)
        return execute(config, prep, audit, schedules, references, checked, deadline)
    with (OUTPUT / 'execution.lock').open('a+') as lock:
        try:
            _platform.lock_exclusive(lock)
        except BlockingIOError:
            raise SystemExit('This experiment is already running in another terminal.')
        if not args.execute:
            from uavdamage.experiments.yolo import yolov8_uav_paired_seed29_runtime as rt

            rt.preflight(rt.read_json(CONFIG))
            logger.info(
                'PASS: both seed 29 models checked. No model loading, training or inference.', extra={"flush": True}
            )
            return 0
        started = time.time()
        env = dict(
            os.environ, UAV_PAIRED29_BLOCK_DEADLINE=str(started + HARD_LIMIT_SECONDS - STOP_RESERVE_SECONDS)
        )
        try:
            result = supervise(
                [sys.executable, '-m', 'uavdamage.experiments.yolo.run_yolov8_uav_paired_seed29', '--worker'],
                env,
            )
        except KeyboardInterrupt:
            result = 130
        write_json(
            OUTPUT / 'last_invocation.json',
            {
                'started_at_unix': started,
                'elapsed_seconds': time.time() - started,
                'maximum_wall_seconds': HARD_LIMIT_SECONDS,
                'exit_code': result,
                'next_block_started': False,
            },
        )
        if result != 0 and STATE.exists():
            state = json.loads(STATE.read_text())
            if state['status'] == 'IN_PROGRESS':
                state.update(
                    status='PAUSED_BUDGET' if result == 75 else 'STOPPED',
                    error='The supervisor stopped the process. Artifacts preserved. Partial runs will not be retried.',
                )
                write_json(STATE, state)
                synchronize_local_state(state)
                write_progress(state)
            logger.info(f'Status: {OUTPUT / "estado_es.md"}', extra={"flush": True})
        return result


if __name__ == '__main__':
    raise SystemExit(main())
