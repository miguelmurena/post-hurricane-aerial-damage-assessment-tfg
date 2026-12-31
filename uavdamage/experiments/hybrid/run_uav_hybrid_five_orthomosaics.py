"""Manual completion of four missing DINO folds; no automatic repetition."""
from __future__ import annotations

import argparse
from datetime import datetime
import signal
import sys
import time
from zoneinfo import ZoneInfo

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.hybrid import uav_hybrid_five_orthomosaics as experiment
from uavdamage.experiments.hybrid.run_uav_hybrid_single import offline_execution

logger = get_logger(__name__)


def now():
    return datetime.now(ZoneInfo("Europe/Madrid")).isoformat()


def state_gate(c, *, running=False):
    config = c
    state = experiment.read_json(experiment.STATE)
    gate = state.get(experiment.NAMESPACE, {})
    experiment.require(
        state['current_candidate']['candidate_id'] == config['experiment_id']
        and gate.get('preparation_authorized') is True,
        "This is not the current prepared block.",
    )
    experiment.require(
        gate.get('assistant_scientific_execution_authorized') is False
        and gate.get('final_event_access_authorized') is False,
        "Manual/final-event scope changed",
    )
    experiment.require(
        gate.get('config_sha256') == experiment.sha256(experiment.CONFIG)
        and gate.get('planned_dino_folds') == experiment.planned_folds(config),
        "Launch scope changed",
    )
    experiment.require(
        gate.get('status') == ('RUNNING_MANUAL' if running else 'PREPARED_NOT_STARTED'),
        "Previous or partial launch found. Keep the files.",
    )
    if not running:
        experiment.require(gate.get('manual_launch_available') is True, "Manual launch consumed")


def progress(status, **details):
    state = experiment.read_json(experiment.STATE)
    gate = state[experiment.NAMESPACE]
    gate.update(status=status, manual_launch_available=False, updated_on=now())
    gate.setdefault('progress', []).append({'status': status, 'updated_on': now(), **details})
    next_action = (
        'Review complete3242-building, five-source comparison; no further experiment.'
        if status == 'COMPLETED_REVIEW_PENDING'
        else 'Review partial outputs; no retry/resume.'
        if status == 'PARTIAL_REQUIRES_REVIEW'
        else 'Continue only the four manually launched missing DINO source folds.'
    )
    gate['next_action'] = next_action
    state['status'] = 'HYBRID_FIVE_ORTHO_' + status
    state['current_candidate']['status'] = state['current_review_gate']['status'] = status
    state['current_review_gate']['manual_launch_available'] = False
    state['current_review_gate']['required_action'] = next_action
    experiment.write_json(experiment.STATE, state)
    experiment.write_json(experiment.OUT / 'status.json', {'status': status, 'updated_on': now(), **details})
    for name in ('yolov8_uav_execution_plan.md', 'yolov8_uav_phase11_individual_candidate_workflow.md'):
        p = experiment.STATE.parent / name
        p.write_text(
            f"## Five-source4+1 progress — {now()}\n\n{status}: {details}\n{next_action} Scientific PENDING; "
            f"Laura sealed.\n\n"
            + p.read_text()
        )


def preflight(c):
    config = c
    state_gate(config)
    experiment.require(not (experiment.OUT/'launch_all.json').exists() and not (experiment.OUT/'models').exists()
                       and not (experiment.OUT/'logs/all.log').exists(), "Previous/partial files; no overwrite/resume")
    with experiment.runtime():experiment.ft.space_check(config,'dinov3',4)


def verify_completed(c, folds, targets):
    config = c
    receipt = experiment.read_json(experiment.OUT / 'batch_complete.json')
    experiment.require(
        receipt['config_sha256'] == experiment.sha256(experiment.CONFIG), "Completed batch config changed"
    )
    expected = experiment.planned_folds(config)
    experiment.require(set(receipt['model_receipts']) == set(expected), "Four-fold receipt scope changed")
    for fid in expected:
        experiment.require(
            receipt['model_receipts'][fid]
            == experiment.sha256(experiment.OUT / 'models/dinov3' / fid / 'complete.json'),
            "Completed model receipt changed",
        )
    report = experiment.comparison(config, folds, targets)
    experiment.require(
        'dinov3' in experiment.read_json(experiment.OUT / 'comparison.json')['models'],
        "DINO whole-set coverage incomplete",
    )
    return report


def run_all(c, folds, targets):
    config = c
    preflight(config)
    experiment.write_json(
        experiment.OUT / 'launch_all.json',
        {
            'launched_on': now(),
            'config_sha256': experiment.sha256(experiment.CONFIG),
            'planned_dino_folds': experiment.planned_folds(config),
            'assistant_execution': False,
            'authorization_evidence': config['authorization']['evidence'],
        },
    )
    from uavdamage.experiments.classification.run_uav_pretrained_model_screen import Tee

    logs = experiment.OUT / 'logs'
    logs.mkdir(exist_ok=True)
    started = time.perf_counter()
    with (logs / 'all.log').open('x') as log:
        previous = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
        try:
            progress('RUNNING_MANUAL', trainings=4, epochs=120)
            logger.info(
                'Five orthomosaics. Only four DINO runs of 30 epochs remain. YOLO, MobileNet and Kennedy '
                'will not repeat.',
                extra={"flush": True},
            )
            for f in folds[1:]:
                state_gate(config, running=True)
                experiment.registration_check(config)
                fid = f['info']['fold_id']
                progress('RUNNING_MANUAL', fold=fid, stage='dinov3')
                with experiment.runtime():
                    experiment.ft.run_fold(config, 'dinov3', f, targets, lambda: state_gate(config, running=True))
            report = experiment.comparison(config, folds, targets)
            experiment.write_json(
                experiment.OUT / 'batch_complete.json',
                {
                    'completed_on': now(),
                    'config_sha256': experiment.sha256(experiment.CONFIG),
                    'model_receipts': {
                        fid: experiment.sha256(experiment.OUT / 'models/dinov3' / fid / 'complete.json')
                        for fid in experiment.planned_folds(config)
                    },
                    'new_dino_trainings': 4,
                    'new_epochs': 120,
                    'evaluation_buildings': 3242,
                    'wall_seconds': time.perf_counter() - started,
                    'report': str(report),
                    'scientific_decision': 'PENDING',
                },
            )
            verify_completed(config, folds, targets)
            progress('COMPLETED_REVIEW_PENDING', report=str(report))
            logger.info(f'COMPLETE: five orthomosaics, 3,242 buildings. Report: {report}', extra={"flush": True})
        except BaseException as error:
            progress('PARTIAL_REQUIRES_REVIEW', error=f'{type(error).__name__}: {error}')
            logger.error(f'STOPPED: {error}. Keep the files. Do not repeat the command.', extra={"flush": True})
            raise
        finally:
            sys.stdout, sys.stderr = previous


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            'Complete the five-orthomosaic evaluation using four training sources and one evaluation '
            'source per round'
        )
    )
    parser.add_argument('action', choices=('prepare', 'verify', 'all'))
    action = parser.parse_args(argv).action
    experiment_config = experiment.load_config()
    experiment.ft.classifier.branch_check()
    experiment.OUT.mkdir(parents=True, exist_ok=True)
    with (experiment.OUT / 'execution.lock').open('a+') as lock, offline_execution():
        try:
            _platform.lock_exclusive(lock)
        except BlockingIOError:
            raise RuntimeError('A comparison is already running.') from None
        if action == 'prepare':
            experiment.prepare(experiment_config)
            folds, targets, _ = experiment.registration_check(experiment_config)
            report = experiment.comparison(experiment_config, folds, targets)
            logger.info(
                f'READY: all 3,242 buildings. Four DINO runs pending. No new training or inference. Report: {report}'
            )
            return
        folds, targets, _ = experiment.registration_check(experiment_config)
        if (experiment.OUT / 'batch_complete.json').exists():
            report = verify_completed(experiment_config, folds, targets)
            logger.info(f'ALREADY COMPLETE: offline review without retraining. Report: {report}')
        elif action == 'all':
            run_all(experiment_config, folds, targets)
        else:
            report = experiment.comparison(experiment_config, folds, targets)
            logger.info(
                f'VERIFIED: setup and completed results available. Overall DINO results pending. Report: {report}'
            )


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt('Interrupted. Keep the files.')))
    try:main()
    except (Exception,KeyboardInterrupt) as error:
        logger.error(f'STOPPED: {error}\nKeep the files for review.', extra={"stderr": True});sys.exit(1)
