"""Manual completion of four missing DINO folds; no automatic repetition."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import signal
import sys
import time
from zoneinfo import ZoneInfo

from uavdamage.experiments.hybrid import uav_hybrid_five_orthomosaics as experiment
from uavdamage.experiments.hybrid.run_uav_hybrid_single import offline_execution


def now():
    return datetime.now(ZoneInfo("Europe/Madrid")).isoformat()


def state_gate(c, *, running=False):
    state=experiment.read_json(experiment.STATE); gate=state.get(experiment.NAMESPACE,{})
    experiment.require(state['current_candidate']['candidate_id']==c['experiment_id'] and gate.get('preparation_authorized') is True, "Este no es el bloque preparado actual.")
    experiment.require(gate.get('assistant_scientific_execution_authorized') is False and gate.get('final_event_access_authorized') is False, "Manual/final-event scope changed")
    experiment.require(gate.get('config_sha256')==experiment.sha256(experiment.CONFIG) and gate.get('planned_dino_folds')==experiment.planned_folds(c), "Launch scope changed")
    experiment.require(gate.get('status')==('RUNNING_MANUAL' if running else 'PREPARED_NOT_STARTED'), "Lanzamiento previo/parcial; conserva archivos.")
    if not running:experiment.require(gate.get('manual_launch_available') is True, "Manual launch consumed")


def progress(status, **details):
    state=experiment.read_json(experiment.STATE);gate=state[experiment.NAMESPACE]
    gate.update(status=status,manual_launch_available=False,updated_on=now())
    gate.setdefault('progress',[]).append({'status':status,'updated_on':now(),**details})
    next_action=('Review complete3242-building, five-source comparison; no further experiment.' if status=='COMPLETED_REVIEW_PENDING'
                 else 'Review partial outputs; no retry/resume.' if status=='PARTIAL_REQUIRES_REVIEW'
                 else 'Continue only the four manually launched missing DINO source folds.')
    gate['next_action']=next_action;state['status']='HYBRID_FIVE_ORTHO_'+status
    state['current_candidate']['status']=state['current_review_gate']['status']=status
    state['current_review_gate']['manual_launch_available']=False
    state['current_review_gate']['required_action']=next_action
    experiment.write_json(experiment.STATE,state)
    experiment.write_json(experiment.OUT/'status.json',{'status':status,'updated_on':now(),**details})
    for name in ('yolov8_uav_execution_plan.md','yolov8_uav_phase11_individual_candidate_workflow.md'):
        p=experiment.STATE.parent/name;p.write_text(f"## Five-source4+1 progress — {now()}\n\n{status}: {details}\n{next_action} Scientific PENDING; Laura sealed.\n\n"+p.read_text())


def preflight(c):
    state_gate(c)
    experiment.require(not (experiment.OUT/'launch_all.json').exists() and not (experiment.OUT/'models').exists()
                       and not (experiment.OUT/'logs/all.log').exists(), "Previous/partial files; no overwrite/resume")
    with experiment.runtime():experiment.ft.space_check(c,'dinov3',4)


def verify_completed(c,folds,targets):
    receipt=experiment.read_json(experiment.OUT/'batch_complete.json')
    experiment.require(receipt['config_sha256']==experiment.sha256(experiment.CONFIG), "Completed batch config changed")
    expected=experiment.planned_folds(c)
    experiment.require(set(receipt['model_receipts'])==set(expected), "Four-fold receipt scope changed")
    for fid in expected:
        experiment.require(receipt['model_receipts'][fid]==experiment.sha256(experiment.OUT/'models/dinov3'/fid/'complete.json'), "Completed model receipt changed")
    report=experiment.comparison(c,folds,targets)
    experiment.require('dinov3' in experiment.read_json(experiment.OUT/'comparison.json')['models'], "DINO whole-set coverage incomplete")
    return report


def run_all(c,folds,targets):
    preflight(c)
    experiment.write_json(experiment.OUT/'launch_all.json',{'launched_on':now(),'config_sha256':experiment.sha256(experiment.CONFIG),
        'planned_dino_folds':experiment.planned_folds(c),'assistant_execution':False,'authorization_evidence':c['authorization']['evidence']})
    from uavdamage.experiments.classification.run_uav_pretrained_model_screen import Tee
    logs=experiment.OUT/'logs';logs.mkdir(exist_ok=True);started=time.perf_counter()
    with (logs/'all.log').open('x') as log:
        previous=sys.stdout,sys.stderr;sys.stdout,sys.stderr=Tee(sys.stdout,log),Tee(sys.stderr,log)
        try:
            progress('RUNNING_MANUAL',trainings=4,epochs=120)
            print('Cinco ortomosaicos: solo faltan cuatro DINO,30 épocas cada uno. YOLO, MobileNet y Kennedy no se repiten.',flush=True)
            for f in folds[1:]:
                state_gate(c,running=True);experiment.registration_check(c)
                fid=f['info']['fold_id'];progress('RUNNING_MANUAL',fold=fid,stage='dinov3')
                with experiment.runtime():experiment.ft.run_fold(c,'dinov3',f,targets,lambda:state_gate(c,running=True))
            report=experiment.comparison(c,folds,targets)
            experiment.write_json(experiment.OUT/'batch_complete.json',{'completed_on':now(),'config_sha256':experiment.sha256(experiment.CONFIG),
                'model_receipts':{fid:experiment.sha256(experiment.OUT/'models/dinov3'/fid/'complete.json') for fid in experiment.planned_folds(c)},
                'new_dino_trainings':4,'new_epochs':120,'evaluation_buildings':3242,'wall_seconds':time.perf_counter()-started,
                'report':str(report),'scientific_decision':'PENDING'})
            verify_completed(c,folds,targets);progress('COMPLETED_REVIEW_PENDING',report=str(report))
            print(f'TERMINADO: cinco ortomosaicos,3.242 edificios. Informe: {report}',flush=True)
        except BaseException as error:
            progress('PARTIAL_REQUIRES_REVIEW',error=f'{type(error).__name__}: {error}')
            print(f'DETENIDO: {error}. Conserva archivos; no repitas el comando.',flush=True);raise
        finally:sys.stdout,sys.stderr=previous


def main(argv=None):
    parser=argparse.ArgumentParser(description='Completar evaluación de cinco ortomosaicos, cuatro TRAIN/uno evaluación en cada ronda')
    parser.add_argument('action',choices=('prepare','verify','all'));action=parser.parse_args(argv).action
    c=experiment.load_config();experiment.ft.classifier.branch_check();experiment.OUT.mkdir(parents=True,exist_ok=True)
    with (experiment.OUT/'execution.lock').open('a+') as lock,offline_execution():
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Ya hay una comparación en marcha.') from None
        if action=='prepare':
            experiment.prepare(c);folds,targets,_=experiment.registration_check(c)
            report=experiment.comparison(c,folds,targets)
            print(f'PREPARADO: conjunto completo3.242 edificios; cuatro DINO pendientes; cero nuevos entrenamientos/inferencias. Informe: {report}')
            return
        folds,targets,_=experiment.registration_check(c)
        if (experiment.OUT/'batch_complete.json').exists():
            report=verify_completed(c,folds,targets);print(f'YA COMPLETO: revisión offline; no se repite entrenamiento. Informe: {report}')
        elif action=='all':run_all(c,folds,targets)
        else:
            report=experiment.comparison(c,folds,targets);print(f'VERIFICADO: preparación y resultados completos disponibles; DINO global pendiente. Informe: {report}')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt('Interrumpido; conserva archivos')))
    try:main()
    except (Exception,KeyboardInterrupt) as error:
        print(f'DETENIDO: {error}\nConserva archivos para revisión.',file=sys.stderr);sys.exit(1)
