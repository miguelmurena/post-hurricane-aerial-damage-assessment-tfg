"""One authorized fixed-rule evaluation using saved five-source predictions."""
from __future__ import annotations

import argparse

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.hybrid.hybrid_evaluation import CachedEvaluation, read, require, write

logger = get_logger(__name__)

CONFIG = ROOT / 'configs/uav_hybrid_severe_union_seed17.json'
STATE = ROOT / 'outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json'
OUT = ROOT / 'outputs/local_context/uav_hybrid_severe_union_seed17'
EXPERIMENT = 'UAV-HYBRID-SEVERE-UNION-R160-S17'
NAMESPACE = 'hybrid_severe_union_seed17'
SOURCE_FILES = [
    'configs/uav_hybrid_severe_union_seed17.json',
    'uavdamage/experiments/hybrid/uav_hybrid_severe_union.py',
    'tests/test_uav_hybrid_severe_union.py',
    'docs/preprocessing/uav_hybrid_severe_union_seed17.md',
    'uavdamage/experiments/hybrid/hybrid_evaluation.py',
]


def validate_rule(spec):
    require(
        spec['experiment_id'] == EXPERIMENT and spec['rule'] == 'mobilenet_unless_mobile_safe_and_yolo_severe',
        'Changed rule',
    )


def decide(yolo, mobile, probabilities):
    return mobile < 2 and yolo >= 2, {}


RULE = CachedEvaluation(
    name="severe_union", experiment=EXPERIMENT, config=CONFIG, state=STATE, output=OUT,
    namespace=NAMESPACE, sources=SOURCE_FILES, evidence='vale vamos a probar eso',
    label="Fixed severe union", title='# Regla conjunta YOLO + MobileNet',
    description='MobileNet salvo que diga sin daño/leve y YOLO grave/destruido; entonces conservar clase de YOLO.',
    limitation='No hay presupuesto acordado de falsas alarmas; no se adopta automáticamente. Laura aislado.',
    validate_rule=validate_rule, decide=decide,
)
fuse_proposals = RULE.fuse_proposals
fuse_records = RULE.fuse_records
evaluate = RULE.evaluate
verify_outputs = RULE.verify_outputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['evaluate', 'verify'])
    action = parser.parse_args().action
    try:
        path = evaluate() if action == 'evaluate' else verify_outputs()
        logger.info(f'COMPLETE: combined rule, five orthomosaics, 3,242 buildings. Report: {path}')
    except BaseException:
        if action == 'evaluate' and (OUT / 'launch.json').exists() and not (OUT / 'complete.json').exists():
            state = read(STATE)
            state[NAMESPACE].update(status='PARTIAL_REQUIRES_REVIEW', cached_evaluation_available=False)
            state['status'] = 'HYBRID_SEVERE_UNION_PARTIAL_REQUIRES_REVIEW'
            state['current_candidate']['status'] = state['current_review_gate']['status'] = 'PARTIAL_REQUIRES_REVIEW'
            write(STATE, state)
        raise
