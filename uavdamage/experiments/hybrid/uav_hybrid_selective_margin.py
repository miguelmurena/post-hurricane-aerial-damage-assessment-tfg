"""One authorized fixed-rule evaluation using saved five-source predictions."""
from __future__ import annotations

import argparse
import math
from decimal import Decimal

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.hybrid.hybrid_evaluation import CachedEvaluation, read, require, write

logger = get_logger(__name__)

CONFIG = ROOT / 'configs/uav_hybrid_selective_margin_seed17.json'
STATE = ROOT / 'outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json'
OUT = ROOT / 'outputs/local_context/uav_hybrid_selective_margin_seed17'
EXPERIMENT = 'UAV-HYBRID-SELECTIVE-MARGIN020-R160-S17'
NAMESPACE = 'hybrid_selective_margin_seed17'
SOURCE_FILES = [
    'configs/uav_hybrid_selective_margin_seed17.json',
    'uavdamage/experiments/hybrid/uav_hybrid_selective_margin.py',
    'tests/test_uav_hybrid_selective_margin.py',
    'docs/preprocessing/uav_hybrid_selective_margin_seed17.md',
    'uavdamage/experiments/hybrid/hybrid_evaluation.py',
]


def validate_rule(spec):
    require(spec['experiment_id'] == EXPERIMENT and spec['rule'] == 'mobilenet_minor_yolo_severe_margin_le_020' and
            spec['probability_margin'] == 0.20 and spec['eligible_mobilenet_class'] == 1, 'Changed rule')


def decide(yolo, mobile, probabilities):
    require(isinstance(probabilities, list) and len(probabilities) == 4 and
            all(isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p) and 0 <= p <= 1
                for p in probabilities) and math.isclose(sum(probabilities), 1, abs_tol=1e-6),
            'Invalid MobileNet probability distribution')
    require(mobile == max(range(4), key=lambda i: probabilities[i]), 'MobileNet class does not match probabilities')
    margin = Decimal(str(probabilities[1])) - Decimal(str(probabilities[yolo])) if mobile == 1 and yolo >= 2 else None
    override = margin is not None and margin <= Decimal('0.20')
    return override, {"mobile_minor_minus_yolo_class_probability": float(margin) if margin is not None else None}


def objectives(candidate, summaries):
    success = {
        'macro_f1_exceeds_both': candidate['macro_f1']
        > max(summaries[n]['pooled']['macro_f1'] for n in ['yolov8n', 'mobilenet']),
        'severe_recall_exceeds_both': candidate['combined_major_destroyed_recall']
        > max(summaries[n]['pooled']['combined_major_destroyed_recall'] for n in ['yolov8n', 'mobilenet']),
    }
    success['both_objectives_met'] = all(success.values())
    return success


RULE = CachedEvaluation(
    name="selective_margin", experiment=EXPERIMENT, config=CONFIG, state=STATE, output=OUT,
    namespace=NAMESPACE, sources=SOURCE_FILES, evidence='vale, prueba eso',
    label="Selective margin 0.20", title='# Combinación selectiva YOLO + MobileNet, margen 0,20',
    description=(
        'Solo corregir daño leve de MobileNet con grave/destruido de YOLO si p(leve) − p(clase de YOLO) '
        '≤ 0,20.'
    ),
    limitation='Margen 0,20 congelado antes de evaluar; ningún otro margen calculado. Laura aislado.',
    validate_rule=validate_rule, decide=decide, objectives=objectives,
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
        logger.info(f'COMPLETE: selective combination at 0.20, five orthomosaics, 3,242 buildings. Report: {path}')
    except BaseException:
        if action == 'evaluate' and (OUT / 'launch.json').exists() and not (OUT / 'complete.json').exists():
            state = read(STATE)
            state[NAMESPACE].update(status='PARTIAL_REQUIRES_REVIEW', cached_evaluation_available=False)
            state['status'] = 'HYBRID_SELECTIVE_MARGIN_PARTIAL_REQUIRES_REVIEW'
            state['current_candidate']['status'] = state['current_review_gate']['status'] = 'PARTIAL_REQUIRES_REVIEW'
            write(STATE, state)
        raise
