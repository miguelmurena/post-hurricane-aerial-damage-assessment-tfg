"""One authorized fixed-rule evaluation using saved five-source predictions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT

logger = get_logger(__name__)

NAMES = ['no damage', 'minor damage', 'major damage', 'destroyed']


def require(condition, message):
    """Raise RuntimeError with the supplied message if an evaluation prerequisite fails."""
    if not condition:
        raise RuntimeError(message)


def read(path):
    """Decode a cached JSON record from disk."""
    return json.loads(path.read_text())


def write(path, value):
    """Create missing directories and save an indented JSON record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha256(path):
    """Stream a cached artifact and return its hexadecimal digest."""
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fuse_proposals(yolo, mobile, decide):
    """Only prediction class/identity/score enter decisions; no target matching."""
    require(len(yolo) == len(mobile), 'Unpaired proposal counts')
    indexes = [p['proposal_index'] for p in mobile]
    require(set(indexes) == set(range(len(yolo))) and len(set(indexes)) == len(indexes), 'Unpaired proposal identities')
    result = []
    for prediction in mobile:
        index = prediction['proposal_index']; original = yolo[index]
        require(original['confidence'] == prediction['confidence'], 'Unpaired localization confidence')
        a, b = original['class_id'], prediction['class_id']
        require(a in range(4) and b in range(4), 'Invalid damage class')
        override, details = decide(a, b, prediction.get("probabilities"))
        fused = deepcopy(prediction)
        # A discrete override is not a calibrated four-class probability.
        if 'probabilities' in fused:
            fused['upstream_mobilenet_probabilities'] = fused.pop('probabilities')
        if 'classifier_probability' in fused:
            fused['upstream_mobilenet_probability'] = fused.pop('classifier_probability')
        fused.update(class_id=a if override else b, label=NAMES[a if override else b],
                     yolo_class_id=a, mobilenet_class_id=b, overridden_by_yolo=override, **details)
        result.append(fused)
    return result


def fuse_records(yolo, mobile, decide):
    """Pair buildings by sample ID and combine their proposals after validating target metadata."""
    require(len({r['sample_id'] for r in yolo}) == len(yolo), 'Duplicate YOLO building')
    require(len({r['sample_id'] for r in mobile}) == len(mobile), 'Duplicate MobileNet building')
    originals = {r['sample_id']: r for r in yolo}
    require(set(originals) == {r['sample_id'] for r in mobile}, 'Unpaired building population')
    result = []
    for row in mobile:
        source = originals[row['sample_id']]
        require(all(row[k] == source[k] for k in ['true_class_id', 'source_file', 'event', 'imagery_modality']),
                'Unpaired evaluation metadata')
        eligible_scores = [p['confidence'] for p in row['predictions'] if p['confidence'] >= .5]
        require(len(set(eligible_scores)) == len(eligible_scores), 'Tied localization scores require review')
        for prediction in row['predictions']:
            original = source['predictions'][prediction['proposal_index']]
            require(all(original[k] == prediction[k] for k in ['mask_iou_ignore', 'mask_iou_raw',
                    'background_iou_ignore', 'dice_ignore']), 'Unpaired proposal geometry')
        fused = deepcopy(row)
        fused['predictions'] = fuse_proposals(source['predictions'], row['predictions'], decide)
        result.append(fused)
    return result


def verify_pins(pins):
    """Reject changed files and paths outside the permitted development scope."""
    for filename, expected in pins.items():
        path = (ROOT / filename).resolve()
        require(path.is_relative_to(ROOT) and 'Laura' not in filename, 'Input outside local development scope')
        require(sha256(path) == expected, 'Changed pinned artifact: ' + filename)


@dataclass(frozen=True)
class CachedEvaluation:
    """A fixed prediction rule and its independent registration, outputs and review gate."""

    name: str
    experiment: str
    config: Path
    state: Path
    output: Path
    namespace: str
    sources: list[str]
    evidence: str
    label: str
    title: str
    description: str
    limitation: str
    validate_rule: Callable
    decide: Callable
    objectives: Callable | None = None

    def fuse_proposals(self, yolo, mobile):
        """Apply this experiment's classification rule to matched proposal pairs."""
        return fuse_proposals(yolo, mobile, self.decide)

    def fuse_records(self, yolo, mobile):
        """Combine cached detections only after checking building and proposal identities."""
        return fuse_records(yolo, mobile, self.decide)

    def verify_outputs(self):
        """Check the completion record and pinned files before reusing cached results."""
        receipt = read(self.output / 'complete.json')
        require(receipt['config_sha256'] == sha256(self.config), 'Completed config changed')
        verify_pins(read(self.output / 'registration.json')['sources'])
        verify_pins(read(self.config)['input_pins'])
        for filename, expected in receipt['artifacts'].items():
            require(sha256(self.output / filename) == expected, 'Completed output changed: ' + filename)
        return self.output / 'resultado_es.md'


    def visuals(self, c, folds, targets, systems, baseline):
        """Render examples from saved detections without rerunning the models."""
        config = c
        from PIL import Image, ImageDraw
        lookup = {name: {r['sample_id']: r for r in rows} for name, rows in systems.items()}
        count = 0
        for fold in folds:
            fid = fold['info']['fold_id']
            ids = baseline.read_json(baseline.OUT / 'folds' / fid / 'registration.json')['representatives']
            rows = {r['sample_id']: r for r in fold['val']}
            sheet = Image.new('RGB', (800, 210 * len(ids) + 30), 'white'); draw = ImageDraw.Draw(sheet)
            draw.text(
                (5, 5),
                'Classes: 0 no damage; 1 minor; 2 major; 3 destroyed. Identical masks, changed labels.',
                fill='black',
            )
            for k, sid in enumerate(ids):
                row = rows[sid]
                raw = baseline.ft.hybrid.read_instances(baseline.ft.cache_root(config, fold) / 'segmentation', sid)
                _, target, _ = baseline.ft.hybrid.common.load_supervision(row, fold['manifest'], targets[sid])
                panels = []
                for name in systems:
                    labels_by_index = {i if name == 'yolov8n' else p['proposal_index']: p['class_id']
                                       for i, p in enumerate(lookup[name][sid]['predictions'])}
                    predicted = [{**p, 'class_id': labels_by_index[i]} for i, p in enumerate(raw)]
                    path = self.output / 'visuals' / fid / f'{sid}_{name}.png'
                    baseline.ft.hybrid.common.save_visual(row, fold['manifest'], target, predicted, path)
                    with Image.open(path) as panel:
                        panels.append(panel.copy())
                y = 30 + k * 210
                draw.text((5, y), f'{sid[:12]} | true class {row["class_id"]}', fill='black')
                labels = ['RGB', 'Ground truth', 'YOLO', 'MobileNet', self.label]
                for i, label in enumerate(labels):
                    draw.text((i * 160 + 3, y + 17), label, fill='black')
                    if i < 2:
                        panel = panels[0].crop((i * 160, 40, (i + 1) * 160, 200))
                    else:
                        panel = panels[i - 2].crop((320, 40, 480, 200))
                    sheet.paste(panel, (i * 160, y + 40))
                count += 1
            sheet.save(self.output / 'visuals' / f'{fid}_paired.png')
        return count


    def _check_geometry(self, candidate, summaries):
        """Reject any change to the original detector geometry or coverage."""
        geometry = [
            'building_coverage',
            'missed_building_rate',
            'matched_targets',
            'missed_targets',
            'unmatched_predictions',
            'ignore_aware_mean_iou',
            'ignore_aware_foreground_mean_iou',
            'ignore_aware_dice',
        ]
        require(
            all(candidate[k] == summaries['yolov8n']['pooled'][k] for k in geometry),
            'Unexpected geometry change',
        )

    def _metric_deltas(self, candidate, summaries):
        """Compute paired changes in the pooled metrics against both component models."""
        deltas = {}
        for name in ['yolov8n', 'mobilenet']:
            a = summaries[name]['pooled']
            deltas[name] = {
                key: candidate[key] - a[key]
                for key in [
                    'macro_f1',
                    'weighted_f1',
                    'balanced_accuracy',
                    'combined_major_destroyed_recall',
                    'severe_false_negatives',
                    'severe_false_positive_alerts_total',
                ]
            }
        return deltas

    def _write_summary(self, summaries, objectives):
        """Write the Spanish comparison table and interpretation limits to the local report."""
        lines = [
            self.title,
            '',
            'Cinco ortomosaicos, 3.242 edificios, mismas predicciones 4+1/semilla17/época30.',
            self.description,
            '',
            '| Sistema | Macro F1 global | Recall grave | Graves no reconocidos | Falsas alertas graves |',
            '|---|---:|---:|---:|---:|',
        ]
        for name, summary in summaries.items():
            p = summary['pooled']
            lines.append(
                f'| {name} | {p["macro_f1"]:.4f} | {p["combined_major_destroyed_recall"]:.4f} | '
                f'{p["severe_false_negatives"]} | {p["severe_false_positive_alerts_total"]} |'
            )
        lines += [
            '',
            *objectives,
            ('Mismo recall con correspondencia de máscara; no se sustituye por una alerta binaria por recorte.'),
            'Omisiones y detecciones extra incluidas. Máscaras, cobertura y umbrales idénticos.',
            'Decisión PENDING: prueba exploratoria sobre fuentes de desarrollo conocidas y una semilla.',
            self.limitation,
            'No se entrena ni ejecuta ningún modelo. Métricas completas por '
            'clase/fuente/evento/modalidad en comparison.json.',
        ]
        (self.output / 'resultado_es.md').write_text('\n'.join(lines) + '\n')

    def evaluate(self):
        """Verify the cached baselines, apply the fusion rule and save the comparison."""
        require(subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
                == 'miguel/uav-preprocessing', 'Unexpected branch; do not switch')
        spec = read(self.config)
        self.validate_rule(spec)
        require(
            spec['authorization']['assistant_cached_evaluation'] is True
            and all(
                spec['authorization'][k] is False
                for k in ['training', 'inference', 'final_event', 'external_services']
            ),
            'Scope changed',
        )
        require(ROOT / spec['local_output_root'] == self.output, 'Independent local output required')
        verify_pins(spec['input_pins'])
        if (self.output / 'complete.json').exists():
            return self.verify_outputs()
        require(not (self.output / 'launch.json').exists(), 'Partial execution preserved; no automatic retry')
        state = read(self.state); gate = state[self.namespace]
        require(
            state['current_candidate']['candidate_id'] == self.experiment
            and gate['status'] == 'PREPARED_NOT_STARTED'
            and gate['cached_evaluation_available']
            and gate['config_sha256'] == sha256(self.config),
            'Cached authorization unavailable',
        )
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / 'execution.lock').open('a+') as lock:
            _platform.lock_exclusive(lock)
            require(not (self.output / 'launch.json').exists(), 'Concurrent/partial execution')
            write(
                self.output / 'registration.json',
                {'sources': {name: sha256(ROOT / name) for name in self.sources}, 'input_pins': spec['input_pins']},
            )
            started = time.perf_counter()
            write(self.output / 'launch.json', {'launched_on': datetime.now(ZoneInfo('Europe/Madrid')).isoformat(),
                                      'authorization_evidence': self.evidence, 'config_sha256': sha256(self.config),
                                      'training': False, 'inference': False, 'cached_evaluation_only': True})
            gate.update(status='RUNNING_CACHED', cached_evaluation_available=False)
            state['status'] = f'HYBRID_{self.name.upper()}_RUNNING_CACHED'
            state['current_candidate']['status'] = state['current_review_gate']['status'] = 'RUNNING_CACHED'
            write(self.state, state)
            from uavdamage.experiments.hybrid import uav_hybrid_five_orthomosaics as baseline
            from uavdamage.experiments.hybrid.run_uav_hybrid_single import offline_execution
            with offline_execution(), baseline.no_model_execution():
                logger.info('Verifying saved five-source inputs; models cannot run.', extra={"flush": True})
                experiment_config = baseline.load_config()
                folds, targets, registration = baseline.registration_check(experiment_config)
                yolo, mobile = [], []
                for fold in folds:
                    fid = fold['info']['fold_id']
                    yolo.extend(read(baseline.OUT / 'folds' / fid / 'reference_predictions.json'))
                    current, _ = baseline.verify_result(experiment_config, 'mobilenet', fold, targets)
                    mobile.extend(current)
                require(len(yolo) == len(mobile) == 3242, 'Incomplete whole-set population')
                previous = read(ROOT / spec['baseline_comparison'])
                systems = {'yolov8n': yolo, 'mobilenet': mobile}
                summaries = {
                    name: baseline.ft.hybrid.common.grouped_metrics(rows, experiment_config)
                    for name, rows in systems.items()
                }
                for name in systems:
                    for key in ['pooled', 'source_file', 'event', 'imagery_modality', 'equal_source_macro_f1']:
                        require(
                            summaries[name][key] == previous['models'][name][key],
                            'Baseline changed: ' + name + '/' + key,
                        )
                logger.info('Baselines reproduced; applying one prediction-only rule.', extra={"flush": True})
                systems[self.name] = self.fuse_records(yolo, mobile)
                summaries[self.name] = baseline.ft.hybrid.common.grouped_metrics(systems[self.name], experiment_config)
                candidate = summaries[self.name]['pooled']
                self._check_geometry(candidate, summaries)
                overrides = sum(p['overridden_by_yolo'] for r in systems[self.name] for p in r['predictions'])
                eligible_overrides = sum(
                    p['overridden_by_yolo'] and p['confidence'] >= 0.5
                    for r in systems[self.name]
                    for p in r['predictions']
                )
                extra = {}
                objectives = []
                if self.objectives:
                    extra['success'] = self.objectives(candidate, summaries)
                    passed = extra['success']['both_objectives_met']
                    objectives.append(f'Objetivo de superar ambos modelos en macro F1 y recall grave: {passed}.')
                panels = self.visuals(experiment_config, folds, targets, systems, baseline)
                guards = baseline.ft.hybrid.common.safeguards(
                    summaries['yolov8n'], summaries[self.name], experiment_config
                )
                deltas = self._metric_deltas(candidate, summaries)
                audit = baseline.audit_coverage(experiment_config, folds)
                audit.update(
                    source_pins_verified=len(registration['sources']),
                    input_pins_verified=len(registration['input_reference_pins']),
                    saved_proposals=sum(len(r['predictions']) for r in yolo),
                    overridden_proposals=overrides,
                    eligible_overridden_proposals=eligible_overrides,
                    identical_proposal_geometry=True,
                    ground_truth_in_fusion=False,
                    representative_buildings=panels,
                    model_forwards=0,
                    scientific_trainings=0,
                    final_event_asset_reads=0,
                )
                write(self.output / 'predictions.json', systems[self.name])
                write(
                    self.output / 'comparison.json',
                    {
                        'experiment_id': self.experiment,
                        'models': summaries,
                        'audit': audit,
                        'guardrails_vs_yolo': guards,
                        'deltas': deltas,
                        **extra,
                        'scientific_decision': 'PENDING',
                        'classification_probability_calibration': {
                            'status': 'NOT_APPLICABLE',
                            'reason': 'Fixed class override has no four-class probability distribution.',
                        },
                        'claim_boundary': spec['claim_boundary'],
                    },
                )
                self._write_summary(summaries, objectives)
            verify_pins(spec['input_pins'])
            artifacts = {p.relative_to(self.output).as_posix(): sha256(p) for p in sorted(self.output.rglob('*'))
                         if p.is_file() and p.name not in ['execution.lock', 'complete.json']}
            write(self.output / 'complete.json', {'config_sha256': sha256(self.config), 'artifacts': artifacts,
                                        'seconds': time.perf_counter() - started, 'scientific_decision': 'PENDING'})
            gate.update(
                status='COMPLETED_REVIEW_PENDING',
                cached_evaluation_available=False,
                report=str(self.output / 'resultado_es.md'),
            )
            state['status'] = f'HYBRID_{self.name.upper()}_COMPLETED_REVIEW_PENDING'
            state['current_candidate']['status'] = state['current_review_gate']['status'] = 'COMPLETED_REVIEW_PENDING'
            write(self.state, state)
            return self.verify_outputs()
