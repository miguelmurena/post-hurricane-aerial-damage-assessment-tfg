"""Paired-seed scope, manual block isolation, reproducibility and corruption safety."""
import copy
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from uavdamage.experiments.yolo import run_yolov8_uav_paired_seed29 as driver
from uavdamage.experiments.yolo import yolov8_uav_paired_seed29_runtime as rt
from uavdamage.reporting import report_yolov8_uav_paired_seed29 as report
from uavdamage.experiments.yolo.yolov8_uav_paired_seed29_trainer import trainer_class
from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer


class ProtocolTests(unittest.TestCase):
    def test_only_paired_seed_changes(self):
        config = rt.read_json(rt.CONFIG)
        rt.validate_config(config)
        prep = rt.read_json(rt.ROOT / config['reference_preparation'])
        fold = prep['folds'][0]
        a = rt.resolved_config(config, fold, 'control')
        b = rt.resolved_config(config, fold, 'flips_hv')
        self.assertEqual(a['training']['seed'], 29)
        self.assertEqual(b['training']['seed'], 29)
        self.assertIsNone(a['phase11_augmentation'])
        self.assertEqual(b['phase11_augmentation']['seed'], 29)
        self.assertEqual(a['materialized_manifest'], b['materialized_manifest'])
        self.assertEqual(a['dataset_yaml'], b['dataset_yaml'])
        args_a = rt.shared.training_arguments(a, rt.ROOT / a['output_root'])
        args_b = rt.shared.training_arguments(b, rt.ROOT / b['output_root'])
        rt.assert_control_arguments(args_a, args_b)
        self.assertNotEqual(args_a['project'], args_b['project'])
        self.assertEqual(args_a['seed'], 29)
        self.assertEqual(args_a['device'], 'cpu')
        self.assertEqual(args_a['close_mosaic'], 0)

    def test_scope_threshold_and_method_changes_fail(self):
        base = rt.read_json(rt.CONFIG)
        for section, key, value in (
            ('training', 'seed', 17), ('training', 'epochs', 31), ('training', 'imgsz', 256),
            ('profile', 'seed', 17), ('profile', 'horizontal_probability', .4),
            ('authorization', 'advance_to_next_block_automatically', True),
            ('authorization', 'authorized_control_runs_this_command', 0),
            ('authorization', 'resume_partial_training_authorized', True),
            ('authorization', 'external_access_authorized', True),
            ('authorization', 'final_event_access_authorized', True),
            ('block_budget', 'maximum_wall_seconds', 18001),
            ('alert_rule', 'confidence_threshold', .4), ('alert_rule', 'decision_uses_mask_iou', True)):
            config = copy.deepcopy(base); config[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                rt.validate_config(config)

    def test_both_trainers_keep_original_model_factory(self):
        config = rt.read_json(rt.CONFIG)
        for profile in (None, config['profile']):
            cls = trainer_class(profile, {'seed': 29, 'close_mosaic': 0})
            self.assertIs(cls.get_model, ValiditySegmentationTrainer.get_model)
            self.assertIs(cls.build_dataset, ValiditySegmentationTrainer.build_dataset)
        with self.assertRaises(ValueError):
            trainer_class(config['profile'], {'seed': 17, 'close_mosaic': 0})

    def test_templates_do_not_mutate_historical_results(self):
        old = {'training': {'resolved_training_arguments': {'seed': 17, 'batch': 16}}}
        changed = rt.expected_seed29_reference(old)
        self.assertEqual(old['training']['resolved_training_arguments']['seed'], 17)
        self.assertEqual(changed['training']['resolved_training_arguments'], {'seed': 29, 'batch': 16})

    def test_no_partial_retraining_and_deadline(self):
        self.assertEqual(driver.next_run_action('NOT_STARTED', False), 'TRAIN')
        for state in ('TRAINING', 'TRAINED', 'EVALUATING', 'COMPLETE'):
            with self.assertRaises(ValueError):
                driver.next_run_action(state, False)
            self.assertEqual(driver.next_run_action(state, True), 'REUSE_TRAINING')
        deadline = driver.Deadline(100, clock=lambda: 100)
        with self.assertRaises(driver.BlockWindowEnd):
            deadline.check()

    def test_real_supervisor_kills_unresponsive_child(self):
        started = time.monotonic()
        result = driver.supervise([sys.executable, '-c',
            'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'],
            dict(os.environ), seconds=30.25, grace_seconds=.1)
        self.assertEqual(result, 75)
        self.assertLess(time.monotonic()-started, 3.)

    def test_both_seeds_reported_without_independent_doubling(self):
        reports = {s: {'alerts': {'pooled': {'versus_control': {
            'additional_alerts': n+4, 'additional_severe_alerted': n, 'additional_false_alerts': 4}}}}
            for s, n in [('17', 2), ('29', 6)]}
        value = report.paired_seed_statistics(reports)
        self.assertEqual(value['unique_buildings'], 3242)
        self.assertIsNone(value['confidence_interval'])
        self.assertFalse(value['selection_of_best_seed'])
        self.assertEqual(value['paired_increment_vs_own_control']['additional_severe_alerted']['mean'], 4)
        with self.assertRaises(ValueError):
            report.paired_seed_statistics({'29': reports['29']})

    def test_alert_decision_never_depends_on_ground_truth_or_iou(self):
        prediction = {'class_id': 3, 'confidence': .5, 'rank': 0, 'box_xyxy': [0,0,10,10], 'mask_iou_ignore': 0}
        first = report.alerts.paired_decision([prediction], [])
        changed = dict(prediction, mask_iou_ignore=1., true_class_id=0)
        second = report.alerts.paired_decision([changed], [])
        self.assertEqual(first, second)
        self.assertTrue(first['combined']['alert'])


class BlockTests(unittest.TestCase):
    def test_controls_then_flips_require_two_invocations_and_never_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); out = base/'output'; out.mkdir()
            cfg_path = base/'config.json'; cfg_path.write_text('{}')
            config = rt.read_json(rt.CONFIG)
            folds = [{'fold_id': f'fold{i}', 'held_out_source': f'source{i}'} for i in range(5)]
            schedules = {f['fold_id']: None for f in folds}
            references = {f['fold_id']: {'training': {'resolved_training_arguments': {'seed': 29},
                             'timing': {'total_wall_minutes': .001}}} for f in folds}
            trained, evaluated, reports = [], [], []

            def resolved(cfg, fold, condition):
                key = driver.run_key(fold['fold_id'], condition)
                return {'run_id': key, 'condition': condition, 'output_root': str(out/key)}

            def training(cfg, *args):
                trained.append(cfg['run_id'])
                p = Path(cfg['output_root']); p.mkdir(exist_ok=True)
                (p/'training_complete.json').write_text('{}')
                return verify(cfg)

            def verify(cfg, *args):
                return {'resolved_training_arguments': {'seed': 29}, 'timing': {'total_wall_minutes': .001}}

            def evaluate(cfg, fold, resolved, training, cached_only=False):
                evaluated.append((resolved['run_id'], cached_only))
                return {'training': training}

            def aggregate(*args, **kwargs):
                reports.append(kwargs['conditions'])
                return {}

            with (
                patch.multiple(driver, ROOT=base, OUTPUT=out, CONFIG=cfg_path, STATE=out / 'execution_state.json'),
                patch.object(driver, 'synchronize_local_state'),
                patch.object(driver, 'write_progress'),
                patch.object(rt, 'ROOT', base),
                patch.object(rt, 'resolved_config', side_effect=resolved),
                patch.object(rt, 'run_training', side_effect=training),
                patch.object(rt, 'verify_training', side_effect=verify),
                patch.object(rt, 'evaluate_run', side_effect=evaluate),
                patch.object(report, 'aggregate', side_effect=aggregate),
                patch.object(report, 'verify_completed_report'),
            ):

                def run():
                    return driver.execute(
                        config, {'folds': folds}, {}, schedules, references, {}, driver.Deadline(time.time() + 200)
                    )

                self.assertEqual(run(), 0)
                self.assertEqual(len(trained), 5)
                self.assertTrue(all('__control__' in key for key in trained))
                state = rt.read_json(driver.STATE)
                self.assertEqual(driver.choose_block(state), 'flips_hv')
                self.assertEqual(state['blocks']['control'], 'COMPLETE')
                self.assertEqual(state['blocks']['flips_hv'], 'NOT_STARTED')
                self.assertEqual(run(), 0)
                self.assertEqual(len(trained), 10)
                self.assertTrue(all('__flips_hv__' in key for key in trained[5:]))
                self.assertEqual(run(), 0)
                self.assertEqual(len(trained), 10)
                self.assertEqual(reports, [('control',), driver.CONDITIONS])
                self.assertTrue(all(cached for _, cached in evaluated[-10:]))

    def test_finished_evaluation_cannot_be_silently_repaired(self):
        with tempfile.TemporaryDirectory() as tmp:
            resolved = {'output_root': tmp}
            with patch.object(rt.legacy, 'evaluate_fixed_run') as infer, self.assertRaisesRegex(ValueError, 'missing'):
                rt.evaluate_run({}, {}, resolved, {}, cached_only=True)
            infer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
