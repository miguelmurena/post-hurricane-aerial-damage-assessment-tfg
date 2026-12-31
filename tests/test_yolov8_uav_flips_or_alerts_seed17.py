"""Behavioral checks for fixed target-independent safety alerts and reporting."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from uavdamage.reporting import evaluate_yolov8_uav_flips_or_alerts_seed17 as m


def proposal(cls, conf, iou=.8, rank=1):
    return {'rank': rank, 'class_id': cls, 'confidence': conf, 'box_xyxy': [0, 0, 160, 160],
            'mask_iou_ignore': iou}


def fixture():
    a = [[proposal(0, .9), proposal(2, .8, .1, 2)], [], [proposal(3, .4)], []]
    b = [[proposal(2, .49)], [proposal(3, .7, .1)], [proposal(3, .8)], []]
    samples = {key: [{'sample_id': str(i), 'true_class_id': cls, 'predictions': ps,
                     'source_file': 'source1', 'event': 'event1', 'fold_id': 'fold1', 'imagery_modality': 'UAS'}
                    for i, (cls, ps) in enumerate(zip([2, 0, 3, 1], all_ps))]
               for key, all_ps in [('control', a), ('flips', b)]}
    original = {'metrics': {}}
    for key, rs in samples.items():
        metrics = m.qa.independently_compute_metrics(rs)
        metrics.update({field: .6 for field in ['building_coverage', 'ignore_aware_dice',
                       'ignore_aware_mean_iou', 'ignore_aware_foreground_mean_iou']})
        original['metrics'][key] = {'pooled': {'damage_and_ignore_aware_segmentation': metrics}}
    return samples, original


class AlertTests(unittest.TestCase):
    def test_inclusive_fixed_boundary(self):
        self.assertTrue(m.generate_alert([proposal(2, .5)])['alert'])
        self.assertFalse(m.generate_alert([proposal(3, .499999)])['alert'])

    def test_no_alarm_from_confident_nonsevere(self):
        self.assertFalse(m.generate_alert([proposal(0, .999), proposal(1, .99)])['alert'])

    def test_any_severe_proposal_can_alert_despite_higher_nonsevere(self):
        d = m.generate_alert([proposal(0, .99), proposal(2, .7, rank=2)])
        self.assertTrue(d['alert'])
        self.assertEqual(d['drivers'][0]['rank'], 2)

    def test_geometry_is_never_an_alert_gate(self):
        low = m.generate_alert([proposal(3, .8, 0)])
        high = m.generate_alert([proposal(3, .8, 1)])
        self.assertEqual(low, high)

    def test_target_metadata_cannot_enter_decision(self):
        class PredictionOnly(dict):
            def __getitem__(self, key):
                if key not in ('class_id', 'confidence', 'rank', 'box_xyxy'):
                    raise AssertionError('Target information used in alert: '+key)
                return super().__getitem__(key)
        self.assertTrue(m.generate_alert([PredictionOnly(proposal(2, .8))])['alert'])

    def test_multiple_predictions_produce_one_crop_alert(self):
        samples, original = fixture()
        samples['flips'][2]['predictions'].append(proposal(2, .7, rank=2))
        original['metrics']['flips']['pooled']['damage_and_ignore_aware_segmentation'] = (
            m.qa.independently_compute_metrics(samples['flips'])
        )
        rows, result = m.evaluate(samples, original)
        self.assertEqual(result['pooled']['metrics']['combined']['alerts'], 3)
        self.assertEqual(result['pooled']['metrics']['combined']['tp'], 2)

    def test_or_all_boolean_combinations(self):
        for a in (False, True):
            for b in (False, True):
                d = m.paired_decision([proposal(2, .8)] if a else [], [proposal(3, .8)] if b else [])
                self.assertEqual(d['combined']['alert'], a or b)

    def test_invalid_confidence_is_rejected(self):
        for value in (float('nan'), float('inf'), -.01, 1.01):
            with self.assertRaises(RuntimeError):
                m.generate_alert([proposal(2, value)])

    def test_incremental_tradeoff_and_geometry_diagnostic(self):
        rows, result = m.evaluate(*fixture())
        p = result['pooled']
        self.assertEqual(p['metrics']['combined']['confusion_matrix'], [[1, 1], [0, 2]])
        self.assertEqual(p['versus_control']['additional_severe_alerted'], 1)
        self.assertEqual(p['versus_control']['additional_false_alerts'], 1)
        self.assertEqual(p['versus_control']['additional_false_alerts_per_severe_recovered'], 1)
        self.assertEqual(p['versus_flips']['additional_false_alerts'], 0)
        self.assertEqual(p['metrics']['combined']['true_severe_alerts_without_any_qualified_severe_mask'], 1)

    def test_original_predictions_are_unchanged(self):
        samples, original = fixture()
        before = copy.deepcopy((samples, original))
        m.evaluate(samples, original)
        self.assertEqual((samples, original), before)

    def test_empty_population_and_undefined_denominators(self):
        metrics = m.binary_metrics([], 'combined')
        self.assertIsNone(metrics['recall'])
        self.assertIsNone(metrics['precision'])
        self.assertIsNone(metrics['balanced_accuracy'])
        self.assertIsNone(m.incremental([], 'control')['additional_false_alerts_per_severe_recovered'])

    def test_single_class_slices_do_not_imply_balanced_accuracy(self):
        rows, result = m.evaluate(*fixture())
        single = result['by_true_damage_class']['major damage']['metrics']['combined']
        self.assertEqual(single['recall'], 1)
        self.assertIsNone(single['false_positive_rate'])
        self.assertIsNone(single['balanced_accuracy'])

    def test_complete_report_and_idempotent_rerun_on_synthetic_data(self):
        samples, original = fixture()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            config = {'experiment_id': 'SYNTHETIC_TEST'}
            validation = {'historical_hashes': 100, 'registration_sha256': 'fixture-only'}
            args = (config, out, original, samples, {}, {}, {}, validation)
            with (
                patch.object(m, 'preflight', return_value=args),
                patch.object(m, 'render_visuals', return_value=[]),
                patch('sys.argv', ['analysis']),
            ):
                m.main()
                report = (out/'resultado_es.md').read_text()
                self.assertIn('no son directamente la métrica histórica', report)
                self.assertIn('Falsas alertas', report)
                self.assertIn('PENDING', report)
                self.assertEqual(json.loads((out/'summary.json').read_text())['new_inference_calls'], 0)
                with patch.object(m, 'evaluate', side_effect=AssertionError('Completed output recomputed')):
                    m.main()
                (out/'resultado_es.md').write_text('changed')
                with self.assertRaisesRegex(RuntimeError, 'Existing completed output changed'):
                    m.main()


if __name__ == '__main__':
    unittest.main()
