"""Boundary, uncertainty and pairing checks for the fixed selective rule."""
from copy import deepcopy
import unittest

from uavdamage.experiments.hybrid.uav_hybrid_selective_margin import fuse_proposals, fuse_records


class SelectiveMarginTests(unittest.TestCase):
    def pair(self, yolo=2, mobile=1, probabilities=None, confidence=.9):
        if probabilities is None:
            probabilities = [.05, .50, .35, .10]
        y = [{'class_id': yolo, 'confidence': confidence, 'mask_iou_ignore': .8,
              'mask_iou_raw': .8, 'background_iou_ignore': .7, 'dice_ignore': .88}]
        m = [{**y[0], 'class_id': mobile, 'proposal_index': 0,
              'probabilities': probabilities, 'classifier_probability': probabilities[mobile]}]
        return y, m

    def rows(self):
        y, m = self.pair()
        meta = dict(sample_id='building', true_class_id=0, source_file='source',
                    event='development', imagery_modality='UAS')
        return [{**meta, 'predictions': y}], [{**meta, 'predictions': m}]

    def test_margin_below_at_and_above_boundary(self):
        for probabilities, expected in [([0, .59, .40, .01], 2),
                                         ([0, .60, .40, 0], 2),
                                         ([0, .61, .39, 0], 1)]:
            y, m = self.pair(probabilities=probabilities)
            self.assertEqual(fuse_proposals(y, m)[0]['class_id'], expected)

    def test_all_class_pairs_keep_default_except_minor_severe(self):
        for a in range(4):
            for b in range(4):
                probabilities = [.20] * 4
                probabilities[b] = .40
                y, m = self.pair(a, b, probabilities)
                self.assertEqual(fuse_proposals(y, m)[0]['class_id'], a if b == 1 and a >= 2 else b)

    def test_no_damage_ineligible_even_with_close_probabilities(self):
        y, m = self.pair(2, 0, [.45, .05, .40, .10])
        self.assertEqual(fuse_proposals(y, m)[0]['class_id'], 0)

    def test_severe_subclass_probability_is_not_summed(self):
        y, m = self.pair(3, 1, [.05, .45, .35, .15])
        self.assertEqual(fuse_proposals(y, m)[0]['class_id'], 1)

    def test_destroyed_override_keeps_yolo_subclass(self):
        y, m = self.pair(3, 1, [.05, .50, .10, .35])
        self.assertEqual(fuse_proposals(y, m)[0]['class_id'], 3)

    def test_severe_mobile_class_is_never_replaced(self):
        y, m = self.pair(3, 2, [.05, .10, .50, .35])
        self.assertEqual(fuse_proposals(y, m)[0]['class_id'], 2)

    def test_inputs_geometry_and_probability_identity_preserved(self):
        y, m = self.pair(); before = deepcopy((y, m))
        p = fuse_proposals(y, m)[0]
        self.assertEqual((y, m), before)
        for key in ['confidence', 'mask_iou_ignore', 'mask_iou_raw', 'background_iou_ignore', 'dice_ignore']:
            self.assertEqual(p[key], m[0][key])
        self.assertNotIn('probabilities', p)
        self.assertNotIn('classifier_probability', p)
        self.assertEqual(p['upstream_mobilenet_probabilities'], m[0]['probabilities'])

    def test_ground_truth_source_and_iou_do_not_choose_class(self):
        y, m = self.rows()
        before = fuse_records(y, m)[0]['predictions'][0]['class_id']
        for rows in [y, m]:
            rows[0].update(true_class_id=3, source_file='other', event='other')
            for p in rows[0]['predictions']:
                p['mask_iou_ignore'] = .01
        self.assertEqual(fuse_records(y, m)[0]['predictions'][0]['class_id'], before)

    def test_reordered_proposals_use_saved_identity(self):
        y, m = self.pair()
        y.append({**y[0], 'confidence': .8, 'class_id': 0})
        m.append({**m[0], 'confidence': .8, 'proposal_index': 1})
        self.assertEqual([p['class_id'] for p in fuse_proposals(y, list(reversed(m)))], [1, 2])

    def test_invalid_probabilities_or_class_are_rejected(self):
        for values in [None, [], [.1] * 4, [.1, float('nan'), .8, .1],
                       [-.1, .7, .3, .1], [0, .2, .8, 0]]:
            y, m = self.pair()
            m[0]['probabilities'] = values
            with self.assertRaises(RuntimeError):
                fuse_proposals(y, m)

    def test_mismatched_identity_population_or_scores_rejected(self):
        y, m = self.pair()
        for changed in [[], [m[0], m[0]], [{**m[0], 'proposal_index': 1}], [{**m[0], 'confidence': .8}]]:
            with self.assertRaises(RuntimeError):
                fuse_proposals(y, changed)
        y, m = self.rows()
        for changed in [[], [m[0], m[0]], [{**m[0], 'true_class_id': 3}]]:
            with self.assertRaises(RuntimeError):
                fuse_records(y, changed)

    def test_ineligible_confidence_remains_unchanged(self):
        y, m = self.pair(confidence=.499)
        p = fuse_proposals(y, m)[0]
        self.assertEqual(p['class_id'], 2)
        self.assertEqual(p['confidence'], .499)


if __name__ == '__main__':
    unittest.main()
