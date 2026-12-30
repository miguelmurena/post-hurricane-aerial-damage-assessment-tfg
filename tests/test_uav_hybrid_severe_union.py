"""Behavioral checks for proposal identity, severity decisions and label leakage."""
from copy import deepcopy
import unittest

from uavdamage.experiments.hybrid.uav_hybrid_severe_union import fuse_proposals, fuse_records


class SevereUnionTests(unittest.TestCase):
    def predictions(self, yolo_class=2, mobile_class=0):
        original = [{'class_id': yolo_class, 'confidence': .9, 'mask_iou_ignore': .8,
                     'mask_iou_raw': .8, 'background_iou_ignore': .7, 'dice_ignore': .88}]
        mobile = [{**original[0], 'class_id': mobile_class, 'proposal_index': 0,
                   'probabilities': [.7, .1, .1, .1], 'classifier_probability': .7}]
        return original, mobile

    def rows(self, yolo_class=2, mobile_class=0):
        y, m = self.predictions(yolo_class, mobile_class)
        metadata = dict(sample_id='building', true_class_id=0, source_file='source',
                        event='development', imagery_modality='UAS', empty_background_iou_ignore=.5)
        return [{**metadata, 'predictions': y}], [{**metadata, 'predictions': m}]

    def test_all_sixteen_class_pairs_follow_fixed_rule(self):
        for a in range(4):
            for b in range(4):
                y, m = self.predictions(a, b)
                self.assertEqual(fuse_proposals(y, m)[0]['class_id'], a if b < 2 and a >= 2 else b)

    def test_both_severe_keep_mobilenet_subclass(self):
        y, m = self.predictions(3, 2)
        self.assertEqual(fuse_proposals(y, m)[0]['class_id'], 2)

    def test_original_inputs_scores_and_geometry_preserved(self):
        y, m = self.predictions(); originals = deepcopy((y, m))
        result = fuse_proposals(y, m)
        self.assertEqual((y, m), originals)
        for key in ['confidence', 'mask_iou_ignore', 'mask_iou_raw', 'background_iou_ignore', 'dice_ignore']:
            self.assertEqual(result[0][key], m[0][key])

    def test_discrete_override_does_not_forge_class_probabilities(self):
        y, m = self.predictions(); result = fuse_proposals(y, m)[0]
        self.assertNotIn('probabilities', result)
        self.assertNotIn('classifier_probability', result)
        self.assertEqual(result['upstream_mobilenet_probabilities'], m[0]['probabilities'])

    def test_ground_truth_geometry_and_source_do_not_choose_class(self):
        y, m = self.rows()
        first = fuse_records(y, m)[0]['predictions'][0]['class_id']
        for rows in [y, m]:
            rows[0].update(true_class_id=3, source_file='other', event='other')
            for p in rows[0]['predictions']:
                for key in ['mask_iou_ignore', 'mask_iou_raw', 'background_iou_ignore', 'dice_ignore']:
                    p[key] = .01
        self.assertEqual(fuse_records(y, m)[0]['predictions'][0]['class_id'], first)

    def test_explicit_proposal_identity_handles_reordered_mobile_list(self):
        y, m = self.predictions(2, 0)
        y.append({**y[0], 'class_id': 0, 'confidence': .8})
        m.append({**m[0], 'proposal_index': 1, 'class_id': 1, 'confidence': .8})
        fused = fuse_proposals(y, list(reversed(m)))
        self.assertEqual([p['class_id'] for p in fused], [1, 2])

    def test_missing_duplicate_or_wrong_proposal_identity_rejected(self):
        y, m = self.predictions()
        for changed in [[], [m[0], m[0]], [{**m[0], 'proposal_index': 1}]]:
            with self.assertRaises(RuntimeError):
                fuse_proposals(y, changed)

    def test_mismatched_localization_confidence_rejected(self):
        y, m = self.predictions(); m[0]['confidence'] = .8
        with self.assertRaisesRegex(RuntimeError, 'confidence'):
            fuse_proposals(y, m)

    def test_missing_duplicate_or_mislabeled_buildings_rejected(self):
        y, m = self.rows()
        for changed in [[], [m[0], m[0]], [{**m[0], 'sample_id': 'other'}], [{**m[0], 'true_class_id': 3}]]:
            with self.assertRaises(RuntimeError):
                fuse_records(y, changed)

    def test_ineligible_proposals_still_fused_without_threshold_tuning(self):
        y, m = self.predictions()
        for values in [y, m]: values[0]['confidence'] = .499
        self.assertEqual(fuse_proposals(y, m)[0]['class_id'], 2)
        self.assertEqual(fuse_proposals(y, m)[0]['confidence'], .499)


if __name__ == '__main__':
    unittest.main()
