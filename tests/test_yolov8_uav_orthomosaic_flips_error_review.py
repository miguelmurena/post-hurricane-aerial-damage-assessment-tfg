"""Scientific edge cases for cached-proposal diagnosis, without inference."""
import unittest

from uavdamage.reporting.analyze_yolov8_uav_orthomosaic_flips_errors import diagnose, miss_transition


def record(*proposals):
    return {'predictions': [{'confidence': conf, 'mask_iou_ignore': iou, 'class_id': cls}
                            for conf, iou, cls in proposals]}


class CachedDiagnosisTests(unittest.TestCase):
    def test_both_threshold_boundaries_are_inclusive(self):
        self.assertEqual(diagnose(record((.5, .5, 2)))['reason'], 'matched')

    def test_confidence_and_geometry_must_belong_to_same_proposal(self):
        result = diagnose(record((.9, .49, 0), (.49, .9, 2)))
        self.assertEqual(result['reason'], 'confidence_only')
        self.assertIsNone(result['selected'])
        self.assertTrue(result['confident_but_poor_geometry'])
        self.assertEqual(result['displayed']['class_id'], 2)

    def test_wrong_damage_class_is_still_a_building_match(self):
        result = diagnose(record((.8, .8, 0), (.7, .8, 2)))
        self.assertEqual(result['reason'], 'matched')
        self.assertEqual(result['selected']['class_id'], 0)
        self.assertTrue(result['has_geometric_severe_proposal'])

    def test_poor_geometry_is_not_low_confidence(self):
        self.assertEqual(diagnose(record((.99, .49, 2)))['reason'], 'geometry_only')

    def test_both_failures_and_empty_cache_remain_distinct(self):
        self.assertEqual(diagnose(record((.49, .49, 2)))['reason'], 'confidence_and_geometry')
        self.assertEqual(diagnose(record())['reason'], 'no_cached_proposal')
        self.assertIsNone(diagnose(record())['displayed'])

    def test_confidence_tie_keeps_registered_class_order(self):
        result = diagnose(record((.6, .8, 3), (.6, .8, 0)))
        self.assertEqual(result['selected']['class_id'], 0)

    def test_joint_geometry_match_beats_higher_confidence_unrelated_proposal(self):
        result = diagnose(record((.95, .1, 0), (.6, .8, 3)))
        self.assertEqual(result['reason'], 'matched')
        self.assertEqual(result['selected']['class_id'], 3)

    def test_net_misses_do_not_conflate_losses_with_recoveries(self):
        yes, no = diagnose(record((.6, .8, 2))), diagnose(record((.4, .8, 2)))
        self.assertEqual(miss_transition(yes, no), 'newly_missed')
        self.assertEqual(miss_transition(no, yes), 'recovered_match')
        self.assertEqual(miss_transition(no, no), 'persistently_missed')
        self.assertEqual(miss_transition(yes, yes), 'both_matched')


if __name__ == '__main__':
    unittest.main()
