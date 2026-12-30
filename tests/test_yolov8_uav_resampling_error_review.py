"""Protect paired failure attribution and the frozen prediction matching rule."""
import unittest

from uavdamage.reporting.analyze_yolov8_uav_resampling_errors import (
    paired_category, selected_prediction, severity_state, summarize,
)


def pred(cls, confidence=.8, iou=.8):
    return {'class_id': cls, 'confidence': confidence, 'mask_iou_ignore': iou}


class ErrorReviewTests(unittest.TestCase):
    def test_match_uses_highest_eligible_confidence_not_severe_preference(self):
        record = {'predictions': [pred(3,.8),pred(0,.9),pred(2,.99,.49)]}
        self.assertEqual(selected_prediction(record)['class_id'],0)

    def test_exact_boundaries_and_class_tie_break(self):
        self.assertEqual(selected_prediction({'predictions':[pred(3,.5,.5),pred(1,.5,.5)]})['class_id'],1)
        self.assertIsNone(selected_prediction({'predictions':[pred(3,.499),pred(2,.8,.499)]}))

    def test_severe_confusions_and_missed_are_separate(self):
        self.assertEqual(paired_category(pred(2),pred(3)),'both_flag_severe')
        self.assertEqual(paired_category(pred(2),None),'new_failure')
        self.assertEqual(paired_category(None,pred(3)),'rescued')
        self.assertEqual(paired_category(pred(1),None),'persistent_failure')

    def test_reconcile_new_minus_rescued_with_fn_delta(self):
        rows=[]
        for a,b in [(pred(2),pred(0)),(pred(3),None),(None,pred(3)),(pred(1),pred(0)),(pred(2),pred(3))]:
            rows.append({'true_class_id':2,'category':paired_category(a,b),
                         'control_state':severity_state(a),'candidate_state':severity_state(b),
                         'control_class':a['class_id'] if a else 4,'candidate_class':b['class_id'] if b else 4})
        result=summarize(rows)
        self.assertEqual((result['new_failures'],result['rescued'],result['persistent_failures'],result['both_flag_severe']),(2,1,1,1))
        self.assertEqual(result['dangerous_fn_delta'],result['candidate']['dangerous_fn']-result['control']['dangerous_fn'])
        self.assertEqual(sum(sum(v.values()) for v in result['transitions'].values()),5)


if __name__ == '__main__':
    unittest.main()
