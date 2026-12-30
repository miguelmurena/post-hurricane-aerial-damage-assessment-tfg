"""Target-independent ranking, comparable budgets, cache limitations and crop counts."""
import copy
import math
import subprocess
import sys
import unittest
from pathlib import Path
from uavdamage.reporting import evaluate_yolov8_uav_matched_workload as study


class WorkloadTests(unittest.TestCase):
    def test_severe_score_ignores_truth_and_geometry(self):
        p=[{'class_id':0,'confidence':.99,'true_class_id':3,'mask_iou_ignore':1},
           {'class_id':2,'confidence':.4,'true_class_id':0,'mask_iou_ignore':0}]
        self.assertEqual(study.score(p),.4)
        changed=copy.deepcopy(p)
        for row in changed:row.update(true_class_id=3,mask_iou_ignore=1)
        self.assertEqual(study.score(changed),.4)

    def test_absent_severe_score_is_not_confident_nonsevere_or_zero(self):
        self.assertIsNone(study.score([]))
        self.assertIsNone(study.score([{'class_id':1,'confidence':.99}]))
        chosen,info=study.select_top({'a':None,'b':.9},2)
        self.assertEqual(chosen,set())
        self.assertEqual(info['status'],'NOT_ATTAINABLE_WITH_CACHED_SCORES')

    def test_or_score_and_inclusive_threshold(self):
        for a in (None,.49,.5,.8):
            for b in (None,.49,.5,.8):
                score=study.maximum([a,b]);alarm=score is not None and score>=.5
                self.assertEqual(alarm,any(v is not None and v>=.5 for v in (a,b)))

    def test_invalid_values_rejected(self):
        for value in (math.nan,math.inf,-.01,1.01):
            with self.assertRaises(ValueError):study.score([{'class_id':2,'confidence':value}])
            with self.assertRaises(ValueError):study.rank_scores({'a':value})

    def test_ties_resolved_by_id_independent_of_input_order(self):
        for scores in ({'z':.5,'a':.5,'n':None},{'n':None,'a':.5,'z':.5}):
            ids,detail=study.select_top(scores,1)
            self.assertEqual(ids,{'a'})
            self.assertTrue(detail['requires_tie_break_at_cutoff'])
            self.assertEqual(detail['boundary_tied_candidates'],2)
        ids,detail=study.select_top({'a':.5,'z':.5},2)
        self.assertFalse(detail['requires_tie_break_at_cutoff'])

    def test_zero_and_full_budget(self):
        ids,detail=study.select_top({'a':.8,'b':.2},0)
        self.assertEqual(ids,set());self.assertIsNone(detail['last_selected_score'])
        ids,detail=study.select_top({'a':.8,'b':.2},2)
        self.assertEqual(ids,{'a','b'});self.assertIsNone(detail['next_unselected_score'])

    def test_source_and_global_matching_are_different_constraints(self):
        rows=[{'sample_id':sid,'source_file':src} for sid,src in [('a','A'),('b','A'),('c','B'),('d','B')]]
        scores={'a':.9,'b':.8,'c':.7,'d':.6};quotas={'A':1,'B':1}
        source,_,ok=study.matched_selection(rows,scores,quotas,'source')
        globally,_,ok2=study.matched_selection(rows,scores,quotas,'global')
        self.assertTrue(ok and ok2);self.assertEqual(source,{'a','c'});self.assertEqual(globally,{'a','b'})
        scores['c']=scores['d']=None
        _,details,ok=study.matched_selection(rows,scores,quotas,'source')
        self.assertFalse(ok);self.assertEqual(details['B']['status'],'NOT_ATTAINABLE_WITH_CACHED_SCORES')

    def test_metrics_count_crops_not_proposals(self):
        rows=[{'sample_id':str(i),'true_class_id':cls} for i,cls in enumerate([0,1,2,3])]
        m=study.binary(rows,{'0','2','3'})
        self.assertEqual([m[k] for k in ('tp','fp','fn','tn','alerts')],[2,1,0,1,3])
        self.assertEqual(m['precision'],2/3);self.assertEqual(m['recall'],1.)
        self.assertEqual(m['confusion_matrix'],[[1,1],[0,2]])

    def test_single_class_undefined_metrics_are_null(self):
        m=study.binary([{'sample_id':'a','true_class_id':0}],set())
        self.assertIsNone(m['recall']);self.assertIsNone(m['precision']);self.assertIsNone(m['balanced_accuracy'])

    def test_curves_stop_at_scored_coverage_and_are_not_smoothed(self):
        rows=[{'sample_id':str(i),'true_class_id':cls} for i,cls in enumerate([0,2,3])]
        values=study.curves(rows,{'0':.9,'1':.8,'2':None})
        self.assertEqual([v['reviews'] for v in values],[0,1,2])
        self.assertEqual([v['tp'] for v in values],[0,0,1])
        self.assertEqual(values[-1]['recall'],.5)

    def test_labels_do_not_affect_workload_selection(self):
        rows=[{'sample_id':str(i),'source_file':'A','true_class_id':i%4} for i in range(8)]
        score={str(i):.9-i*.05 for i in range(8)}
        a=study.matched_selection(rows,score,{'A':4},'source')[0]
        for row in rows:row['true_class_id']=3-row['true_class_id']
        b=study.matched_selection(rows,score,{'A':4},'source')[0]
        self.assertEqual(a,b)

    def test_no_model_library_imported_for_analysis(self):
        subprocess.run(
            [sys.executable, "-c", """
import sys
from uavdamage.reporting import evaluate_yolov8_uav_matched_workload

assert "ultralytics" not in sys.modules
assert "torch" not in sys.modules
"""],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )


if __name__=='__main__':unittest.main()
