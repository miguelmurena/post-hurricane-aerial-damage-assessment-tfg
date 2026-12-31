"""Whole-set coverage, mixed receipt provenance and four-fold launch guards."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from uavdamage.experiments.hybrid import uav_hybrid_five_orthomosaics as exp
from uavdamage.experiments.hybrid import run_uav_hybrid_five_orthomosaics as run


class FiveSourceTests(unittest.TestCase):
    def test_exact_recipe_preserved_and_only_four_missing_dino_fits_planned(self):
        c=exp.load_config();old=exp.ft.load_config()
        for name in ('training','models','input','evaluation','environment'):
            self.assertEqual(c[name],old[name])
        self.assertEqual(exp.planned_folds(c),[f['fold_id'] for f in old['folds'][1:]])
        self.assertEqual(c['planned_budget']['new_classifier_epochs'],120)
        self.assertEqual(c['planned_budget']['new_mobilenet_trainings'],0)
        self.assertEqual(c['planned_budget']['new_yolo_inference'],0)

    def test_single_holdout_or_early_stopping_is_rejected(self):
        spec=exp.read_json(exp.CONFIG)
        for key,value in (('source_folds',1),('early_stopping',True),('checkpoint_epoch',2),('new_dino_trainings',5)):
            changed=deepcopy(spec);changed['protocol'][key]=value
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'config.json';exp.write_json(p,changed)
                with patch.object(exp,'CONFIG',p),self.assertRaisesRegex(RuntimeError,'five fixed30'):
                    exp.load_config()

    def fixture_folds(self,c):
        populations={f['held_out_source']:[{'sample_id':f"{f['fold_id']}_{i}",'source_file':f['held_out_source']}
                     for i in range(f['validation_crops'])] for f in c['folds']}
        return [{'info':{'fold_id':f['fold_id'],'held_out_source':f['held_out_source']},
                 'val':deepcopy(populations[f['held_out_source']]),
                 'train':[row for source,rows in populations.items() if source!=f['held_out_source'] for row in rows]}
                for f in c['folds']]

    def test_all3242_buildings_evaluated_once_in_disjoint_source_folds(self):
        c=exp.load_config();folds=self.fixture_folds(c)
        result=exp.audit_coverage(c,folds)
        self.assertEqual(result['evaluation_buildings'],3242)
        self.assertTrue(result['each_building_evaluated_once'])
        self.assertEqual([v['evaluation'] for v in result['source_folds']],[988,577,761,342,574])

    def test_duplicate_building_evaluation_rejected(self):
        c=exp.load_config();folds=self.fixture_folds(c)
        folds[1]['val'][0]['sample_id']=folds[0]['val'][0]['sample_id']
        with self.assertRaisesRegex(RuntimeError,'Building leakage or duplicate'):
            exp.audit_coverage(c,folds)

    def test_training_source_leakage_rejected(self):
        c=exp.load_config();folds=self.fixture_folds(c)
        folds[0]['train'][0]['source_file']=folds[0]['info']['held_out_source']
        with self.assertRaisesRegex(RuntimeError,'source isolation'):
            exp.audit_coverage(c,folds)

    def test_cache_provenance_and_runtime_globals_restore_on_error(self):
        c=exp.load_config();previous=(exp.ft.CONFIG,exp.ft.OUT,exp.ft.cache_context,exp.ft.hybrid.CONFIG,exp.ft.hybrid.OUT)
        for f in c['folds']:
            with self.assertRaises(ValueError):
                with exp.runtime(),exp.cache_context(c,{'info':{'fold_id':f['fold_id']}}):
                    self.assertEqual(exp.ft.hybrid.CONFIG,exp.ROOT/f['reuse_cache_config'])
                    self.assertEqual(exp.ft.hybrid.OUT,exp.ROOT/f['reuse_cache'])
                    raise ValueError('cleanup')
            self.assertEqual((exp.ft.CONFIG,exp.ft.OUT,exp.ft.cache_context,exp.ft.hybrid.CONFIG,exp.ft.hybrid.OUT),previous)

    def test_completed_kennedy_and_other_mobilenet_use_original_receipt_config(self):
        c=exp.load_config()
        first={'info':{'fold_id':c['folds'][0]['fold_id']}}
        second={'info':{'fold_id':c['folds'][1]['fold_id']}}
        self.assertEqual(exp.result_location(c,'dinov3',first),(exp.KENNEDY_CONFIG,exp.KENNEDY_OUT))
        self.assertEqual(exp.result_location(c,'mobilenet',second),(exp.HISTORICAL_CONFIG,exp.HISTORICAL_OUT))
        self.assertEqual(exp.result_location(c,'dinov3',second),(exp.CONFIG,exp.OUT))

    def test_partial_dino_never_reported_as_whole_set_macro_f1(self):
        c=exp.load_config();folds=self.fixture_folds(c)
        def summary(rows,*args):
            return {
                'pooled': {
                    'target_count': len(rows),
                    'macro_f1': 0.4,
                    'combined_major_destroyed_recall': 0.6,
                    'severe_false_negatives': 5,
                },
                'equal_source_macro_f1': 0.35,
            }
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            for f in folds:
                fid=f['info']['fold_id'];exp.write_json(out/'folds'/fid/'reference_predictions.json',f['val'])
                exp.write_json(out/'models/mobilenet'/fid/'complete.json',{'synthetic':True})
            exp.write_json(out/'models/dinov3'/folds[0]['info']['fold_id']/'complete.json',{'synthetic':True})
            with (
                patch.object(exp, 'OUT', out),
                patch.object(exp, 'ROOT', out),
                patch.object(exp, 'result_location', return_value=(exp.CONFIG, out)),
                patch.object(exp, 'verify_result', side_effect=lambda c, m, f, t: (f['val'], [])),
                patch.object(exp.ft.hybrid.common, 'grouped_metrics', side_effect=summary),
                patch.object(exp.ft.hybrid.shared.metrics, 'grouped_metrics', return_value={}),
                patch.object(exp.ft.hybrid.common, 'safeguards', return_value={}),
            ):
                report=exp.comparison(c,folds,{})
            data=exp.read_json(out/'comparison.json')
            self.assertEqual(data['models']['mobilenet']['pooled']['target_count'],3242)
            self.assertNotIn('dinov3',data['models'])
            self.assertIn('PENDIENTE (1/5 fuentes)',report.read_text())

    def test_new_fold_complete_synthetic_training_uses_original_cached_geometry(self):
        c=exp.load_config();fid=c['folds'][1]['fold_id'];torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);cache=out/'cached';cache.mkdir()
            c['folds'][1]['reuse_cache']=str(cache)
            rows=[];targets={};associations={};reference=[]
            mask=np.zeros((160,160),bool);mask[40:60,40:60]=True
            for split in ('TRAIN','VALIDATION'):
                for k in range(4):
                    sid=f'{split}_{k}'
                    row={'sample_id':sid,'class_id':str(k),'label':exp.ft.hybrid.shared.metrics.CLASSES[k],
                         'source_file':'synthetic.tif','event':'Hurricane Ian','future_split':split,
                         'image_path':f'{sid}.png','validity_path':f'{sid}_valid.png','supervised_polygon_pixel_count':'400'}
                    rows.append(row)
                    Image.fromarray(np.full((160,160,3),40+k*40,np.uint8)).save(out/row['image_path'])
                    Image.fromarray(np.full((160,160),255,np.uint8)).save(out/row['validity_path'])
                    targets[sid]=out/f'{sid}_target.png';Image.fromarray(mask.astype(np.uint8)*255).save(targets[sid])
                    instances=[{'mask':mask,'class_id':0,'confidence':.4 if split=='VALIDATION' and k==3 else .8}]
                    exp.ft.hybrid.common.save_instances(cache/'segmentation/masks'/f'{sid}.npz',instances)
                    if split=='TRAIN':associations[sid]=0
                    else:reference.append(exp.ft.hybrid.common.evaluate_instances(row,instances,mask,np.ones_like(mask)))
            exp.write_json(cache/'segmentation/training_associations.json',associations)
            exp.write_json(cache/'segmentation/complete.json',{'synthetic':True})
            exp.write_json(cache/'reference_predictions.json',reference)
            exp.write_json(cache/'reference_metrics.json',exp.ft.hybrid.common.grouped_metrics(reference,c))
            exp.write_json(out/'folds'/fid/'registration.json',{'representatives':[r['sample_id'] for r in rows[4:]]})
            fold={'info':{'fold_id':fid},'manifest':out/'manifest.csv','rows':rows,'train':rows[:4],'val':rows[4:]}
            model=nn.Sequential(nn.Sequential(nn.AdaptiveAvgPool2d(4),nn.Flatten(),nn.Linear(48,8),nn.Tanh()),nn.Linear(8,4))
            with patch.object(exp,'OUT',out),patch.object(exp.ft,'space_check'), \
                 patch.object(exp.ft,'verify_cache',return_value=associations),patch.object(exp.ft,'build_model',return_value=model):
                with exp.runtime():exp.ft.run_fold(c,'dinov3',fold,targets,lambda:None)
                records,_=exp.verify_result(c,'dinov3',fold,targets)
            self.assertEqual(len(records),4)
            saved=exp.read_json(out/'models/dinov3'/fid/'complete.json')
            self.assertEqual(saved['epochs'],30)
            self.assertEqual(saved['segmentation_receipt_sha256'],exp.sha256(cache/'segmentation/complete.json'))


class LaunchTests(unittest.TestCase):
    def fixture(self,out,status='PREPARED_NOT_STARTED'):
        c=exp.load_config();path=out/'state.json'
        exp.write_json(path,{'current_candidate':{'candidate_id':exp.EXPERIMENT,'status':status},'current_review_gate':{'status':status},
                            exp.NAMESPACE:{'preparation_authorized':True,'assistant_scientific_execution_authorized':False,
                                           'final_event_access_authorized':False,'config_sha256':exp.sha256(exp.CONFIG),
                                           'planned_dino_folds':exp.planned_folds(c),'status':status,'manual_launch_available':True,'progress':[]}})
        return c,path

    def test_old_fixed_candidate_or_partial_status_cannot_launch(self):
        for old,status in ((True,'PREPARED_NOT_STARTED'),(False,'PARTIAL_REQUIRES_REVIEW')):
            with tempfile.TemporaryDirectory() as td:
                c,path=self.fixture(Path(td),status)
                if old:
                    state=exp.read_json(path);state['current_candidate']['candidate_id']='UAV-HYBRID-FIXED-KENNEDY-R160-S17';exp.write_json(path,state)
                with patch.object(exp,'STATE',path),self.assertRaises(RuntimeError):run.state_gate(c)

    def test_previous_model_directory_stops_before_any_training(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);c,path=self.fixture(out);(out/'models').mkdir()
            with (
                patch.object(exp, 'STATE', path),
                patch.object(exp, 'OUT', out),
                self.assertRaisesRegex(RuntimeError, 'overwrite'),
            ):
                run.preflight(c)

    def test_error_consumes_launch_and_stops_after_first_missing_fold(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);c,path=self.fixture(out)
            for name in ('yolov8_uav_execution_plan.md','yolov8_uav_phase11_individual_candidate_workflow.md'):
                (out/name).write_text('Historical notes.\n')
            folds=[{'info':{'fold_id':f['fold_id']}} for f in c['folds']]
            with (
                patch.object(exp, 'STATE', path),
                patch.object(exp, 'OUT', out),
                patch.object(exp.ft, 'space_check'),
                patch.object(exp, 'registration_check'),
                patch.object(exp.ft, 'run_fold', side_effect=ValueError('artificial failure')) as train,
            ):
                with self.assertRaisesRegex(ValueError,'artificial failure'):run.run_all(c,folds,{})
                self.assertEqual(train.call_count,1)
                self.assertEqual(train.call_args.args[1],'dinov3')
                self.assertEqual(train.call_args.args[2]['info']['fold_id'],c['folds'][1]['fold_id'])
                state=exp.read_json(path)[exp.NAMESPACE]
                self.assertEqual(state['status'],'PARTIAL_REQUIRES_REVIEW');self.assertFalse(state['manual_launch_available'])
                with self.assertRaises(RuntimeError):run.preflight(c)


if __name__=='__main__':unittest.main()
