"""Execution denial, frozen seed extension, pairing and honest replication summaries."""
import copy
import hashlib
import random
import tempfile
import unittest
import contextlib
import io
from pathlib import Path
from unittest.mock import patch

from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_shadow_confirmation_runtime as rt
from uavdamage.experiments.yolo.orthomosaic import run_yolov8_uav_orthomosaic_shadow_confirmation as driver
from uavdamage.reporting import report_yolov8_uav_orthomosaic_shadow_confirmation as report
from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_shadow_confirmation_trainer import (
    validate_replication_profile, replication_parameters, ReplicatedShadowTransform, trainer_class,
)
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import (
    a05_parameters,
    FrozenA05ShadowTransform,
    deterministic_rng,
    FrozenTransformError,
)
from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.config = rt.read_json(rt.CONFIG)

    def test_preparation_recipe_and_three_blocks_are_fixed(self):
        rt.validate_config(self.config)
        for section,key,value in (("training","epochs",31),("training","imgsz",256),
                                   ("profile","application_probability",1.),
                                   ("decision_rule","supported_exact_class_recall_drop_guardrail",-.2),
                                   ("evaluation","confidence_threshold",.4),
                                   ("authorization","scientific_training_authorized",True),
                                   ("authorization","external_access_authorized",True),
                                   ("block_budget","maximum_wall_seconds",18001)):
            config=copy.deepcopy(self.config); config[section][key]=value
            with self.subTest(section=section,key=key),self.assertRaises(ValueError):
                rt.validate_config(config)
        for key,value in (("seeds",[29,43,59]),("planned_new_trainings",10)):
            config=dict(self.config,**{key:value})
            with self.assertRaises(ValueError): rt.validate_config(config)

    def test_current_gate_blocks_every_execution_path(self):
        h=rt.read_json(rt.HANDOFF)
        for block in rt.BLOCKS:
            with self.assertRaisesRegex(ValueError,"explicit authorization"):
                rt.require_execution(block,h)

    def test_exact_named_block_consent_cannot_expand(self):
        h={"current_candidate":{"candidate_id":rt.EXPERIMENT},"current_review_gate":{
            "candidate":rt.EXPERIMENT,"training_authorized":True,"new_inference_authorized":True,
            "authorized_blocks":["shadow29"],"authorized_new_runs":5,
            "external_access_authorized":False,"final_event_access_authorized":False}}
        rt.require_execution("shadow29",h)
        for block in ("control43","shadow43"):
            with self.assertRaises(ValueError): rt.require_execution(block,h)
        for key,value in (("authorized_new_runs",15),("authorized_blocks",["shadow29","shadow29"]),
                          ("final_event_access_authorized",True),("training_authorized",False)):
            changed=copy.deepcopy(h); changed["current_review_gate"][key]=value
            with self.assertRaises(ValueError): rt.require_execution("shadow29",changed)

    def test_shadow43_requires_actual_completed_controls(self):
        state={"blocks":{"control43":"NOT_STARTED"}}
        with self.assertRaisesRegex(ValueError,"actual controls"):
            driver.validate_dependency("shadow43",state)
        state["blocks"]["control43"]="COMPLETE"
        driver.validate_dependency("shadow43",state)
        driver.validate_dependency("shadow29",state)

    def test_main_denies_before_preflight_or_worker_spawn(self):
        for args in (["tool","--execute","--block","shadow29"],["tool","--worker","--block","shadow43"]):
            with (
                patch("sys.argv", args),
                patch.object(rt, "preflight") as pre,
                patch.object(driver, "supervise") as supervise,
            ):
                with self.assertRaisesRegex(ValueError,"explicit authorization"): driver.main()
                pre.assert_not_called(); supervise.assert_not_called()

    def test_template_only_changes_seed_and_cannot_be_used_as_control43(self):
        original={"training":{"resolved_training_arguments":{"seed":17,"epochs":30}}}
        template=rt.expected_seed_reference(original,43)
        self.assertEqual(original["training"]["resolved_training_arguments"]["seed"],17)
        self.assertEqual(template["training"]["resolved_training_arguments"],{"seed":43,"epochs":30})
        with patch.object(rt,"verify_training",side_effect=ValueError("no completed actual control")):
            fold=rt.read_json(rt.ROOT/self.config["reference_preparation"])["folds"][0]
            with self.assertRaisesRegex(ValueError,"actual control"):
                rt.control_reference(self.config,fold,43,{(43,fold['fold_id']):None})

    def test_completed_and_partial_training_safety(self):
        self.assertEqual(driver.next_run_action("NOT_STARTED",False),"TRAIN")
        for status in ("TRAINING","TRAINED","EVALUATING","COMPLETE"):
            self.assertEqual(driver.next_run_action(status,True),"REUSE_TRAINING")
            with self.assertRaises(ValueError): driver.next_run_action(status,False)

    def test_training_and_new_evaluation_deny_before_model_or_inference(self):
        fold=rt.read_json(rt.ROOT/self.config["reference_preparation"])["folds"][0]
        resolved=rt.resolved_config(self.config,fold,"shadow29")
        with self.assertRaisesRegex(ValueError,"explicit authorization"):
            rt.run_training(resolved,None,None,None)
        with tempfile.TemporaryDirectory() as temp,patch.object(rt,"ROOT",Path(temp)):
            training={"checkpoint_hashes":{"epoch29.pt":"fixture"}}
            output=Path(temp)/resolved["output_root"]; output.mkdir(parents=True)
            # Evaluation writes provenance before its inference gate; fixture
            # provides the manifest so denial is verified before infer_checkpoint.
            manifest=Path(temp)/fold["materialized_manifest"];manifest.parent.mkdir(parents=True,exist_ok=True);manifest.write_text("fixture")
            with patch.object(rt.legacy,"evaluate_fixed_run") as evaluate:
                with self.assertRaisesRegex(ValueError,"explicit authorization"):
                    rt.evaluate_run(self.config,fold,resolved,training)
                evaluate.assert_not_called()

    def test_only_seed_and_treatment_change_in_resolved_runs(self):
        fold=rt.read_json(rt.ROOT/self.config["reference_preparation"])["folds"][0]
        a,b=rt.resolved_config(self.config,fold,"control43"),rt.resolved_config(self.config,fold,"shadow43")
        self.assertEqual(a['training']['seed'],43)
        self.assertIsNone(a['phase11_augmentation'])
        self.assertEqual(b['phase11_augmentation']['seed'],43)
        rt.assert_control_arguments(rt.shared.training_arguments(a,rt.ROOT/a['output_root']),
                                    rt.shared.training_arguments(b,rt.ROOT/b['output_root']))


class TransformTests(unittest.TestCase):
    def setUp(self):
        self.profile=rt.read_json(rt.CONFIG)["profile"]

    def test_seed17_parameter_stream_matches_original_exactly(self):
        for i in range(32):
            sid=hashlib.sha256(str(i).encode()).hexdigest()
            for epoch in (0,7,29):
                self.assertEqual(replication_parameters(self.profile,sid,epoch),a05_parameters(self.profile,sid,epoch))

    def test_replication_seed_draws_are_the_registered_rng_only(self):
        sid="a"*64
        for seed in (29,43):
            profile=dict(self.profile,seed=seed)
            for epoch in range(30):
                rng=deterministic_rng(profile['variant_id'],seed,epoch,sid)
                applied=bool(rng.random()<.5)
                expected={'applied':applied,'sample_id':sid,'epoch':epoch}
                if applied:
                    expected.update(direction_degrees=float(rng.uniform(0,180)),building_coverage=float(rng.uniform(.1,.25)),
                                    transmission=float(rng.uniform(.7,.85)),gaussian_radius_px=float(rng.uniform(10/3,20/3)))
                self.assertEqual(replication_parameters(profile,sid,epoch),expected)

    def test_draws_leave_python_numpy_and_torch_rng_unchanged(self):
        import numpy as np
        import torch
        py=random.getstate(); np_before=np.random.get_state(); torch_before=torch.get_rng_state().clone()
        for seed in (29,43): replication_parameters(dict(self.profile,seed=seed),"b"*64,7)
        self.assertEqual(random.getstate(),py)
        self.assertTrue(np.array_equal(np.random.get_state()[1],np_before[1]))
        self.assertTrue(torch.equal(torch.get_rng_state(),torch_before))

    def test_frozen_pixel_renderer_and_full_geometry_preserved(self):
        import numpy as np
        from ultralytics.utils.instance import Instances
        sid="c"*64
        def labels():
            polygon=np.asarray([[[.2,.2],[.8,.2],[.8,.8],[.2,.8]]],dtype=np.float32)
            rgb=np.full((160,160,3),160,np.uint8);rgb[:10]=0
            semantic=np.zeros((160,160),np.uint8);semantic[:10]=255
            return {'img':rgb,'im_file':sid+'.png','semantic_mask':semantic,
                    'instances':Instances(bboxes=np.zeros((1,4),np.float32),segments=polygon,bbox_format='xyxy',normalized=True),
                    '_phase11_epoch':7}
        original=FrozenA05ShadowTransform(self.profile)(labels())
        replicated=ReplicatedShadowTransform(self.profile)(labels())
        self.assertTrue(np.array_equal(original['img'],replicated['img']))
        for seed in (29,43):
            input_labels=labels(); output=ReplicatedShadowTransform(dict(self.profile,seed=seed))(input_labels)
            self.assertTrue(np.array_equal(output['instances'].segments,labels()['instances'].segments))
            self.assertTrue(np.array_equal(output['semantic_mask'],labels()['semantic_mask']))
            self.assertTrue(np.all(output['img'][:10]==0))

    def test_only_registered_profile_and_original_model_factory(self):
        for seed in (29,43):
            profile=dict(self.profile,seed=seed)
            for treatment in (None,profile):
                cls=trainer_class(treatment,{'seed':seed,'close_mosaic':0})
                self.assertIs(cls.get_model,ValiditySegmentationTrainer.get_model)
        for key,value in (('seed',59),('validation_augmentation','shadow'),('direction_degrees_uniform',[0,90]),
                          ('building_coverage_uniform',[.25,.5])):
            with self.assertRaises((ValueError,FrozenTransformError)):
                validate_replication_profile(dict(self.profile,**{key:value}))


class ReportingTests(unittest.TestCase):
    def test_known_seed17_report_reproduces_failed_screen_and_renderer(self):
        config=rt.read_json(rt.CONFIG)
        prep=rt.read_json(rt.ROOT/config['reference_preparation'])
        actual,samples=report.seed_report(config,prep,{},17)
        historical=rt.read_json(rt.ROOT/'outputs/local_context/yolov8_uav_orthomosaic_shadow_seed17/summary.json')
        self.assertEqual(actual['comparison']['checks'],historical['comparison']['checks'])
        self.assertAlmostEqual(actual['comparison']['deltas']['combined_major_destroyed_recall'],27/757)
        self.assertEqual(len(samples['control']),3242)
        self.assertEqual(len(samples['shadow']),3242)
        with tempfile.TemporaryDirectory() as temp,patch.object(rt,'OUTPUT',Path(temp)):
            # Temporary report-format fixture only, not scientific seed29/43 results.
            def fixture(c,p,s,seed,guard):
                r=copy.deepcopy(actual);r['seed']=seed
                return r,samples
            with patch.object(report,'seed_report',side_effect=fixture):
                result=report.aggregate(config,prep,{})
            self.assertEqual(result['descriptive_confirmation']['registered_screen_passes'],0)
            self.assertEqual((Path(temp)/'comparacion_visual.html').read_text().count('<article>'),50)
            report.verify_report('summary')
            (Path(temp)/'summary.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'do not regenerate'): report.verify_report('summary')

    def test_harmful_exact_classes_prevent_mean_binary_gain_becoming_keep(self):
        deltas={k:0. for k in ('macro_f1','weighted_f1','balanced_accuracy','equal_orthomosaic_mean_macro_f1')}
        reports={}
        for seed,gain in ((17,.03),(29,.01),(43,-.01)):
            reports[str(seed)]={'comparison':{'deltas':dict(deltas,combined_major_destroyed_recall=gain,dangerous_false_negative_count=-1),
                                              'checks':{'primary_improves':gain>0,'supported_severe_cells':False}}}
        value=report.seed_statistics(reports)
        self.assertEqual(value['improving_severe_recall_seeds'],2)
        self.assertEqual(value['registered_screen_passes'],0)
        self.assertAlmostEqual(value['paired_deltas']['combined_major_destroyed_recall']['mean'],.01)
        self.assertAlmostEqual(value['paired_deltas']['combined_major_destroyed_recall']['sample_sd'],.02)
        self.assertEqual(value['unique_buildings'],3242)
        self.assertFalse(value['independent_buildings_tripled'])
        self.assertFalse(value['keep_allowed'])
        self.assertEqual(value['scientific_decision'],'PENDING')


class OrchestrationTests(unittest.TestCase):
    def exercise(self, scenario):
        config=rt.read_json(rt.CONFIG)
        folds=[{'fold_id':f'fold{i}'} for i in range(5)]
        schedules={(seed,f['fold_id']):None for seed in (29,43) for f in folds}
        references={(seed,f['fold_id']):{'training':{'timing':{'total_wall_minutes':.001},'resolved_training_arguments':{'seed':seed}}}
                    for seed in (29,43) for f in folds}
        events=[]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);out=root/'outputs';out.mkdir()
            config_path=root/'config.json';rt.write_json(config_path,config)
            def resolve(c,f,block):
                seed,condition=rt.BLOCKS[block];rid=f"{f['fold_id']}__{condition}__seed{seed}"
                return {
                    'run_id': rid,
                    'manual_block': block,
                    'output_root': str(Path('outputs/runs') / rid),
                    'training': {'seed': seed},
                }

            def train(r,s,ref,checked,guard):
                events.append(('train',r['manual_block'],r['run_id']))
                if scenario=='partial': raise RuntimeError('fixture interruption')
                rt.write_json(root/r['output_root']/'training_complete.json',{'status':'PASS'})
            def verify(r,s):
                return {'resolved_training_arguments':{'seed':r['training']['seed']}}
            def evaluate(c,f,r,tr,*,cached_only):
                events.append(('eval',r['manual_block'],cached_only))
                if scenario=='corrupt' and cached_only: raise ValueError('corrupt complete cache')
                return {}
            def control(c,f,seed,s):
                events.append(('paired_control',seed))
                return references[(seed,f['fold_id'])]
            with (
                patch.multiple(driver, ROOT=root, OUTPUT=out, CONFIG=config_path, STATE=out / 'execution_state.json'),
                patch.multiple(rt, ROOT=root, OUTPUT=out, CONFIG=config_path),
                patch.object(rt, 'require_execution'),
                patch.object(rt, 'resolved_config', side_effect=resolve),
                patch.object(rt, 'run_training', side_effect=train),
                patch.object(rt, 'verify_training', side_effect=verify),
                patch.object(rt, 'evaluate_run', side_effect=evaluate),
                patch.object(rt, 'control_reference', side_effect=control),
                patch.object(driver, 'synchronize'),
                patch.object(report, 'block_report') as block_report,
                patch.object(report, 'aggregate') as aggregate,
                patch.object(report, 'verify_report'),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                args=(config,{'folds':folds},schedules,references,{})
                if scenario=='partial':
                    with self.assertRaisesRegex(RuntimeError,'interruption'):
                        driver.execute(*args,'shadow29',driver.Deadline(10000,clock=lambda:0))
                    with self.assertRaisesRegex(ValueError,'No automatic resume'):
                        driver.execute(*args,'shadow29',driver.Deadline(10000,clock=lambda:0))
                    self.assertEqual(len([x for x in events if x[0]=='train']),1)
                    self.assertFalse(block_report.called)
                    return
                self.assertEqual(driver.execute(*args,'shadow29',driver.Deadline(10000,clock=lambda:0)),0)
                state=rt.read_json(driver.STATE)
                self.assertEqual(state['blocks']['control43'],'NOT_STARTED')
                self.assertEqual(state['blocks']['shadow43'],'NOT_STARTED')
                self.assertFalse(aggregate.called)
                if scenario=='corrupt':
                    with self.assertRaisesRegex(ValueError,'corrupt complete cache'):
                        driver.execute(*args,'shadow29',driver.Deadline(10000,clock=lambda:0))
                    self.assertEqual(len([x for x in events if x[0]=='train']),5)
                    self.assertTrue(all(x[2] for x in events if x[0]=='eval' and x[2]))
                    return
                self.assertEqual(driver.execute(*args,'shadow29',driver.Deadline(10000,clock=lambda:0)),0)
                self.assertEqual(len([x for x in events if x[0]=='train']),5)
                self.assertEqual(driver.execute(*args,'control43',driver.Deadline(10000,clock=lambda:0)),0)
                self.assertFalse(aggregate.called)
                self.assertEqual(driver.execute(*args,'shadow43',driver.Deadline(10000,clock=lambda:0)),0)
                self.assertEqual(len([x for x in events if x[0]=='train']),15)
                self.assertEqual(aggregate.call_count,1)
                self.assertEqual(rt.read_json(driver.STATE)['status'],'COMPLETE')

    def test_three_manual_blocks_reuse_and_do_not_advance_automatically(self):
        self.exercise('complete')

    def test_partial_training_is_not_repeated(self):
        self.exercise('partial')

    def test_completed_cache_corruption_does_not_start_inference_or_training(self):
        self.exercise('corrupt')


if __name__ == '__main__':
    unittest.main()
