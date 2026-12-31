"""Synthetic checks for reducing a running trial without restarting its weights."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from uavdamage import _platform
from uavdamage.experiments.hybrid import uav_hybrid_dino_single as single
from uavdamage.experiments.hybrid import uav_hybrid_finetune as ft


class SingleDinoTests(unittest.TestCase):
    @contextmanager
    def fixture(self):
        with tempfile.TemporaryDirectory() as td, ExitStack() as stack:
            root=Path(td);out=root/'out';out.mkdir()
            state_path=root/'state.json';config=root/'config.json'
            ids=[single.KEPT]+[f'fold_0{i}_cancel' for i in range(2,6)]
            single.write(config,{'folds':[{'fold_id':fid} for fid in ids]})
            gate={'status':'RUNNING_MANUAL','progress':{'dinov3':{'fold':single.KEPT,'status':'RUNNING'},'mobilenet':{'status':'COMPLETED'}},
                'assistant_scientific_execution_authorized':False,'final_event_access_authorized':False,
                'launch_policy':{},'batch_authorization':{},'consumed_stages':['segment','mobilenet','dinov3']}
            single.write(state_path,{'hybrid_finetune_seed17':gate,'current_review_gate':{'batch_authorization':{}},'current_candidate':{},'hybrid_single_seed17':{'preserved':True}})
            single.write(out/'registration.json',{'unchanged':True})
            active=out/'models/dinov3'/single.KEPT;active.mkdir(parents=True)
            (active/'loss_history.json').write_text('active state\n')
            for name in ('yolov8_uav_execution_plan.md', 'yolov8_uav_phase11_individual_candidate_workflow.md'):
                (root / name).write_text('historical\n')
            for target, name, value in (
                (single, 'ROOT', root),
                (single, 'OUT', out),
                (single, 'STATE', state_path),
                (single, 'CONFIG', config),
                (ft, 'OUT', out),
            ):
                stack.enter_context(patch.object(target,name,value))
            stack.enter_context(patch.object(single.subprocess,'check_output',return_value='miguel/uav-preprocessing\n'))
            yield root,out,state_path,config,ids,active

    def apply(self,out):
        with (out/'execution.lock').open('a+') as lock:
            _platform.lock_exclusive(lock)
            return single.apply()

    def test_cancellation_guards_preserve_current_training_and_block_actual_later_fold_entry(self):
        with self.fixture() as (root,out,state,config,ids,active):
            before=(active/'loss_history.json').read_bytes();config_before=config.read_bytes()
            self.apply(out)
            self.assertEqual((active/'loss_history.json').read_bytes(),before)
            self.assertEqual(config.read_bytes(),config_before)
            self.assertEqual(sorted(p.name for p in active.iterdir()),['loss_history.json'])
            for fid in ids[1:]:
                with (
                    patch.object(ft, 'verify_cache', side_effect=AssertionError('No later mask processing')),
                    patch.object(ft, 'build_model', side_effect=AssertionError('No later model load')),
                ):
                    with self.assertRaisesRegex(RuntimeError,'Partial/completed fold'):
                        ft.run_fold({},'dinov3',{'info':{'fold_id':fid}}, {},lambda:None)
            self.assertTrue(single.read(state)['hybrid_single_seed17']['preserved'])

    def test_amendment_is_idempotent_and_does_not_rewrite_training_state(self):
        with self.fixture() as (root,out,state,config,ids,active):
            amendment=self.apply(out);before=state.read_bytes()
            self.assertEqual(single.apply(),amendment);self.assertEqual(state.read_bytes(),before)

    def test_existing_later_fold_is_never_overwritten(self):
        with self.fixture() as (root,out,state,config,ids,active):
            (out/'models/dinov3'/ids[2]).mkdir()
            with self.assertRaisesRegex(RuntimeError,'already exists'):self.apply(out)
            self.assertFalse((out/'single_dino_scope_20261007').exists())

    def test_different_running_fold_or_stopped_process_cannot_be_silently_amended(self):
        with self.fixture() as (root,out,state,config,ids,active):
            payload=single.read(state);payload['hybrid_finetune_seed17']['progress']['dinov3']['fold']=ids[1];single.write(state,payload)
            with self.assertRaisesRegex(RuntimeError,'first running fold'):self.apply(out)
        with self.fixture() as (root,out,state,config,ids,active):
            with self.assertRaisesRegex(RuntimeError,'no longer holds'):single.apply()

    def test_cancelled_fold_with_unexpected_work_is_rejected(self):
        with self.fixture() as (root,out,state,config,ids,active):
            self.apply(out);(out/'models/dinov3'/ids[1]/'unexpected.pt').write_text('synthetic')
            with self.assertRaisesRegex(RuntimeError,'contains model'):single.verify_amendment()

    def test_watcher_waits_for_execution_lock_before_review(self):
        with self.fixture() as (root,out,state,config,ids,active):
            self.apply(out)
            @contextmanager
            def lock():yield values.pop(0)
            values=[False,False,True]
            with (
                patch.object(single, 'execution_lock', lock),
                patch.object(single.time, 'sleep'),
                patch.object(single, 'review') as review,
            ):
                single.watch();review.assert_called_once()
            self.assertEqual(single.read(out/'single_dino_scope_20261007/controller_status.json')['status'],'COMPLETED_REDUCED_SCOPE')

    def test_incomplete_kept_training_is_not_declared_complete_or_resumed(self):
        with self.fixture() as (root,out,state,config,ids,active):
            self.apply(out);before=state.read_bytes()
            with self.assertRaisesRegex(RuntimeError,'incomplete'):single.watch()
            self.assertEqual(state.read_bytes(),before)
            self.assertEqual(single.read(out/'single_dino_scope_20261007/controller_status.json')['status'],'REVIEW_REQUIRED')

    def test_offline_report_pairs_only_kept_source_and_preserves_five_mobile_results(self):
        with self.fixture() as (root,out,state,config,ids,active):
            self.apply(out)
            single.write(active/'complete.json',{'epoch':30})
            (out/'logs').mkdir();(out/'logs/all.log').write_text('Partial/completed fold; do not overwrite or resume\n')
            single.write(out/'comparison.json',{'original_five_source_mobile':'preserved'})
            (out/'resultado_es.md').write_text('Original five-source MobileNet report\n')
            single.write(out/'folds'/single.KEPT/'reference_predictions.json',[{'source':'kept'}])
            metrics={'pooled':{'macro_f1':.4,'weighted_f1':.5,'balanced_accuracy':.6,'combined_major_destroyed_recall':.7,'severe_false_negatives':2}}
            for model in ('mobilenet','dinov3'):single.write(out/'models'/model/single.KEPT/'metrics.json',metrics)
            for fid in ids:single.write(out/'models/mobilenet'/fid/'complete.json',{'epoch':30})
            folds=[{'info':{'fold_id':fid},'val':[{'sample_id':fid}]} for fid in ids]
            def forbid(*args,**kwargs):raise AssertionError('No training/forward during review')
            with (
                patch.object(ft, 'load_config', return_value={}),
                patch.object(ft, 'registration_check', return_value={'sources': {}, 'input_reference_pins': {}}),
                patch.object(ft, 'data', return_value=(folds, {}, {}, {})),
                patch.object(ft, 'verify_cache'),
                patch.object(ft, 'verify_fold') as verify,
                patch.object(ft.hybrid.common, 'grouped_metrics', return_value=metrics) as grouped,
                patch.object(ft.hybrid.common, 'safeguards', return_value={}),
                patch.object(ft, 'train_model', side_effect=forbid),
            ):
                single.review()
                dino_calls=[call for call in verify.call_args_list if call.args[1]=='dinov3']
                self.assertEqual(len(dino_calls),1);self.assertEqual(dino_calls[0].args[2]['info']['fold_id'],single.KEPT)
                self.assertEqual(grouped.call_args.args[0],[{'source':'kept'}])
            report=single.read(out/'single_dino_scope_20261007/comparison.json')
            self.assertEqual(report['validation_targets'],1);self.assertFalse(report['whole_source_dino_aggregate'])
            self.assertEqual(single.read(out/'comparison.json'),{'original_five_source_mobile':'preserved'})
            after=single.read(state)
            self.assertEqual(after['hybrid_finetune_seed17']['status'],'COMPLETED_REDUCED_SCOPE_REVIEW_PENDING')
            self.assertTrue(after['hybrid_single_seed17']['preserved'])
            self.assertFalse(after['hybrid_finetune_seed17']['batch_authorization']['authorized'])


if __name__=='__main__':unittest.main()
