"""Synthetic checks of full-network updates, pixels, budgets and direct launch."""
from copy import deepcopy
from contextlib import ExitStack, contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from uavdamage import _platform
from uavdamage.experiments.hybrid import uav_hybrid_finetune as ft
from uavdamage.experiments.hybrid import run_uav_hybrid_finetune as run


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Flatten(),nn.Linear(3*4*4,8),nn.Tanh())
        self.classifier=nn.Linear(8,4)

    def forward(self,x):
        return self.classifier(self.features(nn.functional.adaptive_avg_pool2d(x,(4,4))))


class ToyDataset:
    def __init__(self):
        self.items=[{"sample_id":str(i)} for i in range(4)]
        self.values=torch.rand(4,3,4,4)

    def __len__(self):return 4
    def __getitem__(self,i):return self.values[i],i


class FullTrainingTests(unittest.TestCase):
    def setUp(self):
        self.c=ft.load_config()
        torch.set_num_threads(1)

    def test_actual_mobilenet_and_dino_backbones_receive_gradients_and_change(self):
        for name in ft.MODELS:
            with (
                self.subTest(model=name),
                run.offline_execution(),
                patch('torch.load', side_effect=AssertionError('No scientific weight load')),
            ):
                model=ft.build_model(self.c,name,synthetic=True)
                self.assertTrue(all(p.requires_grad for p in model.parameters()))
                self.assertTrue(model.training)
                body=ft.backbone(model,name)
                initial=ft.classifier.state_hash(body)
                opt=torch.optim.AdamW(model.parameters(),lr=.0003)
                loss=nn.functional.cross_entropy(model(torch.rand(2,3,160,160)),torch.tensor([0,3]))
                loss.backward()
                self.assertTrue(any(p.grad is not None and p.grad.abs().max().item()>0 for p in body.parameters()))
                opt.step()
                self.assertNotEqual(initial,ft.classifier.state_hash(body))
                if name=='mobilenet':self.assertEqual(sum(p.numel() for p in model.parameters()),1521956)
                del model,opt

    def test_all30_epochs_revisit_pixels_and_preserve_full_final_model(self):
        c=deepcopy(self.c);c['training']['batch_size']=2
        train,val=ToyDataset(),ToyDataset();model=ToyModel();validation_modes=[]
        def evaluate(probabilities):
            validation_modes.append(model.training)
            self.assertEqual(probabilities.shape,(4,4))
            return .8
        with tempfile.TemporaryDirectory() as td,patch.object(ft,'space_check'):
            folder=Path(td)
            _,evidence=ft.train_epochs(c,model,'mobilenet',train,val,folder,evaluate,lambda:None)
            history=ft.read_json(folder/'loss_history.json')
            self.assertEqual(len(history),30)
            self.assertEqual(evidence['total_optimizer_steps'],60)
            self.assertEqual(evidence['total_presentations'],120)
            self.assertTrue(evidence['backbone_changed'])
            self.assertEqual(validation_modes,[False]*30)
            done=torch.load(folder/'epoch30.pt',weights_only=True)
            self.assertEqual(done['epoch'],30)
            self.assertIn('features.1.weight',done['state_dict'])
            self.assertFalse((folder/'features.npy').exists())
            self.assertEqual(len(list(folder.glob('*.pt'))),1)

    def test_frozen_backbone_rejected_before_training(self):
        model=ToyModel();model.features.requires_grad_(False)
        with tempfile.TemporaryDirectory() as td,self.assertRaisesRegex(RuntimeError,'frozen parameters'):
            ft.train_epochs(self.c,model,'mobilenet',ToyDataset(),ToyDataset(),Path(td),lambda _:0.,lambda:None)

    def test_logged_validation_loss_cannot_change_training_or_selected_epoch(self):
        original=ToyModel().state_dict();digests=[]
        train,val=ToyDataset(),ToyDataset()
        with tempfile.TemporaryDirectory() as td,patch.object(ft,'space_check'):
            for logged_loss in (.01,100.):
                model=ToyModel();model.load_state_dict(original);torch.manual_seed(17)
                folder=Path(td)/str(logged_loss);folder.mkdir()
                ft.train_epochs(self.c,model,'mobilenet',train,val,folder,lambda _:logged_loss,lambda:None)
                digests.append(ft.classifier.state_hash(model))
                self.assertEqual(len(ft.read_json(folder/'loss_history.json')),30)
            self.assertEqual(digests[0],digests[1])

    def test_storage_shortage_stops_before_writing(self):
        with (
            patch.object(ft.shutil, 'disk_usage', return_value=type('Disk', (), {'free': 0})()),
            self.assertRaisesRegex(RuntimeError, 'Insufficient space'),
        ):
            ft.space_check(self.c,'dinov3',5)

    def test_historical_full_training_settings_cannot_silently_change(self):
        c=deepcopy(self.c);c['training']['threads']=2
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'config.json';ft.write_json(p,c)
            with patch.object(ft,'CONFIG',p),self.assertRaisesRegex(RuntimeError,'setting changed: threads'):
                ft.load_config()

    def test_cache_context_restores_historical_globals_on_failure(self):
        c=deepcopy(self.c);spec=c['folds'][0];fold={'info':{'fold_id':spec['fold_id']}}
        before=ft.hybrid.OUT,ft.hybrid.CONFIG
        with self.assertRaises(ValueError):
            with ft.cache_context(c,fold):
                self.assertEqual(ft.hybrid.OUT,ft.ROOT/spec['reuse_cache'])
                raise ValueError('check restoration')
        self.assertEqual((ft.hybrid.OUT,ft.hybrid.CONFIG),before)

    def test_new_fold_uses_its_own_train_only_checkpoint(self):
        fold={'info':{'fold_id':self.c['folds'][-1]['fold_id']}}
        c=ft.fold_config(self.c,fold)
        self.assertEqual(c['segmenter']['checkpoint'],self.c['folds'][-1]['checkpoint'])
        self.assertNotEqual(c['segmenter']['checkpoint'],self.c['segmenter']['checkpoint'])

    def test_shared_receipt_tamper_stops_before_cache_read(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(ft, 'OUT', Path(td)),
            patch.object(ft, 'verify_cache') as check,
        ):
            ft.write_json(Path(td)/'segmentation_complete.json',{'config_sha256':'changed','folds':{}})
            with self.assertRaisesRegex(RuntimeError,'config changed'):ft.verify_all_caches(self.c,[],{})
            check.assert_not_called()


class PixelDatasetTests(unittest.TestCase):
    def test_inputs_use_prediction_only_alpha_and_all_validation_proposals(self):
        c=ft.load_config()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);mask=np.zeros((160,160),bool);mask[1:3,1:3]=True
            rgb=np.full((160,160,3),200,np.uint8);valid=np.full((160,160),255,np.uint8);valid[1,1]=0
            Image.fromarray(rgb).save(p/'rgb.png');Image.fromarray(valid).save(p/'valid.png')
            rows=[]
            for sid,split,label in [('train','TRAIN','2'),('val','VALIDATION','3')]:
                rows.append(
                    {
                        'sample_id': sid,
                        'future_split': split,
                        'class_id': label,
                        'image_path': 'rgb.png',
                        'validity_path': 'valid.png',
                        'polygon': 'not used',
                    }
                )
                ft.hybrid.common.save_instances(p/'segmentation/masks'/f'{sid}.npz',[{'mask':mask,'confidence':.9,'class_id':0},{'mask':mask,'confidence':.01,'class_id':1}])
            fold={'manifest':p/'manifest.csv','rows':rows}
            with patch.object(ft,'cache_root',return_value=p):
                train=ft.ProposalDataset(c,fold,'TRAIN',{'train':0})
                val=ft.ProposalDataset(c,fold,'VALIDATION',{'train':0})
                self.assertEqual(len(train),1);self.assertEqual(len(val),2)
                image,label=train[0];self.assertEqual(label,2);self.assertEqual(tuple(image.shape),(3,160,160))
                black=ft.hybrid.shared.metrics.normalize_rgb(np.zeros((160,160,3),np.uint8),c)
                torch.testing.assert_close(image[:,0,0],black[:,0,0])
                before=image.clone();rows[0]['polygon']='changed annotation';rows[0]['class_id']='0'
                after,_=train[0];torch.testing.assert_close(before,after)
                empty=ft.ProposalDataset(c,fold,'TRAIN',{'train':None});self.assertEqual(len(empty),0)

    def test_complete_artificial_image_training_and_offline_reconstruction(self):
        c=ft.load_config();c['folds']=[deepcopy(c['folds'][0])];c['folds'][0]['reuse_cache']=None
        with tempfile.TemporaryDirectory() as td,patch.object(ft,'OUT',Path(td)),patch.object(ft,'space_check'):
            p=Path(td);fid=c['folds'][0]['fold_id'];cache=p/'folds'/fid
            rows=[];targets={};associations={};reference=[]
            mask=np.zeros((160,160),bool);mask[40:60,40:60]=True
            for split in ('TRAIN','VALIDATION'):
                for k in range(4):
                    sid=f'{split.lower()}_{k}'
                    row={'sample_id':sid,'class_id':str(k),'label':ft.hybrid.shared.metrics.CLASSES[k],
                        'source_file':'synthetic.tif','event':'Hurricane Ian','future_split':split,
                        'image_path':f'{sid}.png','validity_path':f'{sid}_valid.png','supervised_polygon_pixel_count':'400'}
                    rows.append(row)
                    Image.fromarray(np.full((160,160,3),30+k*50,np.uint8)).save(p/row['image_path'])
                    Image.fromarray(np.full((160,160),255,np.uint8)).save(p/row['validity_path'])
                    targets[sid]=p/f'{sid}_target.png';Image.fromarray(mask.astype(np.uint8)*255).save(targets[sid])
                    instances=[{'mask':mask,'class_id':0,'confidence':.4 if split=='VALIDATION' and k==3 else .8}]
                    if split=='VALIDATION':instances.append({'mask':mask,'class_id':0,'confidence':.01})
                    ft.hybrid.common.save_instances(cache/'segmentation/masks'/f'{sid}.npz',instances)
                    if split=='TRAIN':associations[sid]=0
                    else:reference.append(ft.hybrid.common.evaluate_instances(row,instances,mask,np.ones_like(mask)))
            ft.write_json(cache/'segmentation/training_associations.json',associations)
            ft.write_json(cache/'segmentation/complete.json',{'synthetic':True})
            ft.write_json(cache/'reference_predictions.json',reference)
            ft.write_json(cache/'reference_metrics.json',ft.hybrid.common.grouped_metrics(reference,c))
            ft.write_json(cache/'registration.json',{'representatives':[r['sample_id'] for r in rows[4:]]})
            fold={'info':{'fold_id':fid},'manifest':p/'manifest.csv','rows':rows,'train':rows[:4],'val':rows[4:]}
            with (
                patch.object(ft, 'verify_cache', return_value=associations),
                patch.object(ft, 'build_model', return_value=ToyModel()),
            ):
                ft.run_fold(c,'mobilenet',fold,targets,lambda:None)
            records,conditional=ft.verify_fold(c,'mobilenet',fold,targets)
            self.assertEqual(len(records),4);self.assertEqual(len(conditional),3)
            folder=p/'models/mobilenet'/fid
            self.assertEqual(ft.read_json(folder/'metrics.json')['pooled']['missed_targets'],1)
            self.assertTrue((folder/'loss_curves.png').exists())
            self.assertTrue(ft.read_json(folder/'training_evidence.json')['backbone_changed'])
            ft.comparison(c,[fold],targets)
            before=ft.sha256(folder/'epoch30.pt')
            with patch.object(torch.nn.Module,'_call_impl',side_effect=AssertionError('No forward in review')):
                ft.verify_fold(c,'mobilenet',fold,targets)
            self.assertEqual(ft.sha256(folder/'epoch30.pt'),before)
            (folder/'epoch30.pt').write_bytes(b'changed synthetic checkpoint')
            with self.assertRaisesRegex(RuntimeError,'altered'):ft.verify_fold(c,'mobilenet',fold,targets)


class LaunchTests(unittest.TestCase):
    def fixture(self,p,status='PREPARED'):
        c={'experiment_id':ft.EXPERIMENT,'folds':[{'fold_id':'fake','reuse_cache':None}],
           'authorization':{'evidence':'train all layers'}}
        state={'current_candidate':{'candidate_id':ft.EXPERIMENT},'current_review_gate':{},
            'hybrid_finetune_seed17':{'status':status,'preparation_authorized':True,
                'assistant_scientific_execution_authorized':False,'final_event_access_authorized':False,
                'consumed_stages':[],'launch_policy':{'mode':'MANUAL_COMMAND_NO_CONFIRMATION','confirmation_required':False,'config_sha256':'fixed'}}}
        ft.write_json(p/'state.json',state)
        for name in ('yolov8_uav_execution_plan.md', 'yolov8_uav_phase11_individual_candidate_workflow.md'):
            (p / name).write_text('historical\n')
        out=p/'out';out.mkdir();ft.write_json(out/'segmentation_complete.json',{'config_sha256':'fixed'})
        return c,out

    def test_each_named_classifier_starts_without_input_and_only_that_model(self):
        for action in ft.MODELS:
            with self.subTest(action=action),tempfile.TemporaryDirectory() as td:
                p=Path(td);c,out=self.fixture(p);folds=[{'info':{'fold_id':'fake'}}]
                with (
                    patch.object(ft, 'STATE', p / 'state.json'),
                    patch.object(ft, 'OUT', out),
                    patch.object(ft, 'load_config', return_value=c),
                    patch.object(ft, 'registration_check'),
                    patch.object(ft.classifier, 'branch_check'),
                    patch.object(ft, 'data', return_value=(folds, {}, {}, {})),
                    patch.object(ft, 'cache_root', return_value=p / 'cache'),
                    patch.object(ft, 'verify_all_caches'),
                    patch.object(ft, 'space_check'),
                    patch.object(ft, 'sha256', return_value='fixed'),
                    patch.object(ft, 'train_model') as train,
                    patch.object(ft, 'comparison', return_value=out / 'resultado_es.md'),
                    patch('builtins.input', side_effect=AssertionError('No prompt')),
                ):
                    run.main([action]);self.assertEqual(train.call_count,1);self.assertEqual(train.call_args.args[1],action)
                    receipt=ft.read_json(out/f'launch_{action}.json');self.assertEqual(receipt['authorization_method'],'MANUAL_COMMAND_NO_CONFIRMATION')
                    self.assertFalse((out/f'launch_{"dinov3" if action=="mobilenet" else "mobilenet"}.json').exists())

    def test_partial_stage_rejects_launch_without_consuming_it(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);c,out=self.fixture(p,'PARTIAL_REQUIRES_REVIEW')
            with (
                patch.object(ft, 'STATE', p / 'state.json'),
                patch.object(ft, 'OUT', out),
                patch.object(ft, 'sha256', return_value='fixed'),
                self.assertRaisesRegex(RuntimeError, 'partial'),
            ):
                run.state_gate(c,'mobilenet')
            self.assertFalse((out/'launch_mobilenet.json').exists())

    def test_completed_commands_only_verify(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);c,out=self.fixture(p);folds=[{'info':{'fold_id':'fake'}}]
            with (
                patch.object(ft, 'OUT', out),
                patch.object(ft, 'load_config', return_value=c),
                patch.object(ft, 'registration_check'),
                patch.object(ft.classifier, 'branch_check'),
                patch.object(ft, 'data', return_value=(folds, {}, {}, {})),
                patch.object(run, 'complete_action', return_value=True),
                patch.object(ft, 'cache_root', return_value=p / 'cache'),
                patch.object(ft, 'verify_all_caches'),
                patch.object(ft, 'train_model', side_effect=AssertionError('No repeat')),
                patch.object(ft, 'comparison', return_value=out / 'result.md'),
            ):
                run.main(['dinov3'])
            self.assertFalse((out/'launch_dinov3.json').exists())

    def test_runtime_error_preserves_log_receipt_and_blocks_later_stage(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);c,out=self.fixture(p);folds=[{'info':{'fold_id':'fake'}}]
            with (
                patch.object(ft, 'STATE', p / 'state.json'),
                patch.object(ft, 'OUT', out),
                patch.object(ft, 'load_config', return_value=c),
                patch.object(ft, 'registration_check'),
                patch.object(ft.classifier, 'branch_check'),
                patch.object(ft, 'data', return_value=(folds, {}, {}, {})),
                patch.object(ft, 'verify_all_caches'),
                patch.object(ft, 'space_check'),
                patch.object(ft, 'sha256', return_value='fixed'),
                patch.object(ft, 'train_model', side_effect=RuntimeError('synthetic interrupted training')),
            ):
                with self.assertRaisesRegex(RuntimeError,'synthetic interrupted'):run.main(['mobilenet'])
                self.assertIn('synthetic interrupted',(out/'logs/mobilenet.log').read_text())
                self.assertTrue((out/'launch_mobilenet.json').exists())
                self.assertEqual(ft.read_json(p/'state.json')['hybrid_finetune_seed17']['status'],'PARTIAL_REQUIRES_REVIEW')
                with self.assertRaisesRegex(RuntimeError,'partial'):run.state_gate(c,'dinov3')

    def test_no_download_through_network_guard(self):
        import urllib.request
        with run.offline_execution(),self.assertRaisesRegex(RuntimeError,'External access'):
            urllib.request.urlopen('https://example.com')


class OvernightTests(unittest.TestCase):
    @contextmanager
    def fixture(self, *, fail=None, authorization=True):
        with tempfile.TemporaryDirectory() as td, ExitStack() as stack:
            p=Path(td);c,out=LaunchTests().fixture(p)
            (out/'segmentation_complete.json').unlink()
            state=ft.read_json(p/'state.json')
            if authorization:
                state['hybrid_finetune_seed17']['batch_authorization'] = {
                    'authorized': True,
                    'stages': list(run.STAGES),
                    'config_sha256': 'fixed',
                    'confirmation_required': False,
                    'stop_on_error': True,
                    'evidence': 'Run the prepared experiments overnight with one command',
                }
            ft.write_json(p/'state.json',state)
            folds=[{'info':{'fold_id':'fake'}}];calls=[]
            def segment(c,folds,targets,update):
                calls.append('segment')
                if fail=='segment':raise RuntimeError('synthetic segmentation failure')
                ft.write_json(out/'segmentation_complete.json',{'config_sha256':'fixed'})
            def train(c,action,folds,targets,guard,update):
                calls.append(action);guard()
                if fail==action:
                    (out/'models'/action/'fake').mkdir(parents=True)
                    raise RuntimeError(f'synthetic {action} failure')
                ft.write_json(out/'models'/action/'fake/complete.json',{'synthetic':True})
            def comparison(*args):
                (out/'resultado_es.md').write_text('Synthetic report\n')
                return out/'resultado_es.md'
            replacements=(
                (ft,'STATE',p/'state.json'),(ft,'OUT',out),(ft,'load_config',lambda:c),
                (ft,'registration_check',lambda c:None),(ft.classifier,'branch_check',lambda:None),
                (ft,'data',lambda c:(folds,{}, {},{})),(ft,'cache_root',lambda *args:p/'cache'),
                (ft,'verify_all_caches',lambda *args:None),(ft,'space_check',lambda *args:None),
                (ft,'sha256',lambda *args:'fixed'),(ft,'segment',segment),(ft,'train_model',train),
                (ft,'comparison',comparison))
            for target,name,value in replacements:stack.enter_context(patch.object(target,name,value))
            stack.enter_context(patch('builtins.input',side_effect=AssertionError('No overnight prompt')))
            yield p,c,out,folds,calls

    def test_all_cli_runs_three_stages_in_order_with_receipts_logs_and_no_prompt(self):
        with self.fixture() as (p,c,out,folds,calls):
            run.main(['all'])
            self.assertEqual(calls,list(run.STAGES))
            for action in run.STAGES:
                receipt=ft.read_json(out/f'launch_{action}.json')
                self.assertEqual(receipt['authorization_method'],'MANUAL_BATCH_NO_CONFIRMATION')
                self.assertEqual(receipt['authorization_evidence'],ft.read_json(out/'launch_all.json')['authorization_evidence'])
                self.assertTrue((out/'logs'/f'{action}.log').exists())
            self.assertIn('COMPLETE: all',(out/'logs/all.log').read_text())
            self.assertIn('Direct start: dinov3',(out/'logs/all.log').read_text())
            self.assertEqual(ft.read_json(out/'batch_status.json')['status'],'COMPLETED')
            self.assertEqual(ft.read_json(out/'batch_complete.json')['scientific_decision'],'PENDING')
            self.assertEqual(ft.read_json(p/'state.json')['hybrid_finetune_seed17']['consumed_stages'],list(run.STAGES))

    def test_failure_at_each_stage_stops_later_stages_preserves_logs_and_blocks_retry(self):
        for failed in run.STAGES:
            with self.subTest(stage=failed),self.fixture(fail=failed) as (p,c,out,folds,calls):
                with self.assertRaisesRegex(RuntimeError,f'synthetic {failed}'):run.main(['all'])
                self.assertEqual(calls,list(run.STAGES[:run.STAGES.index(failed)+1]))
                self.assertIn(f'synthetic {failed}',(out/'logs/all.log').read_text())
                self.assertFalse((out/'batch_complete.json').exists())
                self.assertEqual(ft.read_json(out/'batch_status.json')['status'],'PARTIAL_REQUIRES_REVIEW')
                before=(p/'state.json').read_bytes()
                with self.assertRaisesRegex(RuntimeError,'partial'):run.main(['all'])
                self.assertEqual((p/'state.json').read_bytes(),before)

    def test_batch_requires_explicit_current_scope_authorization(self):
        with self.fixture(authorization=False) as (p,c,out,folds,calls):
            with self.assertRaisesRegex(RuntimeError,'authorized sequence'):run.main(['all'])
            self.assertEqual(calls,[]);self.assertFalse((out/'launch_all.json').exists())
        with self.fixture() as (p,c,out,folds,calls):
            state=ft.read_json(p/'state.json')
            state['hybrid_finetune_seed17']['batch_authorization']['stages']=['dinov3','mobilenet']
            ft.write_json(p/'state.json',state)
            with self.assertRaisesRegex(RuntimeError,'authorized sequence'):run.main(['all'])
            self.assertEqual(calls,[])

    def test_preexisting_partial_later_model_stops_before_any_scientific_stage(self):
        with self.fixture() as (p,c,out,folds,calls):
            (out/'models/dinov3/partial').mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError,'Partial directory'):run.main(['all'])
            self.assertEqual(calls,[]);self.assertFalse((out/'launch_all.json').exists())

    def test_source_change_between_stages_stops_without_starting_next_model(self):
        with self.fixture() as (p,c,out,folds,calls):
            with patch.object(ft,'registration_check',side_effect=[None,None,RuntimeError('synthetic source changed')]):
                with self.assertRaisesRegex(RuntimeError,'source changed'):run.main(['all'])
            self.assertEqual(calls,['segment']);self.assertFalse((out/'launch_mobilenet.json').exists())
            self.assertEqual(ft.read_json(p/'state.json')['hybrid_finetune_seed17']['status'],'PARTIAL_REQUIRES_REVIEW')

    def test_complete_batch_is_verified_without_retraining_or_overwriting_receipts(self):
        with self.fixture() as (p,c,out,folds,calls):
            run.main(['all']);before=(out/'batch_complete.json').read_bytes();calls.clear()
            run.main(['all'])
            self.assertEqual(calls,[]);self.assertEqual((out/'batch_complete.json').read_bytes(),before)

    def test_single_execution_lock_covers_entire_batch(self):
        with self.fixture() as (p,c,out,folds,calls):
            with (out/'execution.lock').open('a+') as lock:
                _platform.lock_exclusive(lock)
                with self.assertRaisesRegex(RuntimeError,'already running'):run.main(['all'])
            self.assertEqual(calls,[]);self.assertFalse((out/'launch_all.json').exists())


if __name__=='__main__':unittest.main()
