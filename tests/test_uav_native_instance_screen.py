"""Offline technical checks; artificial inputs, no pretrained/scientific runs."""
import copy
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils.loss import BCEDiceLoss, E2ELoss, v8SegmentationLoss

from uavdamage.experiments.classification import uav_native_instance_screen as screen
from uavdamage.experiments.classification import run_uav_native_instance_screen as runner
from uavdamage.validity.uav_native_instance_validity import (
    NativeValiditySegmentationModel,
    NativeValiditySegmentationLoss,
    ValiditySemanticBCEDice,
)


def synthetic_batch():
    masks = torch.zeros(2, 40, 40)
    masks[:, 10:30, 10:30] = 1
    return {"img": torch.rand(2, 3, 160, 160), "batch_idx": torch.tensor([0., 1.]),
            "cls": torch.tensor([[2.], [3.]]), "bboxes": torch.tensor([[.5, .5, .5, .5]]*2),
            "masks": masks, "sem_masks": torch.stack([masks[0]*2, masks[1]*3]),
            "validity_masks": torch.ones(2, 160, 160)}


class NativeInstanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.c = screen.load_config()
        torch.manual_seed(17)

    def test_semantic_all_valid_matches_native_value_and_gradients(self):
        a = torch.randn(2, 4, 8, 8, requires_grad=True)
        b = a.detach().clone().requires_grad_()
        target = torch.randint(0, 2, a.shape).float()
        native = BCEDiceLoss()(a, target)
        masked = ValiditySemanticBCEDice()
        masked.validity = torch.ones(2, 160, 160)
        protected = masked(b, target)
        torch.testing.assert_close(native, protected, rtol=0, atol=1e-7)
        native.backward(); protected.backward()
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=1e-8)

    def test_invalid_semantic_logits_targets_and_gradients_have_no_effect(self):
        logits = torch.randn(2, 4, 8, 8, requires_grad=True)
        target = torch.randint(0, 2, logits.shape).float()
        criterion = ValiditySemanticBCEDice()
        criterion.validity = torch.ones(2, 16, 16)
        criterion.validity[:, :, :8] = 0
        loss = criterion(logits, target)
        changed_logits, changed_target = logits.detach().clone(), target.clone()
        changed_logits[:, :, :, :4] = -700
        changed_target[:, :, :, :4] = 1-changed_target[:, :, :, :4]
        torch.testing.assert_close(loss.detach(), criterion(changed_logits, changed_target), rtol=0, atol=0)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad[:, :, :, :4], torch.zeros_like(logits.grad[:, :, :, :4])))
        self.assertTrue((logits.grad[:, :, :, 4:] != 0).any())

    def test_semantic_no_valid_pixels_returns_zero_gradient(self):
        criterion = ValiditySemanticBCEDice(); criterion.validity = torch.zeros(2, 8, 8)
        logits = torch.randn(2, 4, 8, 8, requires_grad=True)
        value = criterion(logits, torch.zeros_like(logits))
        self.assertEqual(value.item(), 0)
        value.backward(); self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_semantic_ignores_an_entire_invalid_sample(self):
        criterion = ValiditySemanticBCEDice(); criterion.validity = torch.ones(2, 8, 8)
        criterion.validity[1] = 0
        a = torch.randn(2, 4, 8, 8); target = torch.zeros_like(a)
        value = criterion(a, target)
        criterion.validity = torch.ones(1, 8, 8)
        torch.testing.assert_close(value, criterion(a[:1], target[:1]))

    def test_semantic_missing_nonbinary_or_misaligned_validity_fails(self):
        criterion = ValiditySemanticBCEDice(); value = torch.zeros(1, 4, 8, 8)
        with self.assertRaises(RuntimeError): criterion(value, value)
        for validity in (torch.full((1, 8, 8), .5), torch.ones(2, 8, 8)):
            criterion.validity = validity
            with self.assertRaises(ValueError): criterion(value, value)

    def test_both_native_architectures_loss_backward_and_all_valid_parity(self):
        for name in ("yolo11n-seg.yaml", "yolo26n-seg.yaml"):
            with self.subTest(name=name):
                model = NativeValiditySegmentationModel(name, nc=4, verbose=False)
                model.args = get_cfg()
                batch = synthetic_batch()
                preds = model(batch["img"])
                native = E2ELoss(model, v8SegmentationLoss) if model.end2end else v8SegmentationLoss(model)
                protected = model.init_criterion()
                expected, _ = native(preds, batch)
                actual, _ = protected(preds, batch)
                torch.testing.assert_close(expected, actual, rtol=0, atol=1e-6)
                actual.sum().backward()
                self.assertTrue(model.model[0].conv.weight.grad.abs().sum() > 0)
                if model.end2end:
                    self.assertIsInstance(protected.one2many, NativeValiditySegmentationLoss)
                    self.assertIsInstance(protected.one2one, NativeValiditySegmentationLoss)
                    old = protected.o2m
                    protected.update(); self.assertLess(protected.o2m, old)
                    self.assertTrue(model.model[-1].one2one_cv3[0][-1].weight.grad.abs().sum() > 0)

    def test_yolo26_auxiliary_semantic_and_instance_proto_ignore_gradients(self):
        model = NativeValiditySegmentationModel("yolo26n-seg.yaml", nc=4, verbose=False)
        model.args = get_cfg(); batch = synthetic_batch()
        batch["validity_masks"][:, :, :80] = 0
        preds = model(batch["img"])
        proto, semantic = preds["one2many"]["proto"]
        proto.retain_grad(); semantic.retain_grad()
        loss, _ = model.init_criterion()(preds, batch)
        loss.sum().backward()
        for tensor in (proto, semantic):
            half = tensor.shape[-1] // 2
            self.assertTrue(torch.equal(tensor.grad[:, :, :, :half], torch.zeros_like(tensor.grad[:, :, :, :half])))
            self.assertTrue((tensor.grad[:, :, :, half:] != 0).any())

    def test_both_heads_refuse_missing_alpha_and_clear_temporary_state(self):
        model = NativeValiditySegmentationModel("yolo26n-seg.yaml", nc=4, verbose=False)
        model.args = get_cfg(); batch = synthetic_batch(); preds = model(batch["img"])
        criterion = model.init_criterion(); batch.pop("validity_masks")
        with self.assertRaises(KeyError): criterion(preds, batch)
        self.assertIsNone(criterion.one2many.bcedice_loss.validity)
        self.assertFalse(hasattr(criterion.one2many, "_validity_masks"))

    def test_pretrained_transfer_keeps_backbone_masks_and_rejects_topology_change(self):
        for name in ("yolo11n-seg.yaml", "yolo26n-seg.yaml"):
            source = SegmentationModel(name, nc=80, verbose=False)
            target = NativeValiditySegmentationModel(name, nc=4, verbose=False)
            report = screen.transfer_report(target, source)
            self.assertTrue(report["all_compatible_weights_exact"])
            torch.testing.assert_close(target.model[0].conv.weight, source.model[0].conv.weight)
            source.model[0].conv.weight = torch.nn.Parameter(source.model[0].conv.weight[:1])
            with self.assertRaises(RuntimeError): screen.transfer_report(target, source)

    def test_closed_gates_prevent_model_loading_and_cross_candidate_actions(self):
        state = {"current_candidate": {"candidate_id": self.c["experiment_id"]},
                 "native_instance_screen_seed17": {"final_event_access_authorized": False,
                                                  "authorized_action": None, "authorized_model": None}}
        for action in ("check-weights", "timing", "run"):
            with self.assertRaises(RuntimeError): screen.authorization(self.c, "yolo26n", action, state)
        state["native_instance_screen_seed17"].update(
            authorized_action="run",
            authorized_model="yolo26n",
            authorization_evidence="explicit test fixture",
            authorization_date="synthetic",
        )
        screen.authorization(self.c, "yolo26n", "run", state)
        with self.assertRaises(RuntimeError): screen.authorization(self.c, "yolo11n", "run", state)
        with self.assertRaises(RuntimeError): screen.authorization(self.c, "rtmdet_ins_tiny", "run", state)

    def test_scientific_arguments_preserve_control_and_distinct_native_heads(self):
        fold = {"info": {"dataset_yaml":"synthetic/dataset.yaml"}}
        for model_id in screen.YOLO_MODELS:
            args = screen.training_arguments(self.c, fold, model_id, Path('/tmp/native-synthetic'))
            self.assertEqual((args['epochs'],args['imgsz'],args['seed']), (30,160,17))
            self.assertEqual(args['end2end'],model_id=='yolo26n')
            self.assertFalse(args['resume']); self.assertIsNone(args['freeze'])
            self.assertTrue(all(args[k]==0 for k in self.c['training']['augmentation']))
        timing=screen.training_arguments(self.c,fold,'yolo26n',Path('/tmp/native-synthetic'),timing=True)
        self.assertFalse(timing['val']); self.assertEqual(timing['epochs'],1)

    def test_completed_model_is_verified_without_training(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(screen, 'OUT', Path(tmp)),
            patch.object(screen, 'verify_result') as verify,
            patch.object(runner, 'fit') as fit,
        ):
            path=Path(tmp)/'models/yolo26n';path.mkdir(parents=True);(path/'complete.json').write_text('{}')
            runner.scientific_run(self.c,'yolo26n');verify.assert_called_once();fit.assert_not_called()

    def test_partial_scientific_result_is_not_overwritten(self):
        gate={'authorized_new_runs':5}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(screen, 'OUT', Path(tmp)),
            patch.object(screen, 'authorization', return_value=gate),
            patch.object(screen, 'technical_receipt_check'),
            patch.object(screen, 'read_json', return_value={'config_sha256': 'same', 'sources': {}}),
            patch.object(screen, 'sha256', return_value='same'),
            patch.object(screen, 'source_pins', return_value={}),
        ):
            (Path(tmp)/'models/yolo26n').mkdir(parents=True)
            with self.assertRaises(RuntimeError): runner.scientific_run(self.c,'yolo26n')

    def test_native_prediction_runs_before_ground_truth_and_saves_all_instances(self):
        mask=np.zeros((160,160),bool);mask[40:80,40:80]=True
        class Boxes:
            cls=torch.tensor([2.,0.]);conf=torch.tensor([.6,.9]);xyxy=torch.tensor([[40.,40.,80.,80.]]*2)
            def __len__(self):return 2
        class Result:
            boxes=Boxes()
            class masks:
                data=torch.tensor(np.stack([mask,mask]))
        called=[]
        class Model:
            def predict(self,*a,**k):
                called.append('prediction'); self.kwargs=k; return [Result()]
        model=Model()
        r = {
            'sample_id': 'synthetic',
            'class_id': '2',
            'label': 'major damage',
            'source_file': 'synthetic.tif',
            'event': 'Hurricane Ian',
            'image_path': 'synthetic.png',
        }

        def supervision(*a):
            self.assertEqual(called,['prediction']);return mask,mask,np.ones_like(mask)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(screen.common, 'load_supervision', side_effect=supervision),
        ):
            folder=Path(tmp);records=screen.evaluate_yolo(self.c,model,[r],{'manifest':folder/'manifest.csv'},{'synthetic':folder/'gt.png'},folder,[],'yolo26n')
            self.assertEqual([p['class_id'] for p in records[0]['predictions']],[0,2])
            self.assertTrue(model.kwargs['end2end'])
            self.assertEqual(len(screen.common.load_instances(folder/'masks/synthetic.npz')),2)

    def test_mutated_weight_fails_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(screen,'OUT',Path(tmp)):
            p=screen.weight_path(self.c,'yolo26n');p.parent.mkdir(parents=True);p.write_bytes(b'not a checkpoint')
            with self.assertRaises(RuntimeError): screen.verified_weight(self.c,'yolo26n')

    def test_native_trainer_does_not_evaluate_best_checkpoint(self):
        trainer=runner.trainer_class().__new__(runner.trainer_class())
        self.assertIsNone(trainer.final_eval())

    def test_partial_gate_also_blocks_a_different_model(self):
        state={'current_candidate':{'candidate_id':self.c['experiment_id']},'native_instance_screen_seed17':{
            'status':'PARTIAL_REQUIRES_REVIEW','final_event_access_authorized':False,
            'authorized_action':'run','authorized_model':'yolo11n','authorization_evidence':'fixture','authorization_date':'synthetic'}}
        with self.assertRaises(RuntimeError):screen.authorization(self.c,'yolo11n','run',state)

    def test_offline_launcher_blocks_external_requests(self):
        import requests
        import urllib.request
        import socket
        with runner.offline_execution():
            for request in (lambda:requests.get('https://example.invalid'),
                            lambda:urllib.request.urlopen('https://example.invalid'),
                            lambda:socket.create_connection(('example.invalid',443))):
                with self.assertRaises(RuntimeError):request()

    def test_real_native_loader_and_optimizer_on_artificial_images_only(self):
        from PIL import Image
        from ultralytics import YOLO
        for model_id in screen.YOLO_MODELS:
            with self.subTest(model=model_id), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); dataset=root/'dataset'
                for role in ('train','val'):
                    for kind in ('images','labels','validity'):(dataset/kind/role).mkdir(parents=True)
                    for k in range(4):
                        rgb=np.full((160,160,3),70+30*k,np.uint8)
                        valid=np.full((160,160),255,np.uint8);valid[:,:20]=0;rgb[:,:20]=0
                        Image.fromarray(rgb).save(dataset/'images'/role/f'{k}.png')
                        Image.fromarray(valid).save(dataset/'validity'/role/f'{k}.valid.png')
                        (dataset/'labels'/role/f'{k}.txt').write_text(f'{k} .25 .25 .75 .25 .75 .75 .25 .75\n')
                yaml=dataset/'dataset.yaml'
                yaml.write_text(
                    f'path: {dataset}\ntrain: images/train\nval: images/val\nnames: [no damage, minor damage, '
                    f'major damage, destroyed]\n'
                )
                weight=root/'synthetic.pt'
                with contextlib.redirect_stdout(io.StringIO()),runner.offline_execution():
                    model=YOLO(self.c['models'][model_id]['architecture'],task='segment');model.save(weight)
                    c=copy.deepcopy(self.c);c['training'].update(batch=2,threads=1)
                    folder=root/'timing';folder.mkdir()
                    with (
                        patch.object(screen, 'verified_weight', return_value=weight),
                        patch(
                            'ultralytics.models.yolo.segment.val.SegmentationValidator.__call__',
                            side_effect=AssertionError('Timing must not run validation'),
                        ),
                    ):
                        result=runner.fit(c,{'info':{'dataset_yaml':str(yaml),'fold_id':'artificial'}},model_id,folder,timing=True)
                self.assertEqual(result['optimizer'],'AdamW')
                self.assertTrue(result['native_transfer']['all_compatible_weights_exact'])
                self.assertFalse(result['quality_metrics_read'])
                self.assertEqual(result['status'],'TIMING_ONLY_QUALITY_METRICS_PROHIBITED')

    def test_five_fold_launcher_cached_mask_verification_and_tamper_rejection(self):
        from PIL import Image

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(screen, 'OUT', Path(tmp)),
            patch.object(screen, 'source_pins', return_value={}),
        ):
            root=Path(tmp);target=np.zeros((160,160),np.uint8);target[40:120,40:120]=255
            Image.fromarray(target).save(root/'gt.png');Image.fromarray(np.full_like(target,255)).save(root/'valid.png')
            rows=[{'sample_id':f's{k}','class_id':str(k%4),'label':self.c['classes'][k%4],
                   'source_file':f'source{k}.tif','event':'Hurricane Ian','image_path':f's{k}.png',
                   'validity_path':'valid.png','supervised_polygon_pixel_count':'6400'} for k in range(5)]
            folds = [
                {'info': {'fold_id': f'fold{k}'}, 'manifest': root / 'manifest.csv', 'rows': rows, 'val': [r]}
                for k, r in enumerate(rows)
            ]
            targets={r['sample_id']:root/'gt.png' for r in rows}
            audit={'representative_sample_ids':[]}
            class Model:
                def predict(self,path,**kwargs):
                    k=int(Path(path).stem[1:])%4
                    class Boxes:
                        cls=torch.tensor([k]);conf=torch.tensor([.9]);xyxy=torch.tensor([[40.,40.,120.,120.]])
                        def __len__(self):return 1
                    class Result:
                        boxes=Boxes()
                        class masks:data=torch.tensor((target>0)[None])
                    return [Result()]
            def fit(*a,**k):return {'training_seconds':1.},Model()
            timing={'config_sha256':screen.sha256(screen.CONFIG),'sources':{}}
            (root/'timing/yolo26n').mkdir(parents=True);screen.write_json(root/'timing/yolo26n/timing.json',timing)
            with (
                patch.object(screen, 'authorization', return_value={'authorized_new_runs': 5}),
                patch.object(screen, 'technical_receipt_check'),
                patch.object(screen.common, 'data_and_targets', return_value=(folds, targets, audit, {})),
                patch.object(runner, 'progress') as progress,
                patch.object(runner, 'fit', side_effect=fit) as fitted,
                patch.object(screen, 'comparison', return_value=root / 'comparison.md'),
            ):
                runner.scientific_run(self.c,'yolo26n')
                self.assertEqual(fitted.call_count,5)
                self.assertEqual(progress.call_args.args,('yolo26n','COMPLETED'))
                self.assertEqual(screen.verify_result(self.c,'yolo26n')['pooled']['building_coverage'],1)
                path=root/'models/yolo26n/fold0/masks/s0.npz';path.write_bytes(b'modified')
                with self.assertRaises(RuntimeError):screen.verify_result(self.c,'yolo26n')

    def test_changed_reference_metrics_are_rejected(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(screen, 'OUT', Path(tmp)),
            patch.object(screen, 'source_pins', return_value={}),
            patch.object(screen.shared.metrics, 'branch_check'),
            patch.object(screen, 'environment_check'),
        ):
            root=Path(tmp);path=root/'reference_metrics.json';path.write_text('{"macro_f1":0.2}')
            screen.write_json(root/'registration.json',{'sources':{},'reference_artifacts':{},'reference_metrics_sha256':screen.sha256(path)})
            screen.registration_check(self.c)
            path.write_text('{"macro_f1":0.9}')
            with self.assertRaises(RuntimeError):screen.registration_check(self.c)


if __name__=='__main__':unittest.main()
