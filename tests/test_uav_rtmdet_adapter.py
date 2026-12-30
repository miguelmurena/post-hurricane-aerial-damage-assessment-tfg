"""Artificial-only native detector, alpha, transfer and execution-scope checks."""
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from mmdet.models.losses import DiceLoss

from uavdamage.experiments.rtmdet import uav_rtmdet_adapter as adapter
from uavdamage.experiments.rtmdet import uav_rtmdet_experiment as exp
from uavdamage.experiments.rtmdet import run_uav_rtmdet as runner


class AlphaTests(unittest.TestCase):
    def test_all_valid_matches_native_loss_and_gradient(self):
        torch.manual_seed(17)
        x = torch.randn(3, 40, 40, requires_grad=True)
        y = (torch.rand_like(x) > .5).float()
        native = DiceLoss(loss_weight=2., eps=5e-6)
        wrapped = adapter.AlphaDice(native)
        wrapped.validity = torch.ones_like(x, dtype=torch.bool)
        a, b = native(x, y, avg_factor=3), wrapped(x, y, avg_factor=3)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(torch.autograd.grad(a, x)[0], torch.autograd.grad(b, x)[0]))

    def test_invalid_pixels_have_zero_gradient_and_target_invariance(self):
        x = torch.randn(2, 40, 40, requires_grad=True)
        y = torch.zeros_like(x)
        y[:, 10:30, 10:30] = 1
        wrapped = adapter.AlphaDice(DiceLoss(loss_weight=2., eps=5e-6))
        valid = torch.ones_like(x, dtype=torch.bool)
        valid[:, :12] = False
        wrapped.validity = valid
        a = wrapped(x, y, avg_factor=2)
        changed = y.clone()
        changed[~valid] = 1 - changed[~valid]
        self.assertTrue(torch.equal(a, wrapped(x, changed, avg_factor=2)))
        grad = torch.autograd.grad(a, x)[0]
        self.assertEqual(torch.count_nonzero(grad[~valid]).item(), 0)
        self.assertGreater(torch.count_nonzero(grad[valid]).item(), 0)

    def test_fully_invalid_instance_has_zero_loss(self):
        x = torch.randn(1, 40, 40, requires_grad=True)
        wrapped = adapter.AlphaDice(DiceLoss(loss_weight=2.))
        wrapped.validity = torch.zeros_like(x, dtype=torch.bool)
        value = wrapped(x, torch.ones_like(x), avg_factor=1)
        self.assertEqual(value.item(), 0.)
        self.assertEqual(torch.count_nonzero(torch.autograd.grad(value, x)[0]).item(), 0)


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(17)
        with exp.offline():
            cls.model = adapter.build_model()

    @staticmethod
    def item():
        random = np.random.default_rng(17)
        rgb = random.integers(0, 256, (160, 160, 3), dtype=np.uint8)
        mask = np.zeros((160, 160), dtype=bool)
        mask[32:128, 32:128] = True
        valid = np.ones_like(mask)
        valid[:16] = False
        rgb[~valid] = 0
        return adapter.training_item(rgb, mask, valid, 2, [32, 32, 128, 128])

    def test_cpu_bn_and_bgr_normalization(self):
        self.assertFalse(any(isinstance(m, nn.SyncBatchNorm) for m in self.model.modules()))
        rgb = np.zeros((160, 160, 3), dtype=np.uint8)
        rgb[:] = [20, 50, 90]
        mask = valid = np.ones((160, 160), dtype=bool)
        image, sample = adapter.training_item(rgb, mask, valid, 0, [0, 0, 159, 159])
        batch = self.model.data_preprocessor(dict(inputs=[image], data_samples=[sample]), training=True)
        self.assertTrue(torch.allclose(batch['inputs'][0, :, 0, 0],
                                      (torch.tensor([90., 50., 20.]) - torch.tensor([103.53,116.28,123.675])) /
                                      torch.tensor([57.375,57.12,58.395])))

    def test_native_backward_checkpoint_and_rgb_prediction(self):
        with exp.offline():
            self.model.train()
            loss, components = adapter.batch_loss(self.model, [self.item(), self.item()])
            self.assertEqual(set(components), {'loss_cls', 'loss_bbox', 'loss_mask'})
            self.assertGreater(components['loss_mask'].item(), 0)
            loss.backward()
            self.assertTrue(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in self.model.parameters()))
            before = runner.model_hash(self.model)
            torch.optim.AdamW(self.model.parameters(), lr=.00025).step()
            self.assertNotEqual(before, runner.model_hash(self.model))
            self.model.zero_grad(set_to_none=True)
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / 'artificial.pt'
                torch.save(self.model.state_dict(), p)
                restored = adapter.build_model()
                restored.load_state_dict(torch.load(p, weights_only=True))
                self.assertEqual(runner.model_hash(self.model), runner.model_hash(restored))
                restored.eval()
                instances = adapter.predict_rgb(restored, np.zeros((160, 160, 3), dtype=np.uint8))
                self.assertLessEqual(len(instances), 300)
                for item in instances:
                    self.assertEqual(item['mask'].shape, (160, 160))
                    self.assertIn(item['class_id'], range(4))
            self.assertEqual(list(inspect.signature(adapter.predict_rgb).parameters), ['model', 'rgb'])

    def test_alpha_invalid_anchor_centers_excluded(self):
        head = self.model.bbox_head
        valid = torch.ones(160, 160, dtype=torch.bool)
        valid[:80] = False
        anchors, flags = head.get_anchors([(20,20),(10,10),(5,5)],
                                         [{**adapter.metadata(), 'alpha_valid': valid}], device='cpu')
        for points, keep in zip(anchors[0], flags[0]):
            self.assertFalse(bool(keep[points[:, 1] < 80].any()))
            self.assertTrue(bool(keep[points[:, 1] >= 80].all()))

    def test_full_native_losses_unchanged_when_all_alpha_valid(self):
        with exp.offline():
            native = adapter.MODELS.build(adapter.native_config(adapted=False))
            native.load_state_dict(self.model.state_dict(), strict=True)
            self.model.eval()
            native.eval()
            image, sample = self.item()
            sample.set_metainfo({'alpha_valid': torch.ones(160,160,dtype=torch.bool)})
            sample.gt_instances.set_metainfo({'alpha_valid': torch.ones(160,160,dtype=torch.bool)})
            a, parts_a = adapter.batch_loss(self.model, [(image, sample)])
            batch = native.data_preprocessor(dict(inputs=[image], data_samples=[sample]), training=True)
            raw = native.loss(batch['inputs'], batch['data_samples'])
            parts_b = {k: sum(v) if isinstance(v, list) else v for k,v in raw.items()}
            for name in parts_a:
                self.assertTrue(torch.equal(parts_a[name], parts_b[name]), name)

    def test_full_loss_ignores_changes_to_invalid_mask_targets(self):
        from mmdet.structures.mask import BitmapMasks
        self.model.eval()
        first, second = self.item(), self.item()
        masks = second[1].gt_instances.masks.masks.copy()
        masks[:, :16] = 1
        second[1].gt_instances.masks = BitmapMasks(masks,160,160)
        with exp.offline(), torch.no_grad():
            _, a = adapter.batch_loss(self.model, [first])
            _, b = adapter.batch_loss(self.model, [second])
        for name in a:
            self.assertTrue(torch.equal(a[name], b[name]), name)

    def test_missing_backbone_weights_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'bad.pt'
            state = dict(self.model.state_dict())
            state.pop(next(k for k in state if k.startswith('backbone.')))
            torch.save(dict(state_dict=state), p)
            with self.assertRaisesRegex(RuntimeError, 'backbone/mask'):
                adapter.transfer_weights(self.model, p)


class ScopeTests(unittest.TestCase):
    def test_config_scope_and_schedule(self):
        c = exp.load_config()
        self.assertEqual(c['protocol']['scientific_epochs'], 150)
        self.assertFalse(c['authorization']['assistant_scientific_execution'])
        self.assertGreater(runner.learning_rate(0, 100, c), 0)
        self.assertAlmostEqual(runner.learning_rate(2999, 100, c), c['training']['lr'] * .05)

    def test_consumed_action_rejected_and_other_candidate_rejected(self):
        state = {'current_candidate': {'candidate_id':'UAV-RTMDET-FIVE-ORTHO-R160-S17'},
                 'rtmdet_five_orthomosaics_seed17': {'execution_preparation_20261018':
                     dict(manual_terminal_only=True, assistant_scientific_execution_authorized=False,
                          final_event_access_authorized=False, timing_authorized=True, timing_consumed=False)}}
        with patch.object(exp, 'read_json', return_value=state), patch.object(exp, 'write_json'):
            runner.gate('timing', consume=True)
            with self.assertRaises(RuntimeError):
                runner.gate('timing')
            state['current_candidate']['candidate_id'] = 'other'
            with self.assertRaises(RuntimeError):
                runner.gate('science')

    def test_offline_execution_blocks_requests(self):
        import urllib.request
        with exp.offline(), self.assertRaisesRegex(RuntimeError, 'External requests'):
            urllib.request.urlopen('https://example.com')

    def test_saved_masks_reconstruct_scores_and_reject_corruption(self):
        c=exp.load_config()
        mask=np.zeros((160,160),dtype=bool)
        mask[40:120,40:120]=True
        valid=np.ones_like(mask)
        row=dict(sample_id='artificial',class_id='0',label='no damage',
                 source_file='artificial_source',event='Hurricane Ian')
        instances=[dict(mask=mask,confidence=.8,class_id=0)]
        record=exp.common.evaluate_instances(row,instances,mask,valid)
        fold=dict(info={'fold_id':'artificial_fold'},train=[row],val=[row],manifest=Path('unused'))
        with tempfile.TemporaryDirectory() as d, patch.object(exp,'OUT',Path(d)), \
                patch.object(exp.common,'load_supervision',return_value=(None,mask,valid)):
            folder=Path(d)/'scientific/artificial_fold'
            (folder/'masks').mkdir(parents=True)
            p=folder/'masks/artificial.npz'
            np.savez_compressed(p,masks=np.packbits(mask[None],axis=-1),count=1,
                                scores=np.array([.8]),labels=np.array([0]))
            (folder/'epoch30.pt').write_bytes(b'artificial checkpoint hash test')
            history=[dict(epoch=e,model_sha256='artificial',
                          train={'samples':1,'optimizer_steps':1},
                          validation={'samples':1,'optimizer_steps':0}) for e in range(1,31)]
            exp.write_json(folder/'epoch_history.json',history)
            exp.write_json(folder/'checkpoint_hash.json',dict(sha256=exp.sha256(folder/'epoch30.pt'),model_sha256='artificial'))
            exp.write_json(folder/'mask_hashes.json',{'masks/artificial.npz':exp.sha256(p)})
            exp.write_json(Path(d)/'predictions.json',[record])
            exp.write_json(Path(d)/'comparison.json',{'rtmdet':exp.common.grouped_metrics([record],c)})
            runner.verify_saved(c,[fold],{'artificial':Path('unused')})
            with p.open('ab') as out:
                out.write(b'corruption')
            with self.assertRaisesRegex(RuntimeError,'Saved mask changed'):
                runner.verify_saved(c,[fold],{'artificial':Path('unused')})

    def test_prediction_input_rejects_nonblack_invalid_rgb(self):
        rgb=np.ones((160,160,3),dtype=np.uint8)
        mask=np.ones((160,160),dtype=bool)
        with self.assertRaisesRegex(RuntimeError,'must remain black'):
            adapter.training_item(rgb,mask,np.zeros_like(mask),0,[0,0,159,159])


if __name__ == '__main__':
    unittest.main()
