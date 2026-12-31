"""Offline endpoint/segmentation guards, using artificial arrays only."""
import contextlib
import inspect
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from uavdamage.experiments.classification import uav_pretrained_segmentation as seg
from uavdamage.experiments.classification import run_uav_pretrained_segmentation as launcher


def row(sid, k):
    return {"sample_id": sid, "class_id": str(k), "label": seg.shared.metrics.CLASSES[k],
            "source_file": "synthetic.tif", "event": "Hurricane Ian"}


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        self.c = seg.load_config()
        seg.shared.configure(self.c)

    def test_joint_decoder_outputs_background_and_four_damage_classes(self):
        for channels in (384, 768):
            decoder = seg.DamageSegmenter(channels)
            output = decoder(torch.zeros(2, channels, 5, 5))
            self.assertEqual(tuple(output.shape), (2, 5, 160, 160))
            self.assertTrue(torch.isfinite(output).all())

    def test_groupnorm_has_no_cross_sample_statistics(self):
        model = seg.DamageSegmenter(3).eval()
        first, second = torch.randn(1, 3, 5, 5), torch.randn(1, 3, 5, 5) * 1000
        with torch.no_grad():
            alone, together = model(first), model(torch.cat([first, second]))[:1]
        torch.testing.assert_close(alone, together, atol=1e-5, rtol=1e-5)

    def test_ignore_pixels_never_contribute_loss_or_gradient(self):
        logits = torch.randn(1, 5, 2, 2, requires_grad=True)
        target = torch.tensor([[[0, 2], [255, 4]]])
        loss = seg.segmentation_loss(logits, target)
        changed = logits.detach().clone()
        changed[:, :, 1, 0] = 10000
        torch.testing.assert_close(loss.detach(), seg.segmentation_loss(changed, target))
        loss.backward()
        torch.testing.assert_close(logits.grad[:, :, 1, 0], torch.zeros(1, 5))
        with self.assertRaises(RuntimeError):
            seg.segmentation_loss(logits, torch.full_like(target, 255))

    def test_supervision_maps_class_and_alpha_to_correct_ids(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            building = np.zeros((160, 160), dtype=np.uint8)
            building[40:60, 40:60] = 255
            valid = np.full_like(building, 255)
            valid[40, 40] = 0
            Image.fromarray(building).save(root / "target.png")
            Image.fromarray(valid).save(root / "valid.png")
            r = {**row("a", 2), "validity_path": "valid.png", "supervised_polygon_pixel_count": "399"}
            target, _, _ = seg.load_supervision(r, root / "manifest.csv", root / "target.png")
            self.assertEqual(target[45, 45], 3)
            self.assertEqual(target[0, 0], 0)
            self.assertEqual(target[40, 40], 255)

    def test_vit_prefix_tokens_are_excluded_without_using_annotation(self):
        class Fake(nn.Module):
            num_prefix_tokens = 5
            def forward_features(self, rgb):
                result = torch.full((len(rgb), 105, 384), 7.)
                result[:, :5] = 999999
                return result
        encoder = Fake().eval()
        for name in ("dinov3", "lingbot"):
            features = seg.spatial_features(encoder, name, torch.zeros(2, 3, 160, 160))
            self.assertEqual(tuple(features.shape), (2, 384, 10, 10))
            self.assertTrue(torch.all(features == 7))
        self.assertEqual(list(inspect.signature(seg.spatial_features).parameters), ["encoder", "model_id", "rgb"])

    def test_convnext_spatial_maps_are_not_average_pooled(self):
        class Fake(nn.Module):
            def forward_features(self, rgb):
                return torch.arange(25.).reshape(1, 1, 5, 5).repeat(len(rgb), 768, 1, 1)
        x = seg.spatial_features(Fake().eval(), "convnextv2", torch.zeros(1, 3, 160, 160))
        self.assertEqual(tuple(x.shape), (1, 768, 5, 5))
        self.assertEqual(x[0, 0, 0, 0], 0)
        self.assertEqual(x[0, 0, 4, 4], 24)

    def test_frozen_encoder_must_be_eval(self):
        with self.assertRaises(RuntimeError):
            seg.spatial_features(nn.Linear(2, 2), "dinov3", torch.zeros(1, 3, 160, 160))

    def test_components_are_eight_connected_and_do_not_select_gt(self):
        binary = np.zeros((5, 5), dtype=bool)
        binary[0, 0] = binary[1, 1] = binary[4, 4] = True
        components = seg.connected_components(binary)
        self.assertEqual([int(m.sum()) for m in components], [2, 1])

    def test_image_only_prediction_produces_mask_damage_and_confidence(self):
        p = np.zeros((5, 160, 160))
        p[0], p[4] = .95, .05
        p[0, 40:80, 40:80], p[4, 40:80, 40:80] = .1, .9
        predictions = seg.predict_instances(p, self.c["segmentation"])
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]["class_id"], 3)
        self.assertAlmostEqual(predictions[0]["confidence"], .9)
        self.assertEqual(int(predictions[0]["mask"].sum()), 1600)
        self.assertEqual(list(inspect.signature(seg.predict_instances).parameters), ["probabilities", "spec"])

    def test_no_building_prediction_is_a_miss_with_zero_foreground_iou(self):
        p = np.zeros((5, 160, 160)); p[0] = 1
        predicted = seg.predict_instances(p, self.c["segmentation"])
        target = np.zeros((160, 160), dtype=bool); target[40:80, 40:80] = True
        record = seg.evaluate_instances(row("a", 2), predicted, target, np.ones_like(target))
        score = seg.detailed_metrics([record], self.c)
        self.assertEqual(score["building_coverage"], 0)
        self.assertEqual(score["missed_building_rate"], 1)
        self.assertEqual(score["dangerous_false_negative_count"], 1)
        self.assertEqual(score["ignore_aware_foreground_mean_iou"], 0)
        self.assertEqual(score["ignore_aware_dice"], 0)
        self.assertEqual(score["confusion_matrix"][2][4], 1)

    def test_joint_metrics_penalize_wrong_damage_misses_and_extra_severe_alerts(self):
        target = np.zeros((160, 160), dtype=bool); target[40:80, 40:80] = True
        valid = np.ones_like(target)
        extra = np.zeros_like(target); extra[100:120, 100:120] = True
        prediction = lambda k, mask: {"class_id": k, "confidence": .9, "mask": mask}
        records = [seg.evaluate_instances(row("a", 0), [prediction(0, target), prediction(1, extra)], target, valid),
                   seg.evaluate_instances(row("b", 1), [prediction(2, target)], target, valid),
                   seg.evaluate_instances(row("c", 2), [], target, valid),
                   seg.evaluate_instances(row("d", 3), [prediction(3, target), prediction(2, extra)], target, valid)]
        m = seg.detailed_metrics(records, self.c)
        self.assertEqual(m["macro_f1"], .5)
        self.assertEqual(m["weighted_f1"], .5)
        self.assertEqual(m["balanced_accuracy"], .5)
        self.assertEqual(m["combined_major_destroyed_recall"], .5)
        self.assertEqual(m["building_coverage"], .75)
        self.assertEqual(m["ignore_aware_foreground_mean_iou"], .75)
        self.assertEqual(m["ignore_aware_dice"], .75)
        self.assertEqual(m["severe_false_positive_matched_safe_buildings"], 1)
        self.assertEqual(m["severe_unmatched_alerts"], 1)
        self.assertEqual(m["severe_false_positive_alerts_total"], 2)

    def test_geometric_ignore_mask_does_not_change_prediction(self):
        target = np.zeros((4, 4), bool); target[:2, :2] = True
        prediction = target.copy(); prediction[3, 3] = True
        valid = np.ones_like(target); valid[3, 3] = False
        scores = seg.mask_statistics(prediction, target, valid)
        self.assertEqual(scores["mask_iou_ignore"], 1)
        self.assertEqual(scores["dice_ignore"], 1)
        self.assertEqual(scores["mask_iou_raw"], .8)

    def test_saved_masks_round_trip_including_empty_population(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "instances.npz"
            mask = np.zeros((160, 160), bool); mask[33:74, 22:99] = True
            for instances in ([], [{"class_id": 2, "confidence": .8123456789, "mask": mask}]):
                seg.save_instances(path, instances)
                restored = seg.load_instances(path)
                self.assertEqual(len(restored), len(instances))
                if restored:
                    np.testing.assert_array_equal(restored[0]["mask"], mask)
                    self.assertEqual(restored[0]["confidence"], instances[0]["confidence"])

    def test_validation_labels_cannot_change_trained_decoder_or_epoch(self):
        rows = [row("a", 0), row("b", 1), row("c", 2)]
        fold = {"info": {"fold_id": "synthetic"}, "train": rows[:2], "val": rows[2:]}
        cache = np.random.default_rng(4).normal(size=(3, 3, 2, 2)).astype(np.float32)
        targets = [np.zeros((160, 160), np.uint8) for _ in rows]
        targets[0][40:80, 40:80] = 1; targets[1][40:80, 40:80] = 2
        hashes = []
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            for i in (0, 1):
                target_variant = [t.copy() for t in targets]
                target_variant[2][40:80, 40:80] = 3 if i == 0 else 4
                folder = Path(tmp) / str(i)
                decoder = seg.fit_fold(self.c, cache, target_variant, rows, fold, folder, lambda *a, **k: None)
                hashes.append(seg.shared.metrics.state_hash(decoder))
                history = seg.read_json(folder / "loss_history.json")
                self.assertEqual([r["epoch"] for r in history], list(range(1, 31)))
                self.assertEqual(torch.load(folder / "decoder_epoch30.pt", weights_only=True)["epoch"], 30)
        self.assertEqual(hashes[0], hashes[1])

    def test_workspace_reuses_infrastructure_without_overwriting_legacy_paths(self):
        previous = seg.shared.OUT, seg.shared.CONFIG
        with launcher.execution_workspace():
            self.assertEqual(seg.shared.OUT, seg.OUT)
            self.assertEqual(seg.shared.CONFIG, seg.CONFIG)
        self.assertEqual((seg.shared.OUT, seg.shared.CONFIG), previous)

    def test_complete_synthetic_pipeline_verifies_masks_and_refuses_tampering(self):
        from PIL import Image
        class FakeEncoder(nn.Module):
            num_prefix_tokens=5
            def forward_features(self,rgb):
                return torch.ones(len(rgb),105,384)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp); rows=[]; targets={}
            valid=np.full((160,160),255,np.uint8)
            mask=np.zeros((160,160),np.uint8);mask[40:80,40:80]=255
            for i in range(5):
                sid=f"synthetic{i}";r=row(sid,min(i,3));r.update(image_path=f"{sid}.png",validity_path=f"{sid}.valid.png",supervised_polygon_pixel_count="1600")
                Image.fromarray(np.full((160,160,3),50+i*20,np.uint8)).save(root/r["image_path"])
                Image.fromarray(valid).save(root/r["validity_path"])
                target=root/f"{sid}.target.png";Image.fromarray(mask).save(target);targets[sid]=target;rows.append(r)
            folds=[{"info":{"fold_id":f"synthetic_fold{i}"},"rows":rows,"manifest":root/"manifest.csv",
                    "train":[r for r in rows if r!=held],"val":[held]} for i,held in enumerate(rows)]
            audit={"representative_sample_ids":[]}
            with (
                patch.object(seg, "OUT", root / "outputs"),
                patch.object(seg, "registration_check"),
                patch.object(seg.shared, "environment_check"),
                patch.object(seg, "data_and_targets", return_value=(folds, targets, audit, {})),
                patch.object(seg.shared, "build_encoder", return_value=FakeEncoder().eval()),
            ):
                done=seg.run_candidate(self.c,"dinov3",None,lambda *a,**k:None)
                self.assertEqual(done["status"],"COMPLETED")
                self.assertEqual(len(done["folds"]),5)
                original=seg.OUT/"models/dinov3/folds/synthetic_fold0/prediction_masks/synthetic0.npz"
                original.write_bytes(b"tampered")
                with self.assertRaisesRegex(RuntimeError,"Persisted mask changed"):
                    seg.verify_candidate(self.c,"dinov3",folds)

    def test_partial_scope_or_consumed_model_cannot_advance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); state = root / "state.json"
            block = {"status": "PARTIAL_REQUIRES_REVIEW", "consumed_manual_models": []}
            seg.write_json(state, {"pretrained_segmentation_seed17": block})
            with patch.object(seg, "OUT", root), patch.object(seg, "STATE", state):
                with self.assertRaises(RuntimeError): launcher.assert_new_launch_allowed(self.c, "lingbot")
                block.update(status="PREPARED", consumed_manual_models=["dinov3"])
                seg.write_json(state, {"pretrained_segmentation_seed17": block})
                with self.assertRaises(RuntimeError): launcher.assert_new_launch_allowed(self.c, "dinov3")

    def test_completed_scope_preserves_classification_and_shadow_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); state=root/"state.json"
            history={"status":"SUPERSEDED_CLASSIFICATION_ONLY"}
            s={"pretrained_segmentation_seed17":{"status":"PREPARED","model_progress":{}},
               "pretrained_model_screen_seed17":history,"shadow_gate":{"training_authorized":False},
               "current_candidate":{},"current_review_gate":{}}
            seg.write_json(state,s)
            with patch.object(seg,"OUT",root),patch.object(seg,"STATE",state):
                for name in seg.MODELS:
                    launcher.progress(name,"STARTED")
                    launcher.progress(name,"COMPLETED",folds=5,epochs=150)
            result=seg.read_json(state)
            self.assertEqual(result["pretrained_model_screen_seed17"],history)
            self.assertFalse(result["shadow_gate"]["training_authorized"])
            self.assertEqual(result["pretrained_segmentation_seed17"]["completed_new_runs"],15)
            self.assertEqual(result["current_review_gate"]["authorized_new_runs"],0)


if __name__ == "__main__":
    unittest.main()
