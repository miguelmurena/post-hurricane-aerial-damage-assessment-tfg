"""Artificial arrays/features only; no pretrained weights or UAV inference."""
import contextlib
import copy
import inspect
import io
import importlib
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from uavdamage import _platform
from uavdamage.experiments.hybrid import uav_hybrid_single as hybrid
from uavdamage.experiments.hybrid import run_uav_hybrid_single as launcher


def row(sid, k, split="VALIDATION"):
    return {"sample_id": sid, "class_id": str(k), "label": hybrid.shared.metrics.CLASSES[k],
            "source_file": "synthetic.tif", "event": "Hurricane Ian", "future_split": split,
            "validity_path": f"{sid}_valid.png", "image_path": f"{sid}.png",
            "supervised_polygon_pixel_count": "400"}


def mask():
    value = np.zeros((160, 160), bool)
    value[40:60, 40:60] = True
    return value


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.c = hybrid.load_config()

    def launch_policy(self):
        return {
            "mode": "MANUAL_COMMAND_NO_CONFIRMATION",
            "confirmation_required": False,
            "config_sha256": hybrid.sha256(hybrid.CONFIG),
            "authorized_by": "Miguel",
            "authorized_on": "synthetic",
            "authorization_evidence": "haz que no tenga que escribir ninguna autorizacion",
        }

    def test_exact_single_fold_two_head_scope(self):
        self.assertEqual(self.c["fold_id"], "fold_01_kennedy_green")
        self.assertEqual(self.c["planned_budget"]["classifier_trainings"], 2)
        self.assertEqual(self.c["planned_budget"]["total_classifier_epochs"], 60)
        self.assertEqual(self.c["segmenter"]["new_trainings"], 0)
        self.assertFalse(self.c["authorization"]["scientific_execution_preapproved"])
        self.assertFalse(self.c["authorization"]["downloads"])
        self.assertFalse(self.c["authorization"]["final_event"])
        self.assertTrue(self.c["training"]["frozen_encoders"])

    def test_roi_preserves_rgb_exterior_and_uses_prediction_only(self):
        rgb = np.full((160, 160, 3), 100, np.uint8)
        predicted = mask()
        predicted[41:59, 41:59] = False
        crop, valid = hybrid.predicted_crop(rgb, np.ones_like(predicted), predicted)
        self.assertTrue(np.all(crop == 100))
        self.assertTrue(valid.all())
        self.assertEqual(list(inspect.signature(hybrid.predicted_crop).parameters), ["rgb", "valid", "mask", "size"])

    def test_roi_aspect_padding_and_alpha_black_after_bilinear(self):
        rgb = np.full((160, 160, 3), 255, np.uint8)
        predicted = np.zeros((160, 160), bool); predicted[40:60, 40:80] = True
        valid = np.ones_like(predicted); valid[40:50, 40:60] = False
        crop, validity = hybrid.predicted_crop(rgb, valid, predicted)
        self.assertTrue(np.all(crop[~validity] == 0))
        self.assertFalse(validity[:40].any())
        self.assertFalse(validity[120:].any())
        self.assertEqual(crop.shape, (160, 160, 3))
        with self.assertRaises(RuntimeError):
            hybrid.predicted_crop(rgb, valid, np.zeros_like(valid))

    def test_train_association_never_accepts_validation_or_oracle_fallback(self):
        instances = [{"mask": mask(), "confidence": .49, "class_id": 3}]
        r = row("a", 0, "TRAIN")
        self.assertIsNone(hybrid.training_association(r, instances, mask(), np.ones_like(mask())))
        instances[0]["confidence"] = .5
        self.assertEqual(hybrid.training_association(r, instances, mask(), np.ones_like(mask())), 0)
        r["class_id"] = "3"
        self.assertEqual(hybrid.training_association(r, instances, mask(), np.ones_like(mask())), 0)
        with self.assertRaises(RuntimeError):
            hybrid.training_association(row("a", 0), instances, mask(), np.ones_like(mask()))

    def test_train_association_confidence_rank_not_gt_best_mask(self):
        lower_iou = mask(); lower_iou[40:45] = False
        proposals = [{"mask": lower_iou, "confidence": .8, "class_id": 0},
                     {"mask": mask(), "confidence": .7, "class_id": 2}]
        self.assertEqual(hybrid.training_association(row("a", 3, "TRAIN"), proposals, mask(), np.ones_like(mask())), 0)

    def test_prediction_and_features_have_no_gt_argument(self):
        self.assertEqual(list(inspect.signature(hybrid.predict_yolo).parameters), ["model", "source_list", "c"])
        self.assertEqual(list(inspect.signature(hybrid.features).parameters), ["encoder", "rgb"])

    def test_installed_file_loader_and_actual_random_yolo_keep_paths_and_batch16(self):
        import ultralytics
        import yaml
        from ultralytics import YOLO
        from ultralytics.data.build import load_inference_source
        from ultralytics.data.loaders import LoadImagesAndVideos
        hybrid.shared.metrics.configure_torch(self.c)
        with tempfile.TemporaryDirectory(prefix="hybrid imágenes ") as tmp, launcher.offline_execution():
            root = Path(tmp).resolve(); paths = []
            for i in range(17):
                p = root / ("train" if i < 9 else "val") / f"image {i % 9:02d}.png"
                p.parent.mkdir(exist_ok=True)
                Image.new("RGB", (160, 160), (10+i, 20, 30)).save(p); paths.append(p)
            # Reproduce the actual bug: a Python list loses names and ignores batch16.
            old = load_inference_source(list(map(str, paths)), batch=16)
            self.assertEqual(old.bs, 17); self.assertEqual(old.paths[0], "image0.jpg")
            source = hybrid.write_yolo_source_list(root / "sources.txt", paths)
            loader = load_inference_source(str(source), batch=16)
            self.assertIsInstance(loader, LoadImagesAndVideos)
            self.assertEqual([len(batch[0]) for batch in loader], [16, 1])
            self.assertEqual(set(map(Path, loader.files)), set(paths))
            architecture = yaml.safe_load(
                (Path(ultralytics.__file__).parent / "cfg/models/v8/yolov8-seg.yaml").read_text()
            )
            architecture["nc"] = 4
            cfg = root / "yolov8n-seg.yaml"; cfg.write_text(yaml.safe_dump(architecture))
            model = YOLO(str(cfg), task="segment")  # random parameters; no weights/downloads
            batches = []
            model.add_callback("on_predict_batch_start", lambda predictor: batches.append(len(predictor.batch[0])))
            outputs = list(hybrid.predict_yolo(model, source, self.c))
            self.assertEqual({p for p, _ in outputs}, set(paths)); self.assertEqual(len(outputs), 17)
            self.assertEqual(batches, [16, 1]); self.assertEqual(model.model.model[-1].nc, 4)
            self.assertIsNone(model.trainer)
            for i, (_, instances) in enumerate(outputs):
                path = root / "masks" / f"synthetic{i}.npz"
                hybrid.common.save_instances(path, instances)
                self.assertEqual(len(hybrid.common.load_instances(path)), len(instances))

    def test_source_list_refuses_duplicate_paths_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); p = root / "a.png"; Image.new("RGB", (160, 160)).save(p)
            link = root / "alias.png"; _platform.link_asset(link, p)
            for paths in ([], [p, p], [p, link], [root / "missing.png"], [root]):
                with self.assertRaises(RuntimeError): hybrid.write_yolo_source_list(root / "sources.txt", paths)
                self.assertFalse((root / "sources.txt").exists())
            source = hybrid.write_yolo_source_list(root / "sources.txt", [link])
            self.assertEqual(source.read_text(), str(link.resolve())+"\n")
            with self.assertRaises(FileExistsError): hybrid.write_yolo_source_list(source, [p])

    def test_prediction_rejects_unknown_repeated_or_missing_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); p = root / "a.png"; Image.new("RGB", (160, 160)).save(p)
            source = hybrid.write_yolo_source_list(root / "sources.txt", [p])
            for names in (["image0.jpg"], [str(p), str(p)], []):
                outputs = [SimpleNamespace(path=n, boxes=[]) for n in names]
                model = SimpleNamespace(predict=lambda **kwargs: outputs)
                with self.assertRaises(RuntimeError): list(hybrid.predict_yolo(model, source, self.c))

    def test_loader_preflight_stops_before_model_for_wrong_or_incomplete_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); p = root / "a.png"; Image.new("RGB", (160, 160)).save(p)
            source = hybrid.write_yolo_source_list(root / "sources.txt", [p])
            from unittest.mock import Mock
            model = Mock()
            with patch("ultralytics.data.build.load_inference_source", return_value=SimpleNamespace(bs=1)):
                with self.assertRaises(RuntimeError): list(hybrid.predict_yolo(model, source, self.c))
            for content in ("https://example.com/a.png\n", str(p.resolve())+"\n"+str(p.resolve())+"\n"):
                source.write_text(content)
                with self.assertRaises(RuntimeError): list(hybrid.predict_yolo(model, source, self.c))
            model.predict.assert_not_called()

    def test_artificial_segmentation_saves_every_sample_by_path_and_reproduces_control(self):
        from ultralytics.data.build import load_inference_source
        calls = []
        class Fake:
            def predict(self, **kwargs):
                calls.append(Path(kwargs["source"]).name)
                for paths, _, _ in load_inference_source(kwargs["source"], batch=kwargs["batch"]):
                    for p in paths:
                        yield SimpleNamespace(path=p, boxes=SimpleBoxes(),
                            masks=SimpleNamespace(data=torch.from_numpy(mask()[None])))
        class SimpleBoxes:
            cls = torch.tensor([0]); conf = torch.tensor([.8], dtype=torch.float64)
            def __len__(self): return 1
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp).resolve()), \
                patch.object(hybrid, "load_segmenter", return_value=Fake()):
            root = Path(tmp).resolve()
            # Deliberately different manifest and loader orders; repeated basenames
            # across splits must still save/reconstruct the correct sample IDs.
            rows = [row(f"{split.lower()}_{k}", k, split) for split in ("TRAIN", "VALIDATION") for k in (3, 2, 1, 0)]
            targets = {}; reference = []
            for r in rows:
                sid = r["sample_id"]; r["image_path"] = f"{r['future_split'].lower()}/{r['class_id']}.png"
                p = root / r["image_path"]; p.parent.mkdir(exist_ok=True)
                Image.new("RGB", (160, 160), (50, 100, 200)).save(p)
                Image.fromarray(np.full((160, 160), 255, np.uint8)).save(root / r["validity_path"])
                targets[sid] = root / f"{sid}_target.png"
                Image.fromarray(mask().astype(np.uint8)*255).save(targets[sid])
                if r["future_split"] == "VALIDATION":
                    reference.append(
                        hybrid.common.evaluate_instances(
                            r, [{"mask": mask(), "class_id": 0, "confidence": 0.8}], mask(), np.ones_like(mask())
                        )
                    )
            hybrid.write_json(root / "registration.json", {"representatives": []})
            hybrid.write_json(root / "reference_metrics.json", hybrid.common.grouped_metrics(reference, self.c))
            fold = {"rows": rows, "train": rows[:4], "val": rows[4:], "manifest": root / "manifest.csv"}
            phases = []
            hybrid.segment(self.c, fold, targets, lambda *v: phases.append(v))
            self.assertEqual(phases, [("segment", "STARTED"), ("segment", "COMPLETED")])
            self.assertEqual(len(list((root / "segmentation/masks").glob("*.npz"))), 8)
            self.assertEqual(calls, ["train_images.txt", "validation_images.txt"])
            self.assertEqual(len((root / "segmentation/train_images.txt").read_text().splitlines()), 4)
            self.assertEqual(len((root / "segmentation/validation_images.txt").read_text().splitlines()), 4)
            self.assertEqual(hybrid.verify_segmentation(self.c, fold, targets), {r["sample_id"]: 0 for r in rows[:4]})

    def test_frozen_batchnorm_features_cannot_update_statistics(self):
        encoder = nn.Sequential(nn.BatchNorm2d(3), nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
        encoder.requires_grad_(False).eval()
        before = hybrid.shared.metrics.state_hash(encoder)
        x = hybrid.features(encoder, torch.ones(2, 3, 160, 160))
        self.assertFalse(x.requires_grad)
        self.assertEqual(before, hybrid.shared.metrics.state_hash(encoder))
        encoder.train()
        with self.assertRaises(RuntimeError):
            hybrid.features(encoder, torch.ones(2, 3, 160, 160))

    def test_actual_random_architectures_match_prepared_feature_dimensions(self):
        # Actual installed builders, random parameters and artificial zeros only.
        for name in hybrid.MODELS:
            with launcher.offline_execution():
                encoder = hybrid.build_encoder(self.c, name, synthetic=True)
                value = hybrid.features(encoder, torch.zeros(2, 3, 160, 160))
            self.assertEqual(tuple(value.shape), (2, self.c["models"][name]["num_features"]))
            self.assertFalse(encoder.training)
            self.assertFalse(any(p.requires_grad for p in encoder.parameters()))

    def test_validation_labels_cannot_change_training_parameters_or_final_epoch(self):
        x = np.random.default_rng(2).normal(size=(4, 5)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            hashes = []
            for i in (0, 1):
                folder = Path(tmp) / str(i)
                model = hybrid.fit_head(self.c, x, [0, 1, 2, 3], folder,
                                        validation=(x[:2], [0, 1] if i == 0 else [2, 3]))
                hashes.append(hybrid.shared.metrics.state_hash(model))
                self.assertEqual(len(list(folder.glob("epoch_*.pt"))), 30)
                self.assertEqual(torch.load(folder / "epoch_30.pt", weights_only=True)["epoch"], 30)
            self.assertEqual(hashes[0], hashes[1])

    def synthetic_records(self, root):
        rows = [row("a", 2), row("b", 0), row("c", 3)]
        targets = {}
        for r in rows:
            sid = r["sample_id"]
            target_path = root / f"{sid}_target.png"
            Image.fromarray(mask().astype(np.uint8)*255).save(target_path)
            Image.fromarray(np.full((160, 160), 255, np.uint8)).save(root / r["validity_path"])
            targets[sid] = target_path
        original = [{"mask": mask(), "class_id": 0, "confidence": .8}]
        for sid in ("a", "b"):
            hybrid.common.save_instances(root / "segmentation/masks" / f"{sid}.npz", original)
        hybrid.common.save_instances(root / "segmentation/masks/c.npz", [])
        fold = {"val": rows, "train": [], "rows": rows, "manifest": root / "manifest.csv"}
        items = [{"sample_id": sid, "proposal_index": 0, "split": "VALIDATION"} for sid in ("a", "b")]
        probabilities = np.array([[.1, .1, .7, .1], [.1, .1, .7, .1]], np.float32)
        return fold, targets, items, probabilities

    def test_all_buildings_count_and_softmax_does_not_change_coverage(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)):
            fold, targets, items, p = self.synthetic_records(Path(tmp))
            records, conditional = hybrid.records_from_probabilities(self.c, fold, targets, items, p)
            self.assertEqual(len(records), 3)
            self.assertEqual(records[0]["predictions"][0]["confidence"], .8)
            self.assertAlmostEqual(records[0]["predictions"][0]["classifier_probability"], .7)
            scores = hybrid.common.grouped_metrics(records, self.c)
            hybrid.write_json(Path(tmp) / "reference_metrics.json", scores)
            result = hybrid.score(self.c, records, conditional)
            self.assertEqual(result["pooled"]["confusion_matrix"][3][4], 1)
            self.assertEqual(result["pooled"]["severe_false_negatives"], 1)
            self.assertEqual(result["pooled"]["severe_false_positive_matched_safe_buildings"], 1)
            self.assertEqual(result["conditional_classifier_denominator"], 2)
            self.assertEqual(result["conditional_classifier_excluded_misses"], 1)
            self.assertIn("calibration", result["conditional_classifier"]["pooled"])

    def test_missing_extra_or_validation_misassigned_proposal_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)):
            fold, targets, items, p = self.synthetic_records(Path(tmp))
            for changed, probs in (
                (items[:1], p[:1]),
                (
                    items + [{"sample_id": "c", "proposal_index": 0, "split": "VALIDATION"}],
                    np.concatenate([p, p[:1]]),
                ),
                ([{**items[0], "split": "TRAIN"}, items[1]], p),
            ):
                with self.assertRaises(RuntimeError):
                    hybrid.records_from_probabilities(self.c, fold, targets, changed, probs)
            with self.assertRaises(RuntimeError):
                hybrid.records_from_probabilities(self.c, fold, targets, items, p * 2)

    def test_raw_masks_and_probabilities_independently_reconstruct_result(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)):
            root = Path(tmp)
            fold, targets, items, p = self.synthetic_records(root)
            hybrid.write_json(root / "segmentation/complete.json", {"synthetic": True})
            hybrid.write_json(root / "segmentation/training_associations.json", {})
            records, conditional = hybrid.records_from_probabilities(self.c, fold, targets, items, p)
            hybrid.write_json(root / "reference_metrics.json", hybrid.common.grouped_metrics(records, self.c))
            folder = root / "mobilenet"; folder.mkdir()
            hybrid.write_json(folder / "validation_items.json", items)
            hybrid.write_json(folder / "feature_items.json", items)
            np.save(folder / "features.npy", np.zeros((len(items), 576), np.float32))
            hybrid.write_json(folder / "loss_history.json", [{"epoch": i} for i in range(1, 31)])
            for i in range(1, 31): (folder / f"epoch_{i:02d}.pt").write_bytes(b"synthetic checkpoint")
            hybrid.write_json(
                folder / "extraction.json",
                {"weight_sha256": self.c["models"]["mobilenet"]["sha256"], "frozen_eval": True},
            )
            np.save(folder / "probabilities.npy", p)
            hybrid.write_json(folder / "predictions.json", records)
            hybrid.write_json(folder / "metrics.json", hybrid.score(self.c, records, conditional))
            hybrid.save_completion(folder, self.c, new_classifier_trainings=1, epochs=30, validation_cases=3,
                segmentation_receipt_sha256=hybrid.sha256(root / "segmentation/complete.json"))
            self.assertEqual(
                hybrid.verify_classifier(self.c, "mobilenet", fold, targets)["conditional_classifier_denominator"], 2
            )
            np.save(folder / "probabilities.npy", p[:, ::-1])
            with self.assertRaises(RuntimeError):
                hybrid.verify_classifier(self.c, "mobilenet", fold, targets)

    def test_partial_or_consumed_or_different_candidate_prevents_stage(self):
        state = {"current_candidate": {"candidate_id": self.c["experiment_id"]},
                 "hybrid_single_seed17": {"preparation_authorized": True, "status": "PREPARED",
                     "final_event_access_authorized": False, "assistant_scientific_execution_authorized": False}}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(hybrid, "OUT", Path(tmp)),
            patch.object(hybrid, "STATE", Path(tmp) / "state.json"),
        ):
            for status in ("PARTIAL_REQUIRES_REVIEW", "RUNNING_MANUAL"):
                state["hybrid_single_seed17"]["status"] = status
                hybrid.write_json(hybrid.STATE, state)
                with self.assertRaises(RuntimeError): launcher.state_gate(self.c, "mobilenet")
            state["hybrid_single_seed17"]["status"] = "PREPARED"
            state["hybrid_single_seed17"]["consumed_stages"] = ["mobilenet"]
            hybrid.write_json(hybrid.STATE, state)
            with self.assertRaises(RuntimeError): launcher.state_gate(self.c, "mobilenet")
            state["hybrid_single_seed17"]["consumed_stages"] = []
            state["current_candidate"]["candidate_id"] = "other"
            hybrid.write_json(hybrid.STATE, state)
            with self.assertRaises(RuntimeError): launcher.state_gate(self.c, "mobilenet")

    def test_command_launch_never_reads_input_or_requires_tty_and_records_user_preference(self):
        state = {"hybrid_single_seed17": {"launch_policy": self.launch_policy()}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)), \
                patch.object(launcher, "state_gate", return_value=state), contextlib.redirect_stdout(io.StringIO()), \
                patch("builtins.input", side_effect=AssertionError("No input")) as answer, \
                patch("sys.stdin.isatty", side_effect=AssertionError("No TTY check")) as tty:
            launcher.record_launch(self.c, "mobilenet")
            receipt = hybrid.read_json(Path(tmp) / "consent_mobilenet.json")
            self.assertEqual(receipt["authorization_method"], "MANUAL_COMMAND_NO_CONFIRMATION")
            self.assertEqual(receipt["authorization_evidence"], self.launch_policy()["authorization_evidence"])
            self.assertNotIn("consent", receipt); self.assertFalse(receipt["assistant_execution"])
            self.assertFalse(receipt["downloads"]); self.assertFalse(receipt["final_event"])
            answer.assert_not_called(); tty.assert_not_called()
            original = (Path(tmp) / "consent_mobilenet.json").read_bytes()
            with self.assertRaises(RuntimeError): launcher.record_launch(self.c, "mobilenet")
            self.assertEqual((Path(tmp) / "consent_mobilenet.json").read_bytes(), original)

    def test_failed_launch_gate_prevents_scientific_calls(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)), \
                patch.object(hybrid.shared.metrics, "branch_check"), patch.object(hybrid, "registration_check"), \
                patch.object(hybrid, "data", return_value=([], {}, {}, {}, {})), \
                patch.object(hybrid, "verify_segmentation", return_value={}), \
                patch.object(launcher, "record_launch", side_effect=RuntimeError("locked")), \
                patch.object(hybrid, "classifier") as fit, patch.object(hybrid, "segment") as segment:
            with self.assertRaises(RuntimeError): launcher.main(["mobilenet"])
            fit.assert_not_called(); segment.assert_not_called()

    def test_named_classifier_command_starts_only_that_stage_without_any_prompt(self):
        for action in hybrid.MODELS:
            state = {"hybrid_single_seed17": {"launch_policy": self.launch_policy()}}
            with (
                self.subTest(action=action),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(hybrid, "OUT", Path(tmp)),
                patch.object(hybrid.shared.metrics, "branch_check"),
                patch.object(hybrid, "registration_check"),
                patch.object(hybrid, "data", return_value=([], {}, {}, {}, {})),
                patch.object(hybrid, "verify_segmentation", return_value={}),
                patch.object(launcher, "state_gate", return_value=state),
                patch.object(hybrid, "comparison", return_value="synthetic_report.md"),
                patch.object(hybrid, "classifier") as fit,
                patch.object(hybrid, "segment") as segment,
                patch("builtins.input", side_effect=AssertionError("No input")),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                launcher.main([action])
                fit.assert_called_once_with(self.c, action, {}, {}, {}, launcher.progress)
                segment.assert_not_called()
                self.assertIn(f"COMPLETE: {action}", output.getvalue())
                self.assertNotIn("Authorization:", output.getvalue())
                self.assertNotIn("EJECUTAR_", output.getvalue())

    def test_command_mode_requires_exact_prepared_config_and_explicit_saved_preference(self):
        for changed in ({}, {**self.launch_policy(), "confirmation_required": True},
                        {**self.launch_policy(), "config_sha256": "different"}):
            with self.subTest(policy=changed):
                with self.assertRaises(RuntimeError):
                    launcher.command_launch_policy(self.c, {"hybrid_single_seed17": {"launch_policy": changed}})

    def test_completed_classifier_command_only_verifies_without_prompt_or_retraining(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(hybrid, "OUT", Path(tmp)),
            patch.object(hybrid.shared.metrics, "branch_check"),
            patch.object(hybrid, "registration_check"),
            patch.object(hybrid, "data", return_value=([], {}, {}, {}, {})),
            patch.object(hybrid, "verify_segmentation") as verify_seg,
            patch.object(hybrid, "verify_classifier") as verify_classifier,
            patch.object(launcher, "record_launch") as launch,
            patch.object(hybrid, "classifier") as fit,
            patch("builtins.input", side_effect=AssertionError("No input")),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            hybrid.write_json(Path(tmp) / "mobilenet/complete.json", {"synthetic": True})
            launcher.main(["mobilenet"])
            verify_seg.assert_called_once(); verify_classifier.assert_called_once_with(self.c, "mobilenet", {}, {})
            launch.assert_not_called(); fit.assert_not_called()
            self.assertIn("VERIFIED COMPLETE", output.getvalue())

    def test_network_is_blocked_and_no_implicit_install_or_download(self):
        import socket
        import urllib.request
        with launcher.offline_execution():
            with self.assertRaises(RuntimeError): socket.create_connection(("example.com", 443))
            with self.assertRaises(RuntimeError): urllib.request.urlopen("https://example.com")
        self.assertNotIn("pretrained=True", inspect.getsource(hybrid.build_encoder))

    def test_extra_unmatched_severe_proposals_count_as_false_alerts(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)):
            root = Path(tmp)
            fold, targets, items, p = self.synthetic_records(root)
            extra = np.zeros((160, 160), bool); extra[100:120, 100:120] = True
            hybrid.common.save_instances(root / "segmentation/masks/a.npz", [
                {"mask": mask(), "class_id": 0, "confidence": .8},
                {"mask": extra, "class_id": 0, "confidence": .6}])
            items.append({"sample_id": "a", "proposal_index": 1, "split": "VALIDATION"})
            p = np.concatenate([p, [[.05, .05, .05, .85]]])
            records, _ = hybrid.records_from_probabilities(self.c, fold, targets, items, p)
            result = hybrid.common.detailed_metrics(records, self.c)
            self.assertEqual(result["severe_unmatched_alerts"], 1)
            self.assertEqual(result["severe_false_positive_alerts_total"], 2)

    def test_full_artificial_classifier_flow_uses_shared_masks_and_one_fit(self):
        class Fake(nn.Module):
            def forward(self, x):
                return x.mean((2, 3))
        c = copy.deepcopy(self.c); c["models"]["mobilenet"]["num_features"] = 3
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)), \
                patch.object(hybrid, "build_encoder", return_value=Fake().eval()), \
                contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            rows = [row(f"{split.lower()}_{k}", k, split) for split in ("TRAIN", "VALIDATION") for k in range(4)]
            targets = {}; associations = {}; reference = []
            for r in rows:
                sid = r["sample_id"]
                Image.fromarray(np.full((160, 160, 3), 30+int(r["class_id"])*50, np.uint8)).save(root / r["image_path"])
                Image.fromarray(np.full((160, 160), 255, np.uint8)).save(root / r["validity_path"])
                targets[sid] = root / f"{sid}_target.png"
                Image.fromarray(mask().astype(np.uint8)*255).save(targets[sid])
                instances = [{"mask": mask(), "class_id": 0, "confidence": .8}]
                hybrid.common.save_instances(root / "segmentation/masks" / f"{sid}.npz", instances)
                if r["future_split"] == "TRAIN": associations[sid] = 0
                else: reference.append(hybrid.common.evaluate_instances(r, instances, mask(), np.ones_like(mask())))
            hybrid.write_json(root / "segmentation/reference_predictions.json", reference)
            hybrid.write_json(root / "segmentation/complete.json", {"synthetic": True})
            hybrid.write_json(root / "segmentation/training_associations.json", associations)
            hybrid.write_json(root / "reference_metrics.json", hybrid.common.grouped_metrics(reference, c))
            hybrid.write_json(root / "registration.json", {"representatives": [r["sample_id"] for r in rows[4:]]})
            fold = {"rows": rows, "train": rows[:4], "val": rows[4:], "manifest": root / "manifest.csv"}
            phases = []
            with patch.object(hybrid, "fit_head", wraps=hybrid.fit_head) as fit:
                hybrid.classifier(c, "mobilenet", fold, targets, associations, lambda *v: phases.append(v))
                self.assertEqual(fit.call_count, 1)
            result = hybrid.verify_classifier(c, "mobilenet", fold, targets)
            self.assertEqual(result["conditional_classifier_denominator"], 4)
            self.assertEqual(phases, [("mobilenet", "STARTED"), ("mobilenet", "COMPLETED")])
            self.assertTrue((root / "mobilenet/loss_curves.png").is_file())
            self.assertEqual(len(list((root / "mobilenet").glob("epoch_*.pt"))), 30)
            before = hybrid.sha256(root / "segmentation/complete.json")
            hybrid.comparison(c, fold, targets)
            self.assertEqual(before, hybrid.sha256(root / "segmentation/complete.json"))
            (root / "mobilenet/epoch_30.pt").write_bytes(b"tampered")
            with self.assertRaises(RuntimeError): hybrid.verify_classifier(c, "mobilenet", fold, targets)

    def test_outside_development_path_is_rejected_before_asset_read(self):
        r = {"image_path": "../../final-event/image.png"}
        with self.assertRaises(RuntimeError):
            hybrid.shared.safe_asset(Path("/tmp/development/manifest.csv"), r, "image", Path("/tmp/development"))

    def test_progress_preserves_unrelated_history_and_closes_permissions(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)), \
                patch.object(hybrid, "ROOT", Path(tmp)), patch.object(hybrid, "STATE", Path(tmp) / "state.json"):
            state = {"history": {"unchanged": [1, 2, 3]}, "current_candidate": {}, "current_review_gate": {},
                     "hybrid_single_seed17": {"progress": {}, "status": "PREPARED"}}
            hybrid.write_json(hybrid.STATE, state)
            context = Path(tmp) / "outputs/local_context"; context.mkdir(parents=True)
            for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
                (context / name).write_text("historical content\n")
            launcher.progress("mobilenet", "STARTED")
            launcher.progress("mobilenet", "PARTIAL_REQUIRES_REVIEW")
            updated = hybrid.read_json(hybrid.STATE)
            self.assertEqual(updated["history"], state["history"])
            self.assertFalse(updated["hybrid_single_seed17"]["new_training_authorized"])
            self.assertEqual(updated["hybrid_single_seed17"]["status"], "PARTIAL_REQUIRES_REVIEW")
            self.assertEqual(updated["hybrid_single_seed17"]["consumed_stages"], ["mobilenet"])
            self.assertTrue((context / "yolov8_uav_execution_plan.md").read_text().endswith("historical content\n"))

    def test_historical_script_mode_pickle_resolves_to_exact_local_class(self):
        module = importlib.import_module("uavdamage.validity.yolov8_uav_validity")
        with (
            patch.dict(sys.modules),
            patch.object(module.ValiditySegmentationModel, "__module__", "yolov8_uav_validity"),
        ):
            sys.modules.pop("yolov8_uav_validity", None)
            with hybrid.historical_checkpoint_namespace():
                payload = pickle.dumps(module.ValiditySegmentationModel)
            with patch.dict(sys.modules, {"yolov8_uav_validity": None}):
                with self.assertRaises(ModuleNotFoundError):
                    pickle.loads(payload)
            with hybrid.historical_checkpoint_namespace():
                self.assertIs(pickle.loads(payload), module.ValiditySegmentationModel)
            self.assertNotIn("yolov8_uav_validity", sys.modules)

    def test_checkpoint_namespace_restores_existing_alias_on_error(self):
        module = importlib.import_module("uavdamage.validity.yolov8_uav_validity")
        with patch.dict(sys.modules, {"yolov8_uav_validity": module}):
            with self.assertRaises(ValueError):
                with hybrid.historical_checkpoint_namespace(): raise ValueError("synthetic failure")
            self.assertIs(sys.modules["yolov8_uav_validity"], module)

    def test_verified_loader_aliases_pickle_without_installer_or_forward(self):
        module = importlib.import_module("uavdamage.validity.yolov8_uav_validity")
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "ROOT", Path(tmp)), patch.dict(sys.modules):
            sys.modules.pop("yolov8_uav_validity", None)
            with (
                patch.object(module.ValiditySegmentationModel, "__module__", "yolov8_uav_validity"),
                hybrid.historical_checkpoint_namespace(),
            ):
                payload = pickle.dumps(module.ValiditySegmentationModel)
            path = Path(tmp) / "synthetic.pt"; path.write_bytes(payload)
            c = copy.deepcopy(self.c)
            c["segmenter"].update(checkpoint="synthetic.pt", checkpoint_sha256=hybrid.sha256(path))

            def fake(path, task):
                self.assertEqual(task, "segment")
                return pickle.loads(Path(path).read_bytes())

            with (
                patch("ultralytics.YOLO", side_effect=fake),
                patch("ultralytics.utils.checks.subprocess.run") as install,
            ):
                self.assertIs(hybrid.load_segmenter(c), module.ValiditySegmentationModel)
                install.assert_not_called()
            c["segmenter"]["checkpoint_sha256"] = "wrong"
            with patch("ultralytics.YOLO") as construct:
                with self.assertRaises(RuntimeError): hybrid.load_segmenter(c)
                construct.assert_not_called()

    def test_missing_checkpoint_dependency_cannot_attempt_install(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "ROOT", Path(tmp)):
            path = Path(tmp) / "synthetic.pt"; path.write_bytes(b"synthetic")
            c = copy.deepcopy(self.c)
            c["segmenter"].update(checkpoint="synthetic.pt", checkpoint_sha256=hybrid.sha256(path))

            def fake(*args, **kwargs):
                from ultralytics.nn.tasks import check_requirements
                check_requirements("missing_synthetic_module")

            with (
                patch("ultralytics.YOLO", side_effect=fake),
                patch("ultralytics.utils.checks.subprocess.run") as install,
            ):
                with self.assertRaisesRegex(RuntimeError, "No dependencies will be installed"): hybrid.load_segmenter(c)
                install.assert_not_called()

    def retry_fixture(self, root):
        state = {"history": {"preserve": True}, "current_candidate": {"candidate_id": self.c["experiment_id"]},
                 "hybrid_single_seed17": {"status": "PARTIAL_REQUIRES_REVIEW", "consumed_stages": ["segment"],
                     "final_event_access_authorized": False, "assistant_scientific_execution_authorized": False,
                     "launch_policy": self.launch_policy()}}
        (root / "segmentation").mkdir()
        hybrid.write_json(root / "consent_segment.json", {"consent": "REINTENTAR_SEGMENTACION", "old": True})
        hybrid.write_json(root / "status.json", {"status": "PARTIAL_REQUIRES_REVIEW"})
        (root / "logs").mkdir(); (root / "logs/segment.log").write_text("second failure: unknown image\n")
        hybrid.write_json(root / "registration.json", {"synthetic": True})
        prior = root / "failed_attempts/segment_loader_failure_20261006/consent_segment.json"
        hybrid.write_json(prior, {"preserved": "first attempt"})
        pins = {n: hybrid.sha256(root / n) for n in ("consent_segment.json", "status.json", "logs/segment.log")}
        review = root / "source_path_failure_review.json"
        hybrid.write_json(review, {
            "status": "FIX_VERIFIED_NO_SAVED_MASKS_PENDING_RETRY_CONSENT",
            "cause_id": "ULTRALYTICS_LIST_SOURCE_LOSES_PATHS", "saved_masks": 0,
            "scientific_training_epochs": 0, "uav_inference_attempted": True,
            "config_sha256": hybrid.sha256(hybrid.CONFIG), "failure_artifacts": pins,
            "registration_sha256": hybrid.sha256(root / "registration.json"),
            "prior_attempt_artifacts": {prior.relative_to(root).as_posix(): hybrid.sha256(prior)}})
        state["hybrid_single_seed17"]["segmentation_retry_review_sha256"] = hybrid.sha256(review)
        hybrid.write_json(hybrid.STATE, state)
        return state

    def test_retry_without_saved_command_preference_preserves_failed_evidence_and_lock(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)), \
                patch.object(hybrid, "STATE", Path(tmp) / "state.json"), contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp); original = self.retry_fixture(root)
            original["hybrid_single_seed17"].pop("launch_policy")
            hybrid.write_json(hybrid.STATE, original)
            with self.assertRaises(RuntimeError): launcher.authorize_reviewed_retry(self.c)
            self.assertEqual(hybrid.read_json(hybrid.STATE), original)
            self.assertTrue((root / "segmentation").exists())
            self.assertFalse((root / "failed_attempts/segment_source_path_failure_20261006").exists())
            self.assertEqual(
                hybrid.read_json(root / "failed_attempts/segment_loader_failure_20261006/consent_segment.json"),
                {"preserved": "first attempt"},
            )

    def test_reviewed_retry_command_preserves_failure_without_input_or_running_science(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)), \
                patch.object(hybrid, "STATE", Path(tmp) / "state.json"), contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp); original = self.retry_fixture(root)
            with patch("sys.stdin.isatty", side_effect=AssertionError("No TTY check")), \
                    patch("builtins.input", side_effect=AssertionError("No input")), \
                    patch.object(hybrid, "segment") as segment:
                launcher.authorize_reviewed_retry(self.c)
                segment.assert_not_called()
            archive = root / "failed_attempts/segment_source_path_failure_20261006"
            self.assertEqual(hybrid.read_json(archive / "state_at_failure.json"), original)
            self.assertEqual((archive / "logs/segment.log").read_text(), "second failure: unknown image\n")
            self.assertEqual(hybrid.read_json(archive / "consent_segment.json")["consent"], "REINTENTAR_SEGMENTACION")
            self.assertFalse((root / "segmentation").exists())
            self.assertEqual(
                hybrid.read_json(root / "consent_segment.json")["authorization_method"],
                "MANUAL_COMMAND_NO_CONFIRMATION",
            )
            self.assertNotIn("consent", hybrid.read_json(root / "consent_segment.json"))
            self.assertEqual(hybrid.read_json(hybrid.STATE)["history"], original["history"])
            self.assertTrue(hybrid.read_json(hybrid.STATE)["hybrid_single_seed17"]["failed_attempts"][-1]["uav_inference_attempted"])
            self.assertIsNone(hybrid.read_json(hybrid.STATE)["hybrid_single_seed17"]["failed_attempts"][-1]["inference_cases_verified"])
            with self.assertRaises(RuntimeError): launcher.reviewed_retry_check(self.c)

    def test_retry_rejects_any_scientific_output_or_changed_failed_receipt(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)), \
                patch.object(hybrid, "STATE", Path(tmp) / "state.json"):
            root = Path(tmp); self.retry_fixture(root)
            (root / "segmentation/mask.npz").write_bytes(b"must preserve scientific output")
            with self.assertRaises(RuntimeError): launcher.reviewed_retry_check(self.c)
            (root / "segmentation/mask.npz").unlink()  # artificial temporary fixture only
            (root / "logs/segment.log").write_text("changed failure")
            with self.assertRaises(RuntimeError): launcher.reviewed_retry_check(self.c)

    def test_retry_rejects_changed_review_registration_or_prior_attempt(self):
        for name in ("source_path_failure_review.json", "registration.json",
                     "failed_attempts/segment_loader_failure_20261006/consent_segment.json"):
            with (
                self.subTest(name=name),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(hybrid, "OUT", Path(tmp)),
                patch.object(hybrid, "STATE", Path(tmp) / "state.json"),
            ):
                root = Path(tmp); original = self.retry_fixture(root)
                (root / name).write_text("changed evidence")
                with self.assertRaises(RuntimeError): launcher.reviewed_retry_check(self.c)
                self.assertEqual(hybrid.read_json(hybrid.STATE), original)
                self.assertFalse((root / "failed_attempts/segment_source_path_failure_20261006").exists())

    def test_retry_rechecks_evidence_before_archiving_and_keeps_lock_on_change(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)), \
                patch.object(hybrid, "STATE", Path(tmp) / "state.json"), contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp); original = self.retry_fixture(root)
            with patch.object(
                launcher,
                "reviewed_retry_check",
                side_effect=[
                    (original, hybrid.read_json(root / "source_path_failure_review.json")),
                    RuntimeError("Changed evidence"),
                ],
            ):
                with self.assertRaises(RuntimeError): launcher.authorize_reviewed_retry(self.c)
            self.assertEqual(hybrid.read_json(hybrid.STATE), original)
            self.assertFalse((root / "failed_attempts/segment_source_path_failure_20261006").exists())

    def test_unreviewed_retry_command_never_runs_model_or_archives_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hybrid, "OUT", Path(tmp)), \
                patch.object(hybrid.shared.metrics, "branch_check"), patch.object(hybrid, "registration_check"), \
                patch.object(hybrid, "data", return_value=([], {}, {}, {}, {})), \
                patch.object(launcher, "authorize_reviewed_retry", side_effect=RuntimeError("unreviewed")), \
                patch.object(hybrid, "segment") as segment, patch.object(hybrid, "load_segmenter") as load:
            with self.assertRaises(RuntimeError): launcher.main(["retry-segment"])
            segment.assert_not_called(); load.assert_not_called()
            self.assertFalse((Path(tmp) / "failed_attempts").exists())

    def test_scientific_error_is_preserved_in_stage_log(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(hybrid, "OUT", Path(tmp)),
            patch.object(hybrid.shared.metrics, "branch_check"),
            patch.object(hybrid, "registration_check"),
            patch.object(hybrid, "data", return_value=([], {}, {}, {}, {})),
            patch.object(launcher, "record_launch"),
            patch.object(launcher, "progress") as progress,
            patch.object(hybrid, "segment", side_effect=RuntimeError("synthetic path failure")),
        ):
            with self.assertRaises(RuntimeError): launcher.main(["segment"])
            self.assertIn("STOPPED: RuntimeError: synthetic path failure", (Path(tmp) / "logs/segment.log").read_text())
            progress.assert_called_once_with("segment", "PARTIAL_REQUIRES_REVIEW")


if __name__ == "__main__":
    unittest.main()
