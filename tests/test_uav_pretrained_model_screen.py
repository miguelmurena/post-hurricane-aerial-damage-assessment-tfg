"""Scientific guards tested offline with artificial images/features only."""
import contextlib
import copy
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from uavdamage.experiments.classification import uav_pretrained_model_screen as screen
from uavdamage.experiments.classification import run_uav_pretrained_model_screen as launcher


def row(sid, k, split="TRAIN", source="train.tif", event="Hurricane Ian"):
    return {"sample_id": sid, "class_id": str(k), "label": screen.metrics.CLASSES[k], "future_split": split,
            "source_file": source, "event": event, "building_id": sid, "building_group_id": sid,
            "split_group_id": sid, "augmentation_applied": "False"}


class DummyEncoder(nn.Module):
    def __init__(self, dimension, classes, events):
        super().__init__()
        self.num_features = dimension
        self.features = nn.Linear(3, dimension)
        self.head = nn.Linear(dimension, classes) if classes else nn.Identity()
        self.events = events

    def forward(self, x):
        return self.head(self.features(x.mean((2, 3))))

    def reset_classifier(self, classes, global_pool):
        self.events.append("reset")
        self.head = nn.Identity()

    def load_state_dict(self, state_dict, strict=True):
        self.events.append(("load", strict))
        return super().load_state_dict(state_dict, strict=strict)


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.config = screen.load_config()

    def test_source_and_building_group_isolation(self):
        rows = [row("a", 0), row("b", 2, "VALIDATION", "held.tif")]
        screen.validate_fold_rows(rows, "held.tif")
        rows[0]["source_file"] = "held.tif"
        with self.assertRaises(RuntimeError):
            screen.validate_fold_rows(rows, "held.tif")
        rows[0]["source_file"] = "train.tif"
        for field in ("building_id", "building_group_id", "split_group_id"):
            bad = copy.deepcopy(rows)
            bad[0][field] = bad[1][field]
            with self.assertRaises(RuntimeError):
                screen.validate_fold_rows(bad, "held.tif")

    def test_final_event_rejected_before_asset_read(self):
        rows = [row("a", 0), row("b", 3, "VALIDATION", "held.tif", "Hurricane Laura")]
        with self.assertRaisesRegex(RuntimeError, "Unexpected event"):
            screen.validate_fold_rows(rows, "held.tif")

    def test_asset_cannot_escape_development_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(RuntimeError):
                screen.safe_asset(root / "manifest.csv", {"image_path": "../final/image.png"}, "image", root)

    def test_no_augmented_or_duplicate_population(self):
        rows = [row("a", 0), row("b", 3, "VALIDATION", "held.tif")]
        rows[1]["augmentation_applied"] = "True"
        with self.assertRaises(RuntimeError):
            screen.validate_fold_rows(rows, "held.tif")
        rows[1]["augmentation_applied"] = "False"
        rows[1]["sample_id"] = "a"
        with self.assertRaises(RuntimeError):
            screen.validate_fold_rows(rows, "held.tif")

    def test_standardizer_uses_train_only_and_handles_constant_feature(self):
        train = torch.tensor([[1., 9.], [3., 9.]])
        held_out = torch.tensor([[1000., -1000.]])
        mean, std = screen.train_standardization(train)
        torch.testing.assert_close(mean, torch.tensor([2., 9.]))
        torch.testing.assert_close(std, torch.tensor([1., 1.]))
        torch.testing.assert_close((held_out - mean) / std, torch.tensor([[998., -1009.]]))

    def test_normalization_preserves_every_pixel_and_invalid_black(self):
        rgb = np.random.default_rng(7).integers(0, 256, (160, 160, 3), dtype=np.uint8)
        rgb[0] = 0
        x = screen.metrics.normalize_rgb(rgb, self.config)
        recovered = ((x * torch.tensor(self.config["input"]["std"])[:, None, None]
                      + torch.tensor(self.config["input"]["mean"])[:, None, None]) * 255).permute(1, 2, 0).numpy()
        np.testing.assert_array_equal(np.rint(recovered).clip(0, 255).astype(np.uint8), rgb)

    def test_encoder_is_frozen_eval_and_never_auto_downloads(self):
        calls, events = [], []
        def factory(name, **kwargs):
            calls.append((name, kwargs))
            dimension = 768 if name.startswith("convnext") else 384
            return DummyEncoder(dimension, kwargs["num_classes"], events)
        with patch.dict(sys.modules, {"timm": types.SimpleNamespace(create_model=factory)}):
            for model_id in screen.MODELS:
                encoder = screen.build_encoder(self.config, model_id, synthetic=True)
                self.assertFalse(encoder.training)
                self.assertTrue(all(not p.requires_grad for p in encoder.parameters()))
                self.assertFalse(calls[-1][1]["pretrained"])
                self.assertEqual(calls[-1][1]["global_pool"], "avg")
                if model_id != "convnextv2":
                    self.assertEqual(calls[-1][1]["img_size"], 160)

    def test_scientific_encoder_requires_real_verified_weights(self):
        with patch.dict(
            sys.modules, {"timm": types.SimpleNamespace(create_model=lambda *a, **kw: DummyEncoder(384, 0, []))}
        ):
            with self.assertRaisesRegex(RuntimeError, "mandatory"):
                screen.build_encoder(self.config, "dinov3")

    def test_checkpoint_load_is_strict_before_original_head_removed(self):
        events, c = [], copy.deepcopy(self.config)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weight.safetensors"
            path.write_bytes(b"synthetic weight fixture")
            c["models"]["convnextv2"]["sha256"] = screen.sha256(path)
            c["models"]["convnextv2"]["size_bytes"] = path.stat().st_size
            original = DummyEncoder(768, 1000, [])
            modules = {
                "timm": types.SimpleNamespace(
                    create_model=lambda *a, **kw: DummyEncoder(768, kw["num_classes"], events)
                ),
                "safetensors.torch": types.SimpleNamespace(load_file=lambda *a, **kw: original.state_dict()),
            }
            with patch.dict(sys.modules, modules):
                screen.build_encoder(c, "convnextv2", path)
            self.assertEqual(events, [("load", True), "reset"])

    def test_fixed_epoch30_and_deterministic_synthetic_head(self):
        rows = [row(str(i), i % 4) for i in range(24)]
        train, val = rows[:16], rows[16:]
        for r in val:
            r.update(future_split="VALIDATION", source_file="held.tif")
        features = torch.eye(4).repeat(6, 1)
        fold = {"info": {"fold_id": "synthetic_fold"}, "train": train, "val": val}
        histories = []
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            for arm in ("a", "b"):
                folder = Path(tmp) / arm
                predictions, complete = screen.fit_head(
                    features, rows, fold, self.config, folder, lambda *a, **kw: None
                )
                histories.append(screen.read_json(folder / "loss_history.json"))
                self.assertEqual(complete["epoch"], 30)
                self.assertEqual([x["epoch"] for x in histories[-1]], list(range(1, 31)))
                self.assertTrue(all(r["checkpoint_epoch"] == 30 for r in predictions))
                self.assertFalse(complete["validation_selected_checkpoint"])
        self.assertEqual(histories[0], histories[1])

    def test_severe_tradeoff_cannot_override_minority_safeguard(self):
        def summary(f1, severe, equal_f1, major):
            return {
                "pooled": {"macro_f1": f1, "severe_recall": severe},
                "equal_source_macro_f1": equal_f1,
                "source_file": {
                    "source": {
                        "per_class": [
                            {"support": 30, "recall": 0.7},
                            {"support": 30, "recall": 0.7},
                            {"support": 30, "recall": major},
                            {"support": 30, "recall": 0.7},
                        ]
                    }
                },
            }

        result = screen.screen_comparison({"dinov3": summary(.7, .8, .6, .7),
                                           "convnextv2": summary(.68, .95, .6, .5),
                                           "lingbot": summary(.69, .85, .595, .68)}, self.config)
        self.assertEqual(result["macro_f1_leader"], "dinov3")
        self.assertEqual(result["severe_recall_leader"], "convnextv2")
        self.assertEqual(result["candidate_for_multiseed_review"], "lingbot")
        self.assertEqual(result["scientific_decision"], "PENDING")
        self.assertFalse(result["automatic_adoption"])

    def test_partial_experiment_cannot_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models/dinov3").mkdir(parents=True)
            with (
                patch.object(screen, "OUT", root),
                patch.object(screen, "registration_check"),
                patch.object(screen, "environment_check"),
                patch.object(screen, "audit_data", return_value=([], {})),
                patch.object(screen, "build_encoder") as encoder,
            ):
                with self.assertRaisesRegex(RuntimeError, "partial"):
                    screen.run_candidate(self.config, "dinov3", None, lambda *a, **kw: None)
                encoder.assert_not_called()

    def test_consent_cannot_be_supplied_noninteractively(self):
        with patch.object(sys, "stdin", io.StringIO("INSTALAR\n")), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "Terminal"):
                launcher.consent("INSTALAR", "test")

    def test_https_redirect_rejects_downgrade_and_unknown_host(self):
        handler = launcher.VerifiedRedirect()
        for url in ("http://huggingface.co/file", "https://untrusted.example/file"):
            with self.assertRaises(RuntimeError):
                handler.redirect_request(None, None, 302, "", {}, url)

    def test_ssl_checks_hostname_and_certificate(self):
        context = launcher.ssl_context()
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, __import__("ssl").CERT_REQUIRED)

    def test_progress_preserves_previous_gate_and_closes_only_three_model_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path = root / "state.json"
            previous = {"status": "SHADOW_PREPARED", "training_authorized": False}
            state = {"status": "PREPARED", "current_candidate": {"status": "PREPARED"},
                     "current_review_gate": {"training_authorized": True, "new_inference_authorized": True},
                     "prior_shadow": previous, "pretrained_model_screen_seed17": {"status": "PREPARED"}}
            screen.write_json(state_path, state)
            with patch.object(screen, "STATE", state_path), patch.object(screen, "OUT", root):
                for model_id in screen.MODELS:
                    launcher.progress(model_id, "STARTED")
                    launcher.progress(model_id, "COMPLETED", heads=5, epochs=150)
            actual = screen.read_json(state_path)
            self.assertEqual(actual["prior_shadow"], previous)
            self.assertEqual(actual["pretrained_model_screen_seed17"]["completed_models"], list(screen.MODELS))
            self.assertEqual(actual["pretrained_model_screen_seed17"]["consumed_manual_models"], list(screen.MODELS))
            self.assertFalse(actual["current_review_gate"]["training_authorized"])
            self.assertFalse(actual["current_review_gate"]["new_inference_authorized"])


if __name__ == "__main__":
    unittest.main()
