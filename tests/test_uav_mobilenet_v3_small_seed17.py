"""Classification semantics, paired inputs, interruption safety and synthetic I/O."""
import copy
import csv
import math
import ssl
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from uavdamage.experiments.classification import uav_mobilenet_classifier as rt
from uavdamage.experiments.classification import run_uav_mobilenet_v3_small_seed17 as driver


def example_records():
    rng = np.random.default_rng(123)
    probs = rng.dirichlet(np.ones(4), size=200)
    return [{"sample_id": str(i), "true_class_id": i % 4, "probabilities": list(p),
             "source_file": "a" if i < 100 else "b", "event": "development", "modality": "UAS"}
            for i, p in enumerate(probs)]


class MetricsTests(unittest.TestCase):
    def test_metrics_match_hand_calculated_confusion_fixture(self):
        # Golden rational counts, independently calculated rather than using
        # the implementation to manufacture expected values. No new dependency.
        matrix = [[3, 1, 0, 0], [1, 2, 1, 0], [1, 0, 2, 1], [0, 1, 1, 2]]
        rows = []
        for actual, cells in enumerate(matrix):
            for predicted, count in enumerate(cells):
                for _ in range(count):
                    probabilities = [.05] * 4
                    probabilities[predicted] = .85
                    rows.append({"sample_id": str(len(rows)), "true_class_id": actual,
                                 "probabilities": probabilities})
        m = rt.metric_summary(rows)
        self.assertAlmostEqual(m["macro_f1"], (2 / 3 + .5 + .5 + 4 / 7) / 4)
        self.assertAlmostEqual(m["weighted_f1"], (2 / 3 + .5 + .5 + 4 / 7) / 4)
        self.assertAlmostEqual(m["balanced_accuracy"], 9 / 16)
        self.assertEqual(m["confusion_matrix"], matrix)
        self.assertAlmostEqual(m["accuracy"], 9 / 16)
        self.assertAlmostEqual(m["calibration"]["nll"], -(9 * math.log(.85) + 7 * math.log(.05)) / 16)
        self.assertAlmostEqual(m["calibration"]["ece_15"], .85 - 9 / 16)
        self.assertAlmostEqual(m["calibration"]["brier_multiclass_sum"], .73)

    def test_severe_group_counts_major_to_destroyed_as_detected(self):
        rows = [{"sample_id": str(i), "true_class_id": y, "probabilities": list(np.eye(4)[p])}
                for i, (y, p) in enumerate([(2, 3), (3, 0), (0, 2), (1, 1)])]
        m = rt.metric_summary(rows)
        self.assertEqual(m["severe_recall"], .5)
        self.assertEqual(m["severe_precision"], .5)
        self.assertEqual(m["severe_false_negatives"], 1)
        self.assertEqual(m["severe_false_positives"], 1)
        self.assertEqual(m["per_class"][2]["recall"], 0)

    def test_calibration_probability_one_goes_in_last_bin(self):
        rows = [{"sample_id": str(i), "true_class_id": i, "probabilities": list(np.eye(4)[i])} for i in range(4)]
        m = rt.metric_summary(rows)
        self.assertEqual(m["calibration"]["ece_15"], 0)
        self.assertEqual(m["calibration"]["bins"][-1]["n"], 4)
        self.assertEqual(m["calibration"]["brier_multiclass_sum"], 0)
        rows[0]["probabilities"] = [0, 1, 0, 0]
        m = rt.metric_summary(rows)
        self.assertEqual(m["calibration"]["ece_15"], .25)
        self.assertEqual(m["calibration"]["brier_multiclass_sum"], .5)

    def test_missing_class_and_ties_have_fixed_policy(self):
        m = rt.metric_summary([{"sample_id": "x", "true_class_id": 0, "probabilities": [.25] * 4}])
        self.assertEqual(m["macro_f1"], .25)
        self.assertEqual(m["balanced_accuracy"], 1)
        self.assertIsNone(m["severe_recall"])

    def test_invalid_probability_or_duplicate_is_rejected(self):
        for p in ([0, 0, 0, 0], [float("nan"), 0, 0, 1], [-.1, .1, 0, 1], [1, 0, 0]):
            with self.subTest(p=p), self.assertRaises(RuntimeError):
                rt.metric_summary([{"sample_id": "x", "true_class_id": 0, "probabilities": p}])
        with self.assertRaises(RuntimeError):
            rt.metric_summary(example_records() * 2)

    def test_guardrails_are_paired_and_never_auto_keep(self):
        a = rt.grouped_metrics(example_records())
        same = rt.compare_arms(a, a)
        self.assertFalse(same["all_checks_pass"])
        self.assertEqual(same["scientific_decision"], "PENDING")
        b = copy.deepcopy(a)
        b["pooled"]["severe_recall"] += .1
        self.assertTrue(rt.compare_arms(a, b)["all_checks_pass"])
        b["source_file"]["a"]["per_class"][3]["recall"] -= .051
        self.assertFalse(rt.compare_arms(a, b)["checks"]["supported_major_destroyed_cells"])


class InputAndModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = rt.read_json(rt.CONFIG)
        rt.configure_torch(cls.config)

    def test_reflections_preserve_validity_and_reverse_exactly(self):
        rgb = np.arange(160 * 160 * 3, dtype=np.uint8).reshape(160, 160, 3)
        valid = np.ones((160, 160), dtype=bool)
        valid[:3, :9] = False
        rgb[~valid] = 0
        for h, v in ((False, False), (True, False), (False, True), (True, True)):
            changed = rt.reflect(rgb, h, v)
            mask = rt.reflect(valid, h, v)
            np.testing.assert_array_equal(rt.reflect(changed, h, v), rgb)
            self.assertFalse(np.any(changed[~mask]))

    def test_normalization_preserves_full_canvas_and_black_definition(self):
        rgb = np.full((160, 160, 3), 127, dtype=np.uint8)
        rgb[0, 0] = 0
        value = rt.normalize_rgb(rgb, self.config)
        self.assertEqual(tuple(value.shape), (3, 160, 160))
        decoded = (
            (
                (
                    value * torch.tensor(self.config["input"]["std"])[:, None, None]
                    + torch.tensor(self.config["input"]["mean"])[:, None, None]
                )
                * 255
            )
            .round()
            .byte()
            .permute(1, 2, 0)
            .numpy()
        )
        np.testing.assert_array_equal(decoded, rgb)

    def test_sampler_once_per_epoch_and_independent_of_global_rng(self):
        for n in (1, 16, 17, 2254):
            first = rt.epoch_order(n, 17, 0)
            torch.rand(31)
            self.assertEqual(first, rt.epoch_order(n, 17, 0))
            self.assertEqual(sorted(first), list(range(n)))

    def test_real_architecture_forward_backward_and_identical_initialization(self):
        model = rt.build_model(self.config, synthetic=True)
        initial = rt.state_hash(model)
        other = rt.build_model(self.config, synthetic=True)
        self.assertEqual(initial, rt.state_hash(other))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1521956)
        output = model(torch.rand(2, 3, 160, 160))
        self.assertEqual(tuple(output.shape), (2, 4))
        nn.functional.cross_entropy(output, torch.tensor([0, 3])).backward()
        self.assertTrue(torch.isfinite(model.classifier[-1].weight.grad).all())
        self.assertGreater(model.classifier[-1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.features[0][0].weight.grad.abs().sum().item(), 0)

    def test_no_scratch_training_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "Pretrained weights required"):
            rt.build_model(self.config)


class SafetyTests(unittest.TestCase):
    def test_download_context_loads_trust_roots_and_enforces_tls(self):
        context = driver.verified_download_context()
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertGreater(context.cert_store_stats()["x509_ca"], 0)

    def test_download_context_loads_ca_bundle_into_default_store(self):
        # Some Python builds preload a CA even in a fresh client context.
        client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        with (
            patch.object(driver.ssl, "create_default_context", return_value=client),
            patch.object(client, "load_verify_locations", wraps=client.load_verify_locations) as load,
        ):
            context = driver.verified_download_context()
        load.assert_called_once_with(cafile=driver.certifi.where())
        self.assertIs(context, client)
        self.assertGreater(context.cert_store_stats()["x509_ca"], 0)
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)

    def test_saved_consent_is_scoped_to_exact_download(self):
        spec = rt.read_json(rt.CONFIG)["weights"]
        approved = {"url": spec["url"], "destination": spec["local_path"],
                    "maximum_bytes": spec["maximum_bytes"], "consent": "DESCARGAR"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "consent.json"
            self.assertFalse(driver.has_matching_download_consent(spec, path))
            rt.write_json(path, approved)
            self.assertTrue(driver.has_matching_download_consent(spec, path))
            for key, value in (("url", "https://example.invalid/other"), ("destination", "elsewhere"),
                               ("maximum_bytes", 15000001), ("consent", "NO")):
                rt.write_json(path, {**approved, key: value})
                self.assertFalse(driver.has_matching_download_consent(spec, path))
            for invalid in ("{bad json", "[]"):
                path.write_text(invalid)
                self.assertFalse(driver.has_matching_download_consent(spec, path))

    def test_retry_reuses_exact_consent_and_keeps_verified_https_handler(self):
        config = rt.read_json(rt.CONFIG)
        spec = config["weights"]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(rt, "ROOT", Path(tmp)),
            patch.object(rt, "OUT", Path(tmp)),
        ):
            consent = {"url": spec["url"], "destination": spec["local_path"],
                       "maximum_bytes": spec["maximum_bytes"], "consent": "DESCARGAR", "unix_time": 123}
            path = Path(tmp) / "weight_download_authorization.json"
            rt.write_json(path, consent)
            def no_prompt(_):
                raise AssertionError("Existing explicit authorization must persist")
            with patch("urllib.request.build_opener", side_effect=RuntimeError("network sentinel")) as network:
                with self.assertRaisesRegex(RuntimeError, "network sentinel"):
                    driver.ensure_weights(config, ask=no_prompt)
                handlers = network.call_args.args
                https = [h for h in handlers if isinstance(h, driver.urllib.request.HTTPSHandler)][0]
                self.assertTrue(https._context.check_hostname)
                self.assertEqual(https._context.verify_mode, ssl.CERT_REQUIRED)
                self.assertGreater(https._context.cert_store_stats()["x509_ca"], 0)
            self.assertEqual(rt.read_json(path), consent)

    def test_no_download_when_declined(self):
        config = rt.read_json(rt.CONFIG)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(rt, "ROOT", Path(tmp)),
            patch.object(rt, "OUT", Path(tmp)),
            patch("urllib.request.build_opener") as network,
        ):
            with self.assertRaisesRegex(RuntimeError, "Download not authorized"):
                driver.ensure_weights(config, ask=lambda _: "NO")
            network.assert_not_called()

    def test_partial_training_cannot_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            self.assertEqual(driver.next_action({}, path), "TRAIN")
            with self.assertRaisesRegex(RuntimeError, "partial"):
                driver.next_action({"started": True}, path)
            path.mkdir()
            with self.assertRaisesRegex(RuntimeError, "partial"):
                driver.next_action({}, path)
            (path / "training_complete.json").write_text("{}")
            self.assertEqual(driver.next_action({"started": True}, path), "VERIFY_AND_EVALUATE")

    def test_supervisor_waits_without_any_timeout(self):
        with patch.object(driver.subprocess, "Popen") as spawn:
            spawn.return_value.wait.return_value = 0
            self.assertEqual(driver.supervise(["synthetic-worker"]), 0)
            spawn.return_value.wait.assert_called_once_with()

    def test_manual_interrupt_still_terminates_unresponsive_child(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(rt, "OUT", Path(tmp)),
            patch.object(driver.subprocess, "Popen") as spawn,
            patch.object(driver._platform, "signal_group") as kill,
        ):
            spawn.return_value.pid = 12345
            spawn.return_value.wait.side_effect = [KeyboardInterrupt,
                driver.subprocess.TimeoutExpired("synthetic-worker", .1), 0]
            self.assertEqual(driver.supervise(["synthetic-worker"], grace=.1), 75)
            self.assertEqual([call.args for call in kill.call_args_list],
                             [(spawn.return_value,), (spawn.return_value, True)])


class SyntheticIntegrationTests(unittest.TestCase):
    def test_train_checkpoint_evaluate_reuse_and_tamper_rejection(self):
        # Real orchestration functions; tiny synthetic images/model, never UAV efficacy.
        config = rt.read_json(rt.CONFIG)
        config = copy.deepcopy(config)
        config["weights"]["local_path"] = "synthetic_initialization.bin"
        with tempfile.TemporaryDirectory() as tmp:
            root, rows = Path(tmp), []
            output = root / "out"
            output.mkdir()
            (root / config["weights"]["local_path"]).write_bytes(b"synthetic fixture only")
            rt.write_json(output / "runtime_registration.json", {"synthetic": True})
            rt.write_json(root / "config.json", config)
            for i in range(8):
                rgb = np.full((160, 160, 3), i * 20, dtype=np.uint8)
                Image.fromarray(rgb).save(root / f"{i}.png")
                rows.append(
                    {
                        "sample_id": str(i),
                        "future_split": "TRAIN" if i < 4 else "VALIDATION",
                        "image_path": f"{i}.png",
                        "class_id": str(i % 4),
                        "source_file": "synthetic",
                        "event": "synthetic",
                    }
                )
            with (root / "manifest.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            fold = {"materialized_manifest": "manifest.csv", "train_rows": 4, "validation_rows": 4}
            run = {"run_id": "synthetic_plain", "fold_id": "synthetic", "arm": "plain"}

            def toy_model(*_, **__):
                torch.manual_seed(17)
                return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 4))

            with (
                patch.object(rt, "ROOT", root),
                patch.object(rt, "OUT", output),
                patch.object(rt, "CONFIG", root / "config.json"),
                patch.object(rt, "build_model", toy_model),
            ):
                rt.train(config, run, fold, lambda: None)
                training = rt.verify_training(config, run, fold)
                self.assertEqual(training["total_optimizer_steps"], 30)
                self.assertEqual(training["total_presentations"], 120)
                first = rt.fixed_evaluation(config, run, fold, lambda: None)
                with patch.object(rt, "build_model", side_effect=AssertionError("Must reuse predictions")):
                    self.assertEqual(rt.fixed_evaluation(config, run, fold, lambda: None), first)
                train_ds = rt.CropDataset(root / "manifest.csv", "TRAIN", "flips_hv", config)
                val_ds = rt.CropDataset(root / "manifest.csv", "VALIDATION", "flips_hv", config)
                with patch.object(rt, "flip_parameters", side_effect=AssertionError("Validation must not flip")):
                    val_ds.epoch = 17
                    val_ds[0]
                with patch.object(rt, "flip_parameters", return_value=(True, False)) as flips:
                    train_ds[0]
                    flips.assert_called_once()
                (output / "runs" / run["run_id"] / "epoch_30.pt").write_bytes(b"tampered")
                with self.assertRaisesRegex(RuntimeError, "Checkpoint changed"):
                    rt.verify_training(config, run, fold)


class BlockOrchestrationTests(unittest.TestCase):
    def exercise(self, scenario):
        config = rt.read_json(rt.CONFIG)
        folds = [{"fold_id": config["runs"][i]["fold_id"], "train_rows": 100} for i in range(0, 10, 2)]
        calls, clock = [], [0.]
        with tempfile.TemporaryDirectory() as tmp, patch.object(rt, "OUT", Path(tmp)):
            def progress(status, values, error=None):
                rt.write_json(rt.OUT / "block_status.json", {"status": status, "runs": values, "error": error})

            def train(c, run, fold, guard):
                calls.append(("train", run["run_id"]))
                output = rt.OUT / "runs" / run["run_id"]
                output.mkdir(parents=True)
                if scenario == "partial":
                    raise RuntimeError("synthetic failure")
                rt.write_json(output / "training_complete.json", {})
                clock[0] += 6 * 60 * 60  # Every synthetic run exceeds the old cap.
                guard()

            def evaluate(c, run, fold, guard):
                calls.append(("evaluate", run["run_id"]))
                return {}

            if scenario == "continue_three":
                already = {}
                for run in config["runs"][:3]:
                    path = rt.OUT / "runs" / run["run_id"] / "training_complete.json"
                    rt.write_json(path, {})
                    already[run["run_id"]] = {"started": True, "trained": True, "evaluated": True}
                progress("WINDOW_ENDED", already)
            with (
                patch.object(rt, "preflight", return_value=({"folds": folds}, {})),
                patch.object(rt, "train", train),
                patch.object(rt, "verify_training", return_value={"wall_seconds": 21600}),
                patch.object(rt, "fixed_evaluation", evaluate),
                patch.object(rt, "update_progress", progress),
                patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]),
                patch.object(rt, "report") as report,
            ):
                if scenario == "partial":
                    with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                        driver.run_block(config)
                    with self.assertRaisesRegex(RuntimeError, "partial"):
                        driver.run_block(config)
                    self.assertEqual([kind for kind, _ in calls], ["train"])
                else:
                    expected = 7 if scenario == "continue_three" else 10
                    self.assertEqual(driver.run_block(config), 0)
                    self.assertEqual(len([1 for k, _ in calls if k == "train"]), expected)
                    self.assertEqual(len([1 for k, _ in calls if k == "evaluate"]), 10)
                    report.assert_called_once()
                    self.assertGreater(clock[0], 18000)
                    self.assertEqual(driver.run_block(config), 0)
                    self.assertEqual(len([1 for k, _ in calls if k == "train"]), expected)
                    self.assertEqual(rt.read_json(rt.OUT / "block_status.json")["status"], "COMPLETED")

    def test_only_ten_trainings_and_completed_runs_reused(self):
        self.exercise("complete")

    def test_partial_training_blocks_second_launch(self):
        self.exercise("partial")

    def test_continue_seven_after_three_completed_without_time_cutoff(self):
        self.exercise("continue_three")


class ExecutionRevisionTests(unittest.TestCase):
    def exercise(self, fault=None):
        config = rt.read_json(rt.CONFIG)
        old_config = copy.deepcopy(config)
        old_config["block_budget"] = {"maximum_wall_seconds": 18000}
        run = config["runs"][0]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(rt, "ROOT", Path(tmp)),
            patch.object(rt, "OUT", Path(tmp) / "out"),
            patch.object(rt, "CONFIG", Path(tmp) / "config.json"),
        ):
            prior = rt.OUT / "prior"
            rt.write_json(prior / "config.json", old_config)
            rt.write_json(prior / "registration.json", {"config_sha256": rt.sha256(prior / "config.json")})
            rt.write_json(rt.CONFIG, config)
            completion = {"config_sha256": rt.sha256(prior / "config.json"),
                          "registration_sha256": rt.sha256(prior / "registration.json")}
            output = rt.OUT / "runs" / run["run_id"]
            rt.write_json(output / "training_complete.json", completion)
            registration = {
                "execution_revision": {
                    "prior_config": "out/prior/config.json",
                    "prior_config_sha256": completion["config_sha256"],
                    "prior_registration": "out/prior/registration.json",
                    "prior_registration_sha256": completion["registration_sha256"],
                    "accepted_prior_completions": {
                        run["run_id"]: {
                            **completion,
                            "training_complete_sha256": rt.sha256(output / "training_complete.json"),
                        }
                    },
                }
            }
            rt.write_json(rt.OUT / "runtime_registration.json", registration)
            if fault == "scientific_change":
                config["training"]["learning_rate"] = .01
                rt.write_json(rt.CONFIG, config)
            elif fault == "altered_completion":
                rt.write_json(output / "training_complete.json", {**completion, "rewritten": True})
            elif fault == "unregistered_run":
                run = config["runs"][1]
            elif fault == "altered_archive":
                rt.write_json(prior / "config.json", {"tampered": True})
            if fault:
                with self.assertRaises(RuntimeError):
                    rt.verify_training_provenance(config, run, output, completion)
            else:
                rt.verify_training_provenance(config, run, output, completion)
                self.assertEqual(rt.read_json(output / "training_complete.json"), completion)

    def test_pinned_completed_run_reused_without_rewriting_its_provenance(self):
        self.exercise()

    def test_training_recipe_change_is_not_covered_by_timing_override(self):
        self.exercise("scientific_change")

    def test_tampered_prior_completion_is_rejected(self):
        self.exercise("altered_completion")

    def test_unregistered_prior_run_is_rejected(self):
        self.exercise("unregistered_run")

    def test_tampered_historical_config_is_rejected(self):
        self.exercise("altered_archive")


if __name__ == "__main__":
    unittest.main()
