"""Single-fold orchestration with artificial records; no real model training."""
import copy
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from uavdamage.experiments.yolo import run_uav_yolo11_single as single


class SingleFoldTests(unittest.TestCase):
    def setUp(self):
        self.spec, self.c = single.load_spec()

    def gate(self):
        return {"current_candidate": {"candidate_id": self.spec["experiment_id"]},
                "native_instance_yolo11_single_seed17": {
                    "status": "READY_MANUAL_ONE_RUN", "authorization_consumed": False,
                    "authorized_new_runs": 1, "authorized_model": "yolo11n",
                    "authorized_fold": self.spec["fold_id"], "manual_terminal_execution_only": True,
                    "assistant_scientific_execution_authorized": False, "training_authorized": True,
                    "manual_weight_check_authorized": True, "other_models_authorized": False,
                    "other_folds_authorized": False, "later_seeds_authorized": False,
                    "download_authorized": False, "installation_authorized": False, "keep_allowed": False,
                    "new_inference_authorized": True, "final_event_access_authorized": False,
                    "partial_retry_resume_authorized": False,
                    "authorization_evidence": "explicit synthetic fixture", "authorization_date": "synthetic"}}

    def toy(self, root):
        spec = copy.deepcopy(self.spec)
        spec.update(train_crops=1, validation_crops=4)
        target = np.zeros((160, 160), np.uint8)
        target[40:120, 40:120] = 255
        Image.fromarray(target).save(root / "gt.png")
        Image.fromarray(np.full_like(target, 255)).save(root / "valid.png")
        rows = [{"sample_id": f"s{k}", "class_id": str(k), "label": self.c["classes"][k],
                 "source_file": spec["held_out_source"], "event": "Hurricane Ian",
                 "image_path": f"s{k}.png", "validity_path": "valid.png",
                 "supervised_polygon_pixel_count": "6400"} for k in range(4)]
        train = [{"sample_id": "train", "source_file": "another_source.tif"}]
        fold = {"info": {"fold_id": spec["fold_id"], "held_out_source": spec["held_out_source"]},
                "manifest": root / "manifest.csv", "rows": train + rows, "train": train, "val": rows}
        targets = {r["sample_id"]: root / "gt.png" for r in rows}
        reference = [single.native.common.evaluate_instances(
            r, [{"mask": target > 0, "class_id": int(r["class_id"]), "confidence": .9}],
            target > 0, np.ones_like(target, bool)) for r in rows]
        return spec, fold, targets, reference, target

    def test_config_refuses_extra_training_or_model(self):
        for key, value in (("new_scientific_trainings", 5), ("model_id", "yolo26n"), ("epochs", 1)):
            spec = copy.deepcopy(self.spec)
            spec[key] = value
            with patch.object(single, "read_json", return_value=spec):
                with self.assertRaises(RuntimeError): single.load_spec()

    def test_manual_gate_requires_exact_one_run_and_refuses_consumed_partial_or_assistant_scope(self):
        single.authorization(self.spec, self.gate())
        for key, value in (("authorized_new_runs", 5), ("authorized_fold", "other"),
                           ("status", "PARTIAL_REQUIRES_REVIEW"), ("authorization_consumed", True),
                           ("assistant_scientific_execution_authorized", True), ("training_authorized", False),
                           ("final_event_access_authorized", True)):
            state = self.gate()
            state["native_instance_yolo11_single_seed17"][key] = value
            with self.assertRaises(RuntimeError): single.authorization(self.spec, state)

    def test_selected_source_isolated_and_no_duplicate_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec, fold, _, _, _ = self.toy(Path(tmp))
            self.assertIs(single.selected_fold(spec, [fold]), fold)
            for folds in ([], [fold, fold]):
                with self.assertRaises(RuntimeError): single.selected_fold(spec, folds)
            fold["train"][0]["source_file"] = spec["held_out_source"]
            with self.assertRaises(RuntimeError): single.selected_fold(spec, [fold])

    def test_reference_filters_five_fold_records_to_identical_validation_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec, fold, _, reference, _ = self.toy(Path(tmp))
            extra = {**reference[0], "sample_id": "other_fold", "source_file": "other_source.tif"}
            with patch.object(single.native.common, "historical_yolo", return_value=(reference + [extra], {})):
                paired, metrics = single.paired_reference(self.c, [fold], fold)
            self.assertEqual(paired, reference)
            self.assertEqual(set(metrics["source_file"]), {spec["held_out_source"]})
            self.assertEqual(metrics["pooled"]["building_coverage"], 1)

    def test_changed_paired_reference_refused_before_any_model_operation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(single, "OUT", Path(tmp)), \
                patch.object(single, "source_pins", return_value={}), \
                patch.object(single, "completed_reference_check"):
            root = Path(tmp)
            single.write_json(root / "reference_predictions.json", [])
            single.write_json(root / "reference_metrics.json", {})
            single.write_json(root / "registration.json", {
                "sources": {}, "paired_reference_sha256": single.sha256(root / "reference_predictions.json"),
                "paired_metrics_sha256": single.sha256(root / "reference_metrics.json")})
            single.registration_check(self.c)
            single.write_json(root / "reference_metrics.json", {"macro_f1": .99})
            with self.assertRaises(RuntimeError): single.registration_check(self.c)

    def test_partial_directory_is_not_restarted(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(single, "OUT", Path(tmp)), \
                patch.object(single, "authorization"), patch.object(single, "fit_single") as fitted:
            (Path(tmp) / "run").mkdir()
            with self.assertRaises(RuntimeError): single.run_one(self.spec, self.c)
            fitted.assert_not_called()

    def test_real_orchestration_calls_fit_once_recomputes_masks_and_reuses_completion(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(single, "OUT", Path(tmp)), \
                patch.object(single, "source_pins", return_value={}):
            root = Path(tmp)
            spec, fold, targets, reference, target = self.toy(root)
            single.write_json(
                root / "reference_metrics.json",
                {name: single.native.common.grouped_metrics(reference, self.c) for name in ("yolov8n", "yolo26n")},
            )
            single.write_json(root / "weight_check.json", {"status": "PASS", "synthetic": True})
            single.write_json(root / "registration.json", {"validation_ids": sorted(targets), "representative_ids": []})

            class Model:
                def predict(self, path, **kwargs):
                    k = int(Path(path).stem[1:])
                    class Boxes:
                        cls = torch.tensor([k]); conf = torch.tensor([.9])
                        xyxy = torch.tensor([[40., 40., 120., 120.]])
                        def __len__(self): return 1
                    class Result:
                        boxes = Boxes()
                        class masks: data = torch.tensor((target > 0)[None])
                    return [Result()]

            with (
                patch.object(single, "authorization"),
                patch.object(single.native, "technical_receipt_check"),
                patch.object(single, "progress") as progress,
                patch.object(single.native.common, "data_and_targets", return_value=([fold], targets, {}, {})),
                patch.object(
                    single, "fit_single", return_value=({"training_seconds": 1.0, "peak_rss_bytes": 10}, Model())
                ) as fitted,
            ):
                single.run_one(spec, self.c)
                self.assertEqual(fitted.call_count, 1)
                self.assertEqual(fitted.call_args.args[1], fold)
                self.assertEqual(progress.call_args.args, (spec, "COMPLETED"))
                self.assertEqual(single.read_json(root / "comparison.json")["validation_count"], 4)
                single.run_one(spec, self.c)
                self.assertEqual(fitted.call_count, 1)
                self.assertEqual(single.verify_result(spec, self.c, fold, targets)["pooled"]["building_coverage"], 1)
                (root / "run/masks/s0.npz").write_bytes(b"changed")
                with self.assertRaises(RuntimeError): single.verify_result(spec, self.c, fold, targets)

    def test_error_consumes_one_scope_and_stops_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(single, "OUT", Path(tmp)):
            root = Path(tmp)
            spec, fold, targets, _, _ = self.toy(root)
            single.write_json(root / "registration.json", {"validation_ids": sorted(targets), "representative_ids": []})
            single.write_json(root / "weight_check.json", {"status": "PASS", "synthetic": True})
            with (
                patch.object(single, "authorization"),
                patch.object(single.native, "technical_receipt_check"),
                patch.object(single, "progress") as progress,
                patch.object(single.native.common, "data_and_targets", return_value=([fold], targets, {}, {})),
                patch.object(single, "fit_single", side_effect=RuntimeError("synthetic interruption")) as fitted,
                patch.object(single.native, "evaluate_yolo") as inference,
            ):
                with self.assertRaises(RuntimeError): single.run_one(spec, self.c)
                self.assertEqual(fitted.call_count, 1)
                inference.assert_not_called()
                self.assertEqual(progress.call_args.args, (spec, "PARTIAL_REQUIRES_REVIEW"))

    def test_native_loss_schema_keeps_dfl_and_refuses_l1_nonzero_semantic_or_incomplete_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results.csv"
            fields = [
                f"{role}/{part}_loss" for role in ("train", "val") for part in ("box", "seg", "cls", "dfl", "sem")
            ]
            p.write_text(
                "epoch,"
                + ",".join(fields)
                + "\n1,"
                + ",".join("0" if "sem_loss" in name else "0.25" for name in fields)
                + "\n"
            )
            history = single.native_loss_history(p, 1)
            self.assertEqual(history[0]["val/sem_loss"], 0)
            with self.assertRaises(RuntimeError): single.native_loss_history(p, 30)
            p.write_text(p.read_text().replace(",0,", ",0.5,", 1))
            with self.assertRaises(RuntimeError): single.native_loss_history(p, 1)
            p.write_text(
                "epoch,"
                + ",".join(fields)
                + "\n1,"
                + ",".join("0" if "sem_loss" in name else "0.25" for name in fields)
                + "\n"
            )
            p.write_text(p.read_text().replace("dfl_loss", "l1_loss"))
            with self.assertRaises(KeyError): single.native_loss_history(p, 1)

    def test_progress_closes_scope_and_preserves_other_experiment_history(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(single, "OUT", Path(tmp)), \
                patch.object(single, "STATE", Path(tmp) / "state.json"):
            state = self.gate()
            state["current_review_gate"] = {}
            state["unrelated_completed_experiment"] = {"unchanged": True}
            single.write_json(single.STATE, state)
            single.progress(self.spec, "STARTED")
            with self.assertRaises(RuntimeError): single.authorization(self.spec, single.read_json(single.STATE))
            single.progress(self.spec, "COMPLETED", trainings=1, epochs=30)
            after = single.read_json(single.STATE)
            self.assertEqual(after["unrelated_completed_experiment"], {"unchanged": True})
            self.assertEqual(after["native_instance_yolo11_single_seed17"]["authorized_new_runs"], 0)
            self.assertFalse(after["current_review_gate"]["training_authorized"])

    def test_download_requires_exact_explicit_consent_before_network(self):
        with patch.object(single.urllib.request, "urlopen") as external:
            for answer in ("", "si", "DESCARGAR TODO", "descargar"):
                with self.assertRaises(RuntimeError): single.acquire_weight(self.c, answer)
            external.assert_not_called()

    def response(self, payload):
        class Response(io.BytesIO):
            headers = {"Content-Length": str(len(payload))}
            def geturl(self): return "https://release-assets.githubusercontent.com/artificial-fixture"
        return Response(payload)

    def test_download_one_verified_file_without_retry_or_other_model(self):
        payload = b"artificial weight bytes; never a scientific model"
        c = copy.deepcopy(self.c)
        c["models"]["yolo11n"]["weight_sha256"] = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.object(single, "OUT", Path(tmp) / "out"), \
                patch.object(single.native, "OUT", Path(tmp) / "native"), \
                patch.object(single, "source_pins", return_value={}), \
                patch.object(single.urllib.request, "urlopen", return_value=self.response(payload)) as external:
            single.OUT.mkdir()
            path = single.acquire_weight(c, "DESCARGAR")
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(external.call_args.args[0], self.c["models"]["yolo11n"]["weight_url"])
            self.assertEqual(external.call_count, 1)
            with self.assertRaises(RuntimeError): single.acquire_weight(c, "DESCARGAR")
            self.assertEqual(external.call_count, 1)
            self.assertFalse(single.native.weight_path(c, "yolo26n").exists())
            self.assertEqual(single.read_json(single.OUT / "download_receipt.json")["manual_input"], "DESCARGAR")

    def test_download_hash_mismatch_preserves_partial_and_refuses_automatic_retry(self):
        payload = b"wrong artificial bytes"
        with tempfile.TemporaryDirectory() as tmp, patch.object(single, "OUT", Path(tmp) / "out"), \
                patch.object(single.native, "OUT", Path(tmp) / "native"), \
                patch.object(single, "source_pins", return_value={}), \
                patch.object(single.urllib.request, "urlopen", return_value=self.response(payload)) as external:
            single.OUT.mkdir()
            with self.assertRaises(RuntimeError): single.acquire_weight(self.c, "DESCARGAR")
            weight = single.native.weight_path(self.c, "yolo11n")
            self.assertFalse(weight.exists())
            self.assertTrue(weight.with_suffix(".pt.partial").is_file())
            with self.assertRaises(RuntimeError): single.acquire_weight(self.c, "DESCARGAR")
            self.assertEqual(external.call_count, 1)

    def test_download_excess_size_refused_before_writing_payload(self):
        payload = b"0123456789"
        c = copy.deepcopy(self.c); c["models"]["yolo11n"]["maximum_download_bytes"] = 5
        with tempfile.TemporaryDirectory() as tmp, patch.object(single, "OUT", Path(tmp) / "out"), \
                patch.object(single.native, "OUT", Path(tmp) / "native"), \
                patch.object(single, "source_pins", return_value={}), \
                patch.object(single.urllib.request, "urlopen", return_value=self.response(payload)):
            single.OUT.mkdir()
            with self.assertRaises(RuntimeError): single.acquire_weight(c, "DESCARGAR")
            self.assertFalse(single.native.weight_path(c, "yolo11n").exists())

    def test_setup_noninteractive_or_declined_consent_never_downloads(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(single, "OUT", Path(tmp)), \
                patch.object(single.native, "weight_path", return_value=Path(tmp) / "missing.pt"), \
                patch.object(single, "authorization", return_value={"manual_weight_check_authorized": True}), \
                patch.object(single.urllib.request, "urlopen") as external, \
                patch.object(single.native, "check_weights") as checked:
            with patch.object(single.sys.stdin, "isatty", return_value=False):
                with self.assertRaises(RuntimeError): single.setup_weights(self.spec, self.c)
            with (
                patch.object(single.sys.stdin, "isatty", return_value=True),
                patch("builtins.input", return_value="NO"),
            ):
                with self.assertRaises(RuntimeError): single.setup_weights(self.spec, self.c)
            external.assert_not_called(); checked.assert_not_called()

    def test_native_validation_loss_parser_and_final_checkpoint_on_artificial_data(self):
        from ultralytics import YOLO
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); dataset = root / "dataset"
            for role in ("train", "val"):
                for kind in ("images", "labels", "validity"):
                    (dataset / kind / role).mkdir(parents=True)
                for k in range(4):
                    rgb = np.full((160, 160, 3), 80 + k * 20, np.uint8)
                    valid = np.full((160, 160), 255, np.uint8)
                    rgb[:, :20] = 0; valid[:, :20] = 0
                    Image.fromarray(rgb).save(dataset / "images" / role / f"{k}.png")
                    Image.fromarray(valid).save(dataset / "validity" / role / f"{k}.valid.png")
                    (dataset / "labels" / role / f"{k}.txt").write_text(f"{k} .25 .25 .75 .25 .75 .75 .25 .75\n")
            yaml = dataset / "dataset.yaml"
            yaml.write_text(
                f"path: {dataset}\ntrain: images/train\nval: images/val\nnames: [no damage, minor damage, major "
                f"damage, destroyed]\n"
            )
            weight = root / "artificial.pt"
            c = copy.deepcopy(self.c)
            c["training"].update(epochs=1, batch=2, threads=1)
            folder = root / "run"; folder.mkdir()
            with single.engine.offline_execution():
                model = YOLO("yolo11n-seg.yaml", task="segment"); model.save(weight)
                with patch.object(single.native, "verified_weight", return_value=weight):
                    result, evaluated = single.fit_single(c, {"info": {"dataset_yaml": str(yaml)}}, folder)
            self.assertEqual(result["epochs_completed"], 1)
            self.assertEqual(len(result["validation_seconds"]), 1)
            self.assertTrue(result["native_transfer"]["all_compatible_weights_exact"])
            self.assertEqual(evaluated.model.model[-1].nc, 4)
            self.assertTrue((folder / "loss_curves.png").is_file())
            self.assertIn("train/dfl_loss", single.read_json(folder / "loss_history.json")[0])
            self.assertIn("val/sem_loss", single.read_json(folder / "loss_history.json")[0])


if __name__ == "__main__":
    unittest.main()
