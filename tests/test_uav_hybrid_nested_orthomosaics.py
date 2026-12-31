"""Leakage, selection/restoration, native synthetic integration and launch guards."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from uavdamage import _platform
from uavdamage.experiments.hybrid import uav_hybrid_nested_orthomosaics as exp
from uavdamage.experiments.hybrid import run_uav_hybrid_nested_orthomosaics as run


class ToyDataset:
    def __init__(self, prefix):
        self.items = [{"sample_id": f"{prefix}{i}"} for i in range(4)]
        self.x = torch.randn(4, 3)

    def __len__(self):
        return 4

    def __getitem__(self, i):
        return self.x[i], i


def source_fixture(root):
    rows = []
    for source in ("a", "b", "c", "d", "e"):
        for k in range(4):
            sid = f"{source}{k}"
            row = {
                field: sid
                for field in (
                    "sample_id",
                    "building_id",
                    "building_group_id",
                    "split_group_id",
                    "image_raw_sha256",
                    "image_file_sha256",
                )
            }
            row.update(
                source_file=source,
                class_id=str(k),
                event="Hurricane Ian",
                future_split="VALIDATION" if source == "e" else "TRAIN",
            )
            for kind, extension in (("image", ".png"), ("label", ".txt"), ("validity", ".valid.png")):
                path = root / (sid + extension)
                if kind == "label":
                    path.write_text(f"{k} 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n")
                else:
                    Image.fromarray(
                        np.full(
                            (160, 160, 3) if kind == "image" else (160, 160),
                            127 if kind == "image" else 255,
                            np.uint8,
                        )
                    ).save(path)
                row[kind + "_path"] = path.name
            rows.append(row)
    return {"rows": rows, "train": rows[:16], "val": rows[16:], "manifest": root / "manifest.csv",
            "info": {"fold_id": "synthetic", "held_out_source": "e"}}


class NestedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.c = exp.load_config()

    def test_real_metadata_has_five_clean_nested_partitions_and_exact_oof_coverage(self):
        folds, _, audit, _ = exp.data(self.c, assets=False)
        self.assertEqual([len(f["core"]) for f in folds], [1912, 2323, 2139, 2323, 2326])
        self.assertEqual([len(f["inner"]) for f in folds], [342, 342, 342, 577, 342])
        self.assertEqual(sum(len(f["outer"]) for f in folds), 3242)
        self.assertEqual(audit["final_event_asset_reads"], 0)
        self.assertFalse(audit["outer_used_for_checkpoint_selection"])

    def test_outer_labels_do_not_control_inner_source(self):
        with tempfile.TemporaryDirectory() as td:
            f = source_fixture(Path(td))
            selected = exp.nested_fold(f, self.c)["inner_source"]
            changed = deepcopy(f)
            for row in changed["val"]:
                row["class_id"] = "3"
            self.assertEqual(exp.nested_fold(changed, self.c)["inner_source"], selected)
            self.assertEqual(selected, "a")  # earliest name on exact support ties

    def test_each_group_and_hash_must_be_isolated_across_all_roles(self):
        with tempfile.TemporaryDirectory() as td:
            original = source_fixture(Path(td))
            for field in self.c["split"]["isolation_fields"]:
                f = deepcopy(original)
                f["val"][0][field] = f["train"][0][field]
                with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "leakage"):
                    exp.nested_fold(f, self.c)

    def test_detector_yaml_and_symlinks_exclude_every_outer_asset(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f = exp.nested_fold(source_fixture(root), self.c)
            p = exp.make_detector_dataset(f, root / "new", self.c)
            dataset = p.parent
            self.assertEqual(
                {p.stem for p in (dataset / "images/train").glob("*.png")}, {r["sample_id"] for r in f["core"]}
            )
            self.assertEqual(
                {p.stem for p in (dataset / "images/val").glob("*.png")}, {r["sample_id"] for r in f["inner"]}
            )
            outer = {r["sample_id"] for r in f["outer"]}
            self.assertFalse(any(p.stem in outer for p in dataset.rglob("*")))
            for image in (dataset / "images/train").glob("*.png"):
                self.assertTrue(image.samefile(root / image.name))
                if not _platform.WINDOWS:
                    self.assertTrue(image.is_symlink())
            with self.assertRaisesRegex(RuntimeError, "overwrite"):
                exp.make_detector_dataset(f, root / "new", self.c)

    def test_selection_keeps_earliest_tie_and_stops_after_five_nonimproving_epochs(self):
        selection = exp.LossSelection(5)
        losses = [2., 1., 1., 1.2, 1.1, 1., 1.4]
        statuses = [selection.observe(i + 1, value) for i, value in enumerate(losses)]
        self.assertEqual(selection.best_epoch, 2)
        self.assertEqual(statuses[-1], (False, True))
        self.assertTrue(all(not stop for _, stop in statuses[:-1]))

    def test_selection_blocks_nonfinite_losses_and_noncontiguous_epochs(self):
        for value in (float("nan"), float("inf"), -.1):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                exp.LossSelection().observe(1, value)
        with self.assertRaises(RuntimeError):
            exp.LossSelection().observe(2, 1.)

    def test_classifier_restores_selected_full_state_instead_of_final_epoch(self):
        train, inner = ToyDataset("t"), ToyDataset("v")
        model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 4))
        c = deepcopy(self.c)
        c["training"]["batch_size"] = 4
        original_loss = nn.functional.cross_entropy
        inner_losses = iter([2., 1., 1., 1.2, 1.1, 1., 1.4])
        def loss(inputs, targets, **kwargs):
            if kwargs.get("reduction") == "sum":
                self.assertFalse(model.training)
                return torch.tensor(next(inner_losses) * len(targets))
            return original_loss(inputs, targets, **kwargs)
        with tempfile.TemporaryDirectory() as td, patch.object(nn.functional, "cross_entropy", loss):
            p = Path(td)
            selected = exp.train_classifier(c, model, train, inner, p, lambda: None)
            history = exp.read_json(p / "loss_history.json")
            self.assertEqual(len(history), 7)
            self.assertEqual(exp.read_json(p / "training_summary.json")["selected_epoch"], 2)
            self.assertEqual(exp.ft.classifier.state_hash(selected), history[1]["model_state_sha256"])
            self.assertNotEqual(history[-1]["model_state_sha256"], history[1]["model_state_sha256"])
            self.assertEqual(len(list(p.glob("*.pt"))), 1)
            exp.verify_selection(p, c)

    def test_classifier_leakage_is_blocked_before_update(self):
        dataset = ToyDataset("same")
        with tempfile.TemporaryDirectory() as td, self.assertRaisesRegex(RuntimeError, "leakage"):
            exp.train_classifier(self.c, nn.Linear(3, 4), dataset, dataset, Path(td), lambda: None)

    def test_native_detector_selects_loss_not_ap_and_never_overwrites_on_tie(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            trainer = object.__new__(exp.InnerLossTrainer)
            trainer.save_dir = p
            trainer.wdir = p / "weights"
            trainer.best = trainer.wdir / "best.pt"
            trainer.args = SimpleNamespace(device="cpu")
            trainer.ema = SimpleNamespace(ema=nn.Linear(3, 4))
            trainer.stop = False
            trainer.tloss = None
            trainer.label_loss_items = lambda _: {"train/cls_loss": .1}
            previous_hash = None
            for i, loss in enumerate([2., 1., 1., 1.1, 1.2, 1.3, 1.4]):
                trainer.epoch = i
                metrics = {f"val/{key}": loss / 4 for key in ("box_loss", "seg_loss", "cls_loss", "dfl_loss")}
                metrics["fitness"] = i / 10  # AP improves while loss deteriorates
                trainer.validator = lambda _: dict(metrics)
                trainer.validate()
                saved = trainer.save_model()
                if i == 1:
                    previous_hash = exp.sha256(trainer.best)
                if i >= 2:
                    self.assertFalse(saved)
                    self.assertEqual(exp.sha256(trainer.best), previous_hash)
            saved = torch.load(trainer.best, weights_only=False)
            self.assertEqual(saved["epoch"], 1)
            self.assertTrue(trainer.stop)
            self.assertTrue(all(v.dtype == torch.float32 for v in saved["ema"].parameters()))
            self.assertEqual(trainer.inner_selection.best_epoch, 2)
            self.assertFalse((p / "weights/last.pt").exists())

    def test_native_validity_trainer_runs_on_synthetic_only_and_reloads_selected_checkpoint(self):
        from ultralytics import YOLO
        from uavdamage.experiments.yolo.run_yolov8_uav_phase9_baseline import training_arguments
        with tempfile.TemporaryDirectory() as td, run.offline_execution():
            root = Path(td)
            f = exp.nested_fold(source_fixture(root), self.c)
            yaml = exp.make_detector_dataset(f, root / "run", self.c)
            training = {
                **self.c["detector"]["training"],
                "epochs": 2,
                "batch": 4,
                "run_name": "synthetic",
                "pretrained": False,
            }
            args = training_arguments(
                {"dataset_yaml": str(yaml), "training": training, "environment": self.c["detector"]["environment"]},
                root / "run",
            )
            model = YOLO("yolov8n-seg.yaml", task="segment")  # random initialization, no pretrained asset
            model.train(trainer=exp.InnerLossTrainer, **args)
            history = exp.read_json(model.trainer.save_dir / "loss_history.json")
            saved = torch.load(model.trainer.best, weights_only=False)
            self.assertEqual(len(history), 2)
            self.assertEqual(saved["epoch"] + 1, min(history, key=lambda r: r["inner_loss"])["epoch"])
            self.assertTrue(all(torch.isfinite(v).all() for v in model.model.state_dict().values()))
            self.assertEqual(model.trainer.test_loader.dataset.im_files.__len__(), len(f["inner"]))

    def test_preflight_partial_blocks_before_model_or_launch(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(exp, "OUT", Path(td)),
            patch.object(run, "state_gate"),
            patch.object(exp, "space_check"),
        ):
            p = Path(td) / "folds/f"
            p.mkdir(parents=True)
            (p / "population.json").write_text("{}")
            (p / "models").mkdir()
            with self.assertRaisesRegex(RuntimeError, "partial/complete"):
                run.preflight(self.c, [{"info": {"fold_id": "f"}}])
            self.assertFalse((Path(td) / "launch_all.json").exists())

    def test_no_pooled_report_from_partial_folds(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(exp, "OUT", Path(td)),
            self.assertRaisesRegex(RuntimeError, "All five"),
        ):
            exp.comparison(self.c, [{"info": {"fold_id": "missing"}}], {})

    def test_hybrid_outer_evaluation_keeps_missed_buildings_in_denominator(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f = exp.nested_fold(source_fixture(root), self.c)
            targets = {}
            mask = np.zeros((160, 160), dtype=bool)
            mask[30:80, 30:80] = True
            for i, row in enumerate(f["outer"]):
                row["label"] = self.c["classes"][int(row["class_id"])]
                row["supervised_polygon_pixel_count"] = str(mask.sum())
                target = root / (row["sample_id"] + "_target.png")
                Image.fromarray(mask.astype(np.uint8) * 255).save(target)
                targets[row["sample_id"]] = target
                instances = [] if i == 3 else [{"mask": mask, "class_id": i, "confidence": .9}]
                exp.common.save_instances(root / "outer/segmentation/masks" / (row["sample_id"] + ".npz"), instances)
            outer = exp.ProposalDataset(self.c, f, f["outer"], root / "outer/segmentation", targets, matched=False)
            probabilities = np.eye(4, dtype=np.float32)[:3]
            baseline = exp.baseline_records(f, targets, root / "outer/segmentation")
            exp.write_json(root / "outer/reference_metrics.json", exp.common.grouped_metrics(baseline, self.c))
            with exp.outer_cache(root):
                records, conditional = exp.hybrid.records_from_probabilities(
                    self.c, f, targets, outer.items, probabilities
                )
                metrics = exp.hybrid.score(self.c, records, conditional)
            self.assertEqual(len(records), 4)
            self.assertEqual(len(conditional), 3)
            self.assertEqual(metrics["conditional_classifier_excluded_misses"], 1)
            self.assertEqual(metrics["pooled"]["missed_targets"], 1)
            self.assertEqual(metrics["pooled"]["dangerous_false_negative_count"], 1)
            self.assertEqual(metrics["pooled"]["building_coverage"], .75)

    def test_scope_gate_blocks_stale_partial_consumed_and_assistant_execution(self):
        gate = {"preparation_authorized": True, "assistant_scientific_execution_authorized": False,
                "final_event_access_authorized": False, "config_sha256": exp.sha256(exp.CONFIG),
                "status": "PREPARED_NOT_STARTED", "manual_launch_available": True}
        state = {
            "current_candidate": {"candidate_id": self.c["experiment_id"]},
            "hybrid_nested_orthomosaics_seed17": gate,
        }
        with patch.object(exp, "read_json", return_value=state):
            run.state_gate(self.c)
        for change in ({"status": "PARTIAL_REQUIRES_REVIEW"}, {"manual_launch_available": False},
                       {"assistant_scientific_execution_authorized": True}, {"config_sha256": "stale"}):
            changed = deepcopy(state)
            changed["hybrid_nested_orthomosaics_seed17"].update(change)
            with (
                self.subTest(change=change),
                patch.object(exp, "read_json", return_value=changed),
                self.assertRaises(RuntimeError),
            ):
                run.state_gate(self.c)

    def test_output_cache_context_restores_original_on_error(self):
        previous = exp.hybrid.OUT
        with self.assertRaises(ValueError):
            with exp.outer_cache(Path("temporary")):
                raise ValueError("synthetic")
        self.assertEqual(exp.hybrid.OUT, previous)


if __name__ == "__main__":
    unittest.main()
