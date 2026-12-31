"""Fixed training-bag, split safety, loader and trace tests without ML runs."""
import copy
import json
import random
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from uavdamage.experiments.yolo.prepare_yolov8_uav_stratified_bootstrap import (
    CONFIG, audit_index_loader, configure_offline, validate_config,
)
configure_offline()

from uavdamage.experiments.yolo.yolov8_uav_stratified_bootstrap import (
    CLASSES, build_schedule, preparation_gate, summarize,
)
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import EpochBudgetSampler
from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_trainer import RuntimeTrace
from uavdamage.experiments.yolo.yolov8_uav_bootstrap_trainer import trainer_class
from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer


def rows():
    result = []
    for source, counts in (("source_a", (19, 9, 4, 1)), ("source_b", (8, 7, 3, 2))):
        for cid, (label, n) in enumerate(zip(CLASSES, counts)):
            for i in range(n):
                sid = f"{source}_{cid}_{i:03d}"
                result.append({"sample_id": sid, "label": label, "class_id": str(cid),
                               "future_split": "TRAIN", "source_file": source, "event": "development",
                               "building_group_id": sid, "split_group_id": sid})
    return result


class FixedBootstrapTests(unittest.TestCase):
    def test_exact_proportions_and_fixed_multiplicity_for_every_epoch(self):
        data = rows()
        schedule = build_schedule(data, "heldout")
        by_id = {r["sample_id"]: r for r in data}
        expected = Counter((r["source_file"], r["label"]) for r in data)
        bag_counts = Counter(schedule.bag)
        self.assertLess(len(bag_counts), len(data))
        self.assertGreater(max(bag_counts.values()), 1)
        for epoch in schedule.epochs:
            self.assertEqual(len(epoch), len(data))
            self.assertEqual(Counter(epoch), bag_counts)
            self.assertEqual(Counter((by_id[s]["source_file"], by_id[s]["label"]) for s in epoch), expected)
        self.assertNotEqual(schedule.epochs[0], schedule.epochs[1])

    def test_singleton_stratum_is_never_lost_or_overweighted(self):
        for seed in (17, 29, 43):
            schedule = build_schedule(rows(), "heldout", seed=seed)
            self.assertEqual(Counter(schedule.bag)["source_a_3_000"], 1)
            summary = summarize(schedule, rows())
            self.assertEqual(summary["by_class"]["destroyed"]["draws_per_epoch"], 3)

    def test_manifest_order_determinism_and_global_rng_isolation(self):
        before = random.getstate()
        a = build_schedule(rows(), "heldout")
        b = build_schedule(list(reversed(rows())), "heldout")
        self.assertEqual(a, b)
        self.assertEqual(random.getstate(), before)

    def test_seeds_change_membership_and_order_but_not_exposure(self):
        schedules = [build_schedule(rows(), "heldout", seed=s) for s in (17, 29, 43)]
        self.assertEqual(len({tuple(sorted(Counter(s.bag).items())) for s in schedules}), 3)
        self.assertEqual(len({s.epochs[0] for s in schedules}), 3)
        self.assertEqual(len({s.stratum_counts for s in schedules}), 1)

    def test_shorter_budget_does_not_change_bag(self):
        a, b = [build_schedule(rows(), "heldout", epochs=n) for n in (2, 30)]
        self.assertEqual(a.bag, b.bag)
        self.assertEqual(a.epochs, b.epochs[:2])

    def test_validation_final_event_and_protected_groups_rejected(self):
        for mutation, message in (({"future_split": "VALIDATION"}, "Only TRAIN"),
                                  ({"source_file": "heldout"}, "Held-out"),
                                  ({"event": "Hurricane Laura"}, "Final event"),
                                  ({"source_file": "laura_source"}, "Final event"),
                                  ({"class_id": "3"}, "Class ID"),
                                  ({"building_group_id": ""}, "protected unit")):
            data = rows()
            data[0].update(mutation)
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, message):
                build_schedule(data, "heldout")
        with self.assertRaisesRegex(ValueError, "Final event"):
            build_schedule(rows(), "Laura")
        for key in ("sample_id", "building_group_id", "split_group_id"):
            data = rows()
            data[1][key] = data[0][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                build_schedule(data, "heldout")

    def test_missing_classes_and_invalid_seed_fail(self):
        with self.assertRaisesRegex(ValueError, "four training classes"):
            build_schedule([r for r in rows() if r["label"] != "destroyed"], "heldout")
        for seed in (-1, 2.5, True):
            with self.assertRaisesRegex(ValueError, "integer seed"):
                build_schedule(rows(), "heldout", seed=seed)

    def test_actual_loader_retains_partial_batches_and_remaps_dataset_order(self):
        audit = audit_index_loader(build_schedule(rows(), "heldout", epochs=3))
        self.assertEqual(audit["batches"], 12)
        self.assertEqual(audit["presentations"], 159)
        self.assertEqual(audit["optimizer_steps_executed"], 0)

    def test_extra_epoch_mid_epoch_reset_and_wrong_dataset_fail(self):
        schedule = build_schedule(rows(), "heldout", epochs=1)
        sampler = EpochBudgetSampler(schedule, schedule.sample_ids)
        stream = iter(sampler)
        next(stream)
        with self.assertRaisesRegex(ValueError, "before epoch completion"):
            next(iter(sampler))
        list(stream)
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            list(sampler)
        with self.assertRaisesRegex(ValueError, "population differs"):
            EpochBudgetSampler(schedule, schedule.sample_ids[:-1])

    def test_preparation_does_not_authorize_or_choose_pending_decisions(self):
        config = json.loads(CONFIG.read_text())
        validate_config(config)
        for key in config["authorization"]:
            changed = copy.deepcopy(config)
            changed["authorization"][key] = key != "preparation_authorized"
            with self.subTest(key=key), self.assertRaises(ValueError):
                preparation_gate(changed)
        for field, value in (("selected_scope", "matched_ensembles"), ("new_runs_authorized", 15)):
            changed = copy.deepcopy(config)
            changed["comparison"][field] = value
            with self.assertRaisesRegex(ValueError, "separate registration"):
                preparation_gate(changed)
        changed = copy.deepcopy(config)
        changed["decision_rule"]["primary_metric"] = "pooled_binary_severe_safety_recall"
        with self.assertRaisesRegex(ValueError, "metric questions"):
            preparation_gate(changed)
        changed = copy.deepcopy(config)
        changed["training"]["augmentation"]["fliplr"] = .5
        with self.assertRaisesRegex(ValueError, "Frozen training"):
            validate_config(changed)


class BootstrapTrainerTests(unittest.TestCase):
    def setUp(self):
        self.schedule = build_schedule(rows(), "heldout")
        self.cls = trainer_class(self.schedule, {"seed": 17})
        self.trainer = object.__new__(self.cls)
        self.trainer.args = SimpleNamespace(workers=0)

    def test_model_factory_is_original_and_validation_loader_delegates(self):
        self.assertIs(self.cls.get_model, ValiditySegmentationTrainer.get_model)
        self.assertIsNone(self.cls.augmentation_profile)
        with patch.object(ValiditySegmentationTrainer, "get_dataloader", return_value="VAL") as parent:
            self.assertEqual(self.trainer.get_dataloader("heldout", 16, -1, "val"), "VAL")
            parent.assert_called_once_with("heldout", 16, -1, "val")
        self.assertFalse(hasattr(self.trainer, "bootstrap_trace"))

    def test_training_loader_dispatch_rejects_rebuild(self):
        with (
            patch.object(self.cls, "build_dataset", return_value="DATA"),
            patch(
                "uavdamage.experiments.yolo.yolov8_uav_bootstrap_trainer.build_index_loader", return_value="LOADER"
            ) as loader,
        ):
            self.assertEqual(self.trainer.get_dataloader("train", 16, -1, "train"), "LOADER")
            loader.assert_called_once_with(self.schedule, "DATA")
            with self.assertRaisesRegex(ValueError, "rebuild/retry"):
                self.trainer.get_dataloader("train", 16, -1, "train")

    def test_member_seed_and_epoch_budget_cannot_drift(self):
        with self.assertRaisesRegex(ValueError, "paired control"):
            trainer_class(self.schedule, {"seed": 29})
        with self.assertRaisesRegex(ValueError, "30-epoch"):
            trainer_class(build_schedule(rows(), "heldout", epochs=2), {"seed": 17})

    def test_runtime_trace_rejects_wrong_order_and_unfinished_work(self):
        trace = RuntimeTrace(self.schedule)
        with self.assertRaisesRegex(ValueError, "Actual training batch"):
            trace.observe_batch(0, ["wrong.png"])
        with self.assertRaisesRegex(ValueError, "Epoch replay"):
            trace.observe_batch(1, [f"{s}.png" for s in self.schedule.epochs[0][:16]])
        with self.assertRaisesRegex(ValueError, "batch budget"):
            trace.finish()

    def test_synthetic_full_trace_checks_partial_batches_and_update_positions(self):
        trace = RuntimeTrace(self.schedule)
        last = -1
        for epoch, ids in enumerate(self.schedule.epochs):
            for start in range(0, len(ids), 16):
                trace.observe_batch(epoch, [f"{s}.png" for s in ids[start:start+16]])
                ni, nw = trace.batch_count-1, trace.budget["warmup_batches"]
                accumulation = max(1, round(1 + 3*ni/nw)) if ni < nw else 4
                if ni-last >= accumulation:
                    trace.observe_optimizer_step()
                    last = ni
        result = trace.finish()
        self.assertEqual(result["presentations"], 1590)
        self.assertEqual(result["batches"], 120)

    def test_preprocessing_and_optimizer_hooks_delegate_and_trace(self):
        self.trainer.bootstrap_trace = RuntimeTrace(self.schedule)
        self.trainer.epoch = 0
        batch = {"im_file": [f"{s}.png" for s in self.schedule.epochs[0][:16]]}
        with patch.object(ValiditySegmentationTrainer, "preprocess_batch", return_value="BATCH") as parent:
            self.assertEqual(self.trainer.preprocess_batch(batch), "BATCH")
            parent.assert_called_once_with(batch)
        with patch.object(ValiditySegmentationTrainer, "optimizer_step") as parent:
            self.trainer.optimizer_step()
            parent.assert_called_once()
        self.assertEqual(self.trainer.bootstrap_trace.optimizer_indices, [0])

    def test_nonfinite_loss_or_collapse_stops_without_retry(self):
        import torch
        for loss, fitness in ((float("nan"), .2), (1., float("nan")), (1., 0.)):
            self.trainer.loss, self.trainer.fitness = torch.tensor(loss), fitness
            self.trainer.best_fitness = .2
            with self.assertRaisesRegex(ValueError, "automatic training retry"):
                self.trainer._handle_nan_recovery(0)
        self.trainer.loss, self.trainer.fitness = torch.tensor(1.), .2
        self.assertFalse(self.trainer._handle_nan_recovery(0))


if __name__ == "__main__":
    unittest.main()
