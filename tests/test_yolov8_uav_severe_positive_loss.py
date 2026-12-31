"""Loss/gradient equivalence with synthetic tensors, without dataset training."""
import copy
import os
import pickle
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
LOCAL = Path(__file__).resolve().parents[1] / "outputs/local_context/yolov8_uav_severe_positive_seed17"
(LOCAL / "runtime_settings").mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(LOCAL / "runtime_settings")
os.environ["MPLCONFIGDIR"] = str(LOCAL / "matplotlib_cache")

import torch
from torch.nn import functional as F
from uavdamage.experiments.yolo.yolov8_uav_severe_positive_loss import (
    PositiveOnlyBCE, SeverePositiveSegmentationLoss,
    SeverePositiveSegmentationModel, SeverePositiveSegmentationTrainer,
)
from uavdamage.validity.yolov8_uav_validity import MaskedV8SegmentationLoss, ValiditySegmentationTrainer
from uavdamage.reporting.review_yolov8_uav_control_severe_errors import select_rows


def fixture():
    """Pinned loss API with actual target assignment, no model forward pass."""
    model = torch.nn.Module()
    model.register_parameter("dummy", torch.nn.Parameter(torch.zeros(1)))
    model.model = [SimpleNamespace(nc=4, reg_max=16, stride=torch.tensor([8., 16., 32.]))]
    model.args = SimpleNamespace(box=7.5, cls=.5, dfl=1.5, overlap_mask=True)
    generator = torch.Generator().manual_seed(17)
    predictions = {
        "boxes": torch.randn(2, 64, 21, generator=generator, requires_grad=True),
        "scores": torch.randn(2, 4, 21, generator=generator, requires_grad=True),
        "feats": [torch.zeros(2, 1, n, n) for n in (4, 2, 1)],
        "mask_coefficient": torch.randn(2, 2, 21, generator=generator, requires_grad=True),
        "proto": torch.randn(2, 2, 8, 8, generator=generator, requires_grad=True),
    }
    validity = torch.ones(2, 8, 8)
    validity[:, :, :2] = 0
    batch = {"batch_idx": torch.tensor([0., 1.]), "cls": torch.tensor([[2.], [3.]]),
             "bboxes": torch.tensor([[.5, .5, .8, .8], [.5, .5, .8, .8]]),
             "masks": torch.ones(2, 8, 8), "validity_masks": validity}
    return model, predictions, batch


class PositiveLossTests(unittest.TestCase):
    def test_soft_targets_match_formula_and_gradient(self):
        logits = torch.tensor([[-4., 2., -.7, 1.4], [0., -2., 3., -.2]], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([[0., .3, .6, 1.], [1., 0., 0., .25]], dtype=torch.float64)
        criterion = PositiveOnlyBCE().double()
        criterion.enabled = True
        loss = criterion(logits, target)
        p = criterion.positive_weights
        expected = (1-target)*F.softplus(logits) + p*target*F.softplus(-logits)
        torch.testing.assert_close(loss, expected, rtol=1e-14, atol=1e-14)
        loss.sum().backward()
        gradient = ((1-target)+p*target)*logits.detach().sigmoid() - p*target
        torch.testing.assert_close(logits.grad, gradient, rtol=1e-14, atol=1e-14)

    def test_positive_severe_doubles_negative_and_nonsevere_unchanged(self):
        x = torch.tensor([[1., -1., .5, -.5], [1., -1., .5, -.5]])
        y = torch.tensor([[1., 1., 1., 1.], [0., 0., 0., 0.]])
        ordinary = F.binary_cross_entropy_with_logits(x, y, reduction="none")
        loss = PositiveOnlyBCE()
        loss.enabled = True
        weighted = loss(x, y)
        self.assertTrue(torch.equal(weighted[0, 2:], 2*ordinary[0, 2:]))
        self.assertTrue(torch.equal(weighted[:, :2], ordinary[:, :2]))
        self.assertTrue(torch.equal(weighted[1], ordinary[1]))

    def test_disabled_and_unit_weights_match_native_bit_exactly(self):
        x, y = torch.tensor([[.4, -4., 6., 0.]]), torch.tensor([[.1, .6, 0., 1.]])
        ordinary = F.binary_cross_entropy_with_logits(x, y, reduction="none")
        for weights, enabled in [((1, 1, 2, 2), False), ((1, 1, 1, 1), True)]:
            criterion = PositiveOnlyBCE(weights)
            criterion.enabled = enabled
            self.assertTrue(torch.equal(criterion(x, y), ordinary))

    def test_bad_weights_shapes_and_double_weighting_fail(self):
        for weights in [(1, 2), (1, 1, 0, 2), (1, 1, float("nan"), 2)]:
            with self.assertRaises(ValueError):
                PositiveOnlyBCE(weights)
        with self.assertRaises(ValueError):
            PositiveOnlyBCE()(torch.zeros(2, 3), torch.zeros(2, 3))
        model, _, _ = fixture()
        model.class_weights = torch.ones(4)
        with self.assertRaisesRegex(ValueError, "symmetric"):
            SeverePositiveSegmentationLoss(model)

    def test_full_criterion_only_changes_classification_at_fixed_predictions(self):
        model, pred, batch = fixture()
        ordinary = MaskedV8SegmentationLoss(model)
        weighted = SeverePositiveSegmentationLoss(model)
        weighted.bce.enabled = True
        base, _ = ordinary(pred, batch)
        actual, _ = weighted(pred, batch)
        self.assertGreater(actual[2].item(), base[2].item())
        self.assertGreater(base[0].item(), 0)  # actual foreground assignment exercised
        self.assertGreater(base[1].item(), 0)
        self.assertTrue(torch.equal(actual[[0, 1, 3, 4]], base[[0, 1, 3, 4]]))
        actual.sum().backward()
        self.assertTrue(torch.equal(pred["proto"].grad[:, :, :, :2], torch.zeros(2, 2, 8, 2)))
        self.assertTrue(torch.any(pred["proto"].grad[:, :, :, 2:] != 0))
        self.assertFalse(hasattr(weighted, "_validity_masks"))

    def test_train_eval_dispatch_and_serialization_keep_validation_ordinary(self):
        stub, pred, batch = fixture()
        model = object.__new__(SeverePositiveSegmentationModel)
        torch.nn.Module.__init__(model)
        model.criterion = SeverePositiveSegmentationLoss(stub)
        ordinary, _ = MaskedV8SegmentationLoss(stub)(pred, batch)
        trained, _ = model.loss(batch, pred)
        self.assertGreater(trained[2].item(), ordinary[2].item())
        self.assertFalse(model.criterion.bce.enabled)
        for candidate in (model, copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
            candidate.eval()
            result, _ = candidate.loss(batch, pred)
            self.assertTrue(torch.equal(result, ordinary))
            candidate.train()
            self.assertGreater(candidate.loss(batch, pred)[0][2].item(), ordinary[2].item())
            self.assertFalse(candidate.criterion.bce.enabled)

    def test_exception_clears_weighting_and_missing_validity_is_rejected(self):
        stub, pred, batch = fixture()
        model = object.__new__(SeverePositiveSegmentationModel)
        torch.nn.Module.__init__(model)
        model.criterion = SeverePositiveSegmentationLoss(stub)
        del batch["validity_masks"]
        with self.assertRaises(KeyError):
            model.loss(batch, pred)
        self.assertFalse(model.criterion.bce.enabled)

    def test_background_only_batch_has_no_new_positive_penalty(self):
        stub, pred, batch = fixture()
        batch.update(batch_idx=torch.empty(0), cls=torch.empty(0, 1), bboxes=torch.empty(0, 4))
        ordinary = MaskedV8SegmentationLoss(stub)(pred, batch)[0]
        criterion = SeverePositiveSegmentationLoss(stub)
        criterion.bce.enabled = True
        self.assertTrue(torch.equal(criterion(pred, batch)[0], ordinary))

    def test_preparation_refuses_execution_and_method_drift(self):
        from uavdamage.experiments.yolo.prepare_yolov8_uav_severe_positive_seed17 import CONFIG, validate_config
        import json
        config = json.loads(CONFIG.read_text())
        validate_config(config)
        for key in ("scientific_training_authorized", "new_inference_authorized", "final_event_access_authorized"):
            changed = copy.deepcopy(config)
            changed["authorization"][key] = True
            with self.assertRaisesRegex(RuntimeError, "cannot authorize"):
                validate_config(changed)
        changed = copy.deepcopy(config)
        changed["treatment"]["positive_weights"] = [1, 1, 3, 3]
        with self.assertRaisesRegex(RuntimeError, "weights"):
            validate_config(changed)
        changed = copy.deepcopy(config)
        changed["training"]["epochs"] = 31
        with self.assertRaisesRegex(RuntimeError, "training"):
            validate_config(changed)

    def test_native_dataset_loader_and_model_dispatch(self):
        cls = SeverePositiveSegmentationTrainer
        self.assertIs(cls.get_dataloader, ValiditySegmentationTrainer.get_dataloader)
        self.assertIs(cls.build_dataset, ValiditySegmentationTrainer.build_dataset)
        self.assertIsNone(cls.augmentation_profile)
        trainer = object.__new__(cls)
        trainer.data = {"nc": 4, "channels": 3, "names": ["no damage", "minor damage", "major damage", "destroyed"]}
        with (
            patch(
                "uavdamage.experiments.yolo.yolov8_uav_severe_positive_loss.SeverePositiveSegmentationModel"
            ) as factory,
            patch.object(cls, "set_model_names_for_load", side_effect=lambda m: m),
        ):
            self.assertIs(trainer.get_model("fixture", "weights", False), factory.return_value)
            factory.return_value.load.assert_called_once_with("weights")
        trainer.data["names"].reverse()
        with self.assertRaises(ValueError):
            trainer.get_model()

    def test_visual_selection_retains_anchors_and_is_order_independent(self):
        rows = [{"sample_id": str(i), "fold_id": "fold", "true_class_id": 2,
                 "state": state} for i, state in enumerate(["severe", "underclassified", "underclassified", "missed"])]
        anchors = [{"sample_id": "0"}]
        selected = select_rows(rows, anchors)
        self.assertEqual([r["sample_id"] for r in selected], ["0", "1", "3"])
        self.assertEqual(selected, select_rows(list(reversed(rows)), anchors))


if __name__ == "__main__":
    unittest.main()
