import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p02_autocontrast import (
    FrozenP02AutocontrastTransform,
    PROTOCOL_VERSION,
    VARIANT_ID,
    apply_autocontrast_luts,
    pillow_rgb_autocontrast_luts,
    validate_profile,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_phase11_p02_autocontrast.json"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
AUDIT = ROOT / "reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/no_training_audit.json"
LOADER_AUDIT = ROOT / "reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/loader_integration_audit.json"
TIMING_AUDIT = ROOT / "reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/timing_epoch.json"
SCIENTIFIC_SUMMARY = ROOT / "reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/summary.json"
SCIENTIFIC_COMPARISON = ROOT / "reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/comparison_to_b00_seed17.json"


class P02AutocontrastTests(unittest.TestCase):
    def test_luts_match_pillow_901_cutoff_zero(self):
        image = np.asarray(
            [
                [[0, 10, 20], [25, 50, 75], [100, 130, 160]],
                [[200, 210, 220], [240, 245, 250], [255, 254, 253]],
            ],
            dtype=np.uint8,
        )
        valid = np.ones(image.shape[:2], dtype=bool)
        luts = pillow_rgb_autocontrast_luts(image)
        actual = apply_autocontrast_luts(image, valid, luts)
        expected = np.asarray(
            ImageOps.autocontrast(
                Image.fromarray(image, mode="RGB"),
                cutoff=0,
                ignore=None,
                preserve_tone=False,
            ),
            dtype=np.uint8,
        )
        self.assertTrue(np.array_equal(actual, expected))

    def test_invalid_pixels_are_restored_to_black(self):
        image = np.asarray(
            [[[0, 0, 0], [40, 50, 60]], [[70, 80, 90], [100, 110, 120]]],
            dtype=np.uint8,
        )
        valid = np.asarray([[False, True], [True, True]])
        result = apply_autocontrast_luts(
            image, valid, pillow_rgb_autocontrast_luts(image)
        )
        self.assertEqual(result[0, 0].tolist(), [0, 0, 0])

    def test_loader_transform_reverses_rgb_luts_for_bgr_input(self):
        sample_id = "a" * 64
        luts = np.stack([np.arange(256, dtype=np.uint8)] * 3)
        luts[0] = np.clip(luts[0].astype(np.int16) + 1, 0, 255).astype(np.uint8)
        luts[1] = np.clip(luts[1].astype(np.int16) + 2, 0, 255).astype(np.uint8)
        luts[2] = np.clip(luts[2].astype(np.int16) + 3, 0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            registry = Path(directory) / "registry.npz"
            np.savez_compressed(
                registry,
                protocol_version=np.asarray(PROTOCOL_VERSION),
                variant_id=np.asarray(VARIANT_ID),
                materialized_manifest_sha256=np.asarray("f" * 64),
                sample_ids=np.asarray([sample_id], dtype="U64"),
                luts=luts[np.newaxis, ...],
            )
            profile = json.loads(CONFIG.read_text(encoding="utf-8"))["profile"]
            profile["lut_registry"] = str(registry)
            profile["lut_registry_sha256"] = ""
            transform = FrozenP02AutocontrastTransform(profile)
            labels = {
                "im_file": f"/tmp/{sample_id}.png",
                "img": np.asarray([[[30, 20, 10], [99, 99, 99]]], dtype=np.uint8),
                "semantic_mask": np.asarray([[0, 255]], dtype=np.uint8),
            }
            result = transform.apply_image(labels)["img"]
        self.assertEqual(result[0, 0].tolist(), [33, 22, 11])
        self.assertEqual(result[0, 1].tolist(), [0, 0, 0])

    def test_config_and_individual_state_close_seed17_without_unlocking_more_work(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        state = json.loads(STATE.read_text(encoding="utf-8"))
        validate_profile(config["profile"])
        self.assertEqual(config["candidate_id"], VARIANT_ID)
        self.assertTrue(config["timing_epoch_authorized"])
        self.assertTrue(config["timing_epoch_completed"])
        self.assertTrue(config["timing_authorization_consumed"])
        self.assertFalse(config["scientific_training_authorized"])
        self.assertTrue(config["scientific_authorization_consumed"])
        self.assertTrue(config["candidate_metrics_may_be_viewed"])
        self.assertFalse(config["next_candidate_preparation_authorized"])
        self.assertEqual(state["current_candidate"]["logical_id"], VARIANT_ID)
        self.assertTrue(state["current_candidate"]["timing_epoch_authorized"])
        self.assertTrue(state["current_candidate"]["timing_epoch_completed"])
        self.assertTrue(state["current_candidate"]["timing_authorization_consumed"])
        self.assertFalse(state["current_candidate"]["scientific_training_authorized"])
        self.assertTrue(
            state["current_candidate"]["scientific_authorization_consumed"]
        )
        self.assertTrue(state["next_candidate_locked_until_current_closure"])
        self.assertTrue(state["next_candidate_locked_until_miguel_review"])
        self.assertEqual(
            state["current_candidate"]["scientific_decision"],
            "NEEDS FULL DATA — INCONCLUSIVE",
        )

    def test_scientific_result_is_complete_inconclusive_and_not_keep(self):
        summary = json.loads(SCIENTIFIC_SUMMARY.read_text(encoding="utf-8"))
        comparison = json.loads(SCIENTIFIC_COMPARISON.read_text(encoding="utf-8"))
        self.assertEqual(summary["training"]["epochs"], 30)
        self.assertTrue(all(summary["checks"].values()))
        self.assertEqual(comparison["decision"], "NEEDS FULL DATA — INCONCLUSIVE")
        self.assertFalse(comparison["keep_allowed"])
        self.assertEqual(comparison["source_macro_f1_deltas"].__len__(), 5)
        self.assertLess(comparison["candidate_minus_b00"]["major_recall"], -0.05)
        self.assertGreater(
            comparison["candidate_minus_b00"]["dangerous_false_negative_count"], 0
        )
        self.assertEqual(comparison["final_event"]["references"], 0)
        self.assertEqual(comparison["final_event"]["source_reads"], 0)

    def test_no_training_and_loader_audits_pass(self):
        audit = json.loads(AUDIT.read_text(encoding="utf-8"))
        loader = json.loads(LOADER_AUDIT.read_text(encoding="utf-8"))
        self.assertEqual(
            audit["status"],
            "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        )
        self.assertEqual(audit["scope"]["samples"], 3242)
        self.assertEqual(audit["alpha_geometry_and_leakage"]["labels_changed"], 0)
        self.assertEqual(audit["alpha_geometry_and_leakage"]["final_event_source_reads"], 0)
        self.assertFalse(audit["prohibited_actions_confirmed"]["model_loaded"])
        self.assertFalse(audit["prohibited_actions_confirmed"]["epoch_started"])
        self.assertEqual(loader["status"], "PASS")
        self.assertTrue(loader["checks"]["targets_bit_exact_to_b00"])
        self.assertFalse(loader["checks"]["model_loaded"])
        self.assertFalse(loader["checks"]["epoch_started"])

    def test_timing_epoch_passes_without_unlocking_scientific_training(self):
        timing = json.loads(TIMING_AUDIT.read_text(encoding="utf-8"))
        self.assertEqual(timing["status"], "PASS")
        self.assertEqual(timing["candidate_id"], VARIANT_ID)
        self.assertEqual(timing["complete_timing_epochs"], 1)
        self.assertTrue(timing["checks"]["same_full_population"])
        self.assertTrue(timing["checks"]["registered_p02_profile_used"])
        self.assertTrue(timing["checks"]["scientific_training_not_run"])
        self.assertTrue(timing["checks"]["next_candidate_not_prepared"])
        self.assertFalse(timing["metrics_used_for_scientific_selection"])
        self.assertTrue(timing["trainer_console_auto_emitted_metrics"])
        self.assertFalse(timing["metrics_extracted_to_timing_report"])
        self.assertFalse(timing["metrics_interpreted"])
        self.assertGreater(timing["projected_30_epoch_minutes"], 60.0)
        self.assertLessEqual(timing["projected_30_epoch_minutes"], 240.0)


if __name__ == "__main__":
    unittest.main()
