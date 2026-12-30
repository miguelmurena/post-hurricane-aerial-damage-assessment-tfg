import unittest

from uavdamage.experiments.yolo.run_yolov8_uav_phase10_multiseed import (
    APPROVED_SEEDS,
    EXPERIMENTS,
    build_run_config,
    load_closure_config,
    parse_csv_choices,
    parse_seed_csv,
    validate_run,
)


class Yolov8UavPhase10MultiseedTests(unittest.TestCase):
    def test_closure_and_seed_set_are_explicitly_approved(self):
        screen = load_closure_config()
        self.assertFalse(screen["approved_screen"]["requires_review_before_expansion"])
        self.assertEqual(APPROVED_SEEDS, (29, 43))

    def test_builds_paired_seed_configs_without_changing_controls(self):
        screen = load_closure_config()
        for seed in APPROVED_SEEDS:
            for experiment in EXPERIMENTS:
                config = build_run_config(screen, experiment, seed)
                self.assertEqual(config["phase"], 10)
                self.assertEqual(config["training"]["seed"], seed)
                self.assertEqual(config["training"]["epochs"], 30)
                self.assertFalse(config["training"]["amp"])
                self.assertTrue(
                    all(
                        value == 0.0
                        for value in config["training"]["augmentation"].values()
                    )
                )
                expected_size = 160 if experiment == "resolution_160" else 96
                self.assertEqual(config["training"]["imgsz"], expected_size)
                self.assertIn(f"seed{seed}", config["run_id"])

    def test_all_paired_inputs_pass_fail_closed_checks(self):
        screen = load_closure_config()
        for seed in APPROVED_SEEDS:
            for experiment in EXPERIMENTS:
                _config, rows, audit, _environment = validate_run(
                    screen, experiment, seed
                )
                self.assertEqual(len(rows), 3242)
                self.assertEqual(audit["counts"], {"TRAIN": 2270, "VALIDATION": 972})
                self.assertTrue(audit["zero_augmentation"])
                self.assertEqual(audit["final_event_audit"]["sealed_references"], 0)
                self.assertEqual(audit["source_data_reads_from_final_event"], 0)

    def test_choice_parsers_reject_unapproved_work(self):
        self.assertEqual(parse_seed_csv("all"), APPROVED_SEEDS)
        self.assertEqual(parse_csv_choices("all", EXPERIMENTS, "experiment"), EXPERIMENTS)
        with self.assertRaisesRegex(RuntimeError, "Unapproved expansion seed"):
            parse_seed_csv("59")
        with self.assertRaisesRegex(RuntimeError, "Unapproved experiment"):
            parse_csv_choices("oracle", EXPERIMENTS, "experiment")


if __name__ == "__main__":
    unittest.main()
