import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

from uavdamage.validity.validate_yolov8_uav_final_event_seal import (
    DEFAULT_SEAL,
    FinalEventSealError,
    audit_manifest,
    load_seal,
)


class Yolov8UavFinalEventSealTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seal, cls.rules = load_seal(DEFAULT_SEAL)

    def write_manifest(self, directory: Path, rows: list[dict[str, str]]) -> Path:
        path = directory / "manifest.csv"
        fieldnames = sorted({field for row in rows for field in row})
        with path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_active_seal_passes(self):
        self.assertEqual(self.rules.canonical_event_name, "Hurricane Laura")
        self.assertEqual(self.seal["pre_phase_13_access"]["imagery_reads"], 0)
        self.assertEqual(
            self.seal["pre_phase_13_access"][
                "catalogue_documentation_example_exposures"
            ],
            1,
        )

    def test_safe_development_manifest_passes(self):
        with tempfile.TemporaryDirectory() as raw_directory:
            path = self.write_manifest(
                Path(raw_directory),
                [{"event": "Hurricane Ian", "orthomosaic": "1001-example.geo.tif"}],
            )
            audit = audit_manifest(path, self.rules)
        self.assertEqual(audit["status"], "PASS")
        self.assertEqual(audit["sealed_references"], 0)

    def test_event_alias_is_rejected_case_insensitively(self):
        with tempfile.TemporaryDirectory() as raw_directory:
            path = self.write_manifest(
                Path(raw_directory),
                [{"event": "  HURRICANE   LAURA  ", "orthomosaic": "unknown.tif"}],
            )
            with self.assertRaisesRegex(FinalEventSealError, "sealed final-event"):
                audit_manifest(path, self.rules)

    def test_source_identifier_is_rejected_without_event_column(self):
        with tempfile.TemporaryDirectory() as raw_directory:
            path = self.write_manifest(
                Path(raw_directory),
                [{"imagery_path": "/sealed/0827-A-01.geo.tif", "role": "train"}],
            )
            with self.assertRaisesRegex(FinalEventSealError, "sealed final-event"):
                audit_manifest(path, self.rules)

    def test_event_alias_is_rejected_inside_composite_stratum(self):
        with tempfile.TemporaryDirectory() as raw_directory:
            path = self.write_manifest(
                Path(raw_directory),
                [{"stratum": "Hurricane Laura||major damage", "role": "train"}],
            )
            with self.assertRaisesRegex(FinalEventSealError, "sealed final-event"):
                audit_manifest(path, self.rules)

    def test_nonzero_candidate_data_read_fails_closed(self):
        changed = copy.deepcopy(self.seal)
        changed["pre_phase_13_access"]["annotation_reads"] = 1
        with tempfile.TemporaryDirectory() as raw_directory:
            path = Path(raw_directory) / "seal.json"
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(FinalEventSealError, "annotation_reads"):
                load_seal(path)


if __name__ == "__main__":
    unittest.main()
