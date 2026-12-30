import subprocess
import sys
import unittest
from pathlib import Path
from textwrap import dedent


class PackageImportTests(unittest.TestCase):
    def test_imports_work_with_an_unrelated_scripts_package(self):
        code = dedent("""
            import sys
            from types import ModuleType

            unrelated_scripts = ModuleType("scripts")
            unrelated_scripts.__path__ = []
            sys.modules["scripts"] = unrelated_scripts

            from uavdamage.data import build_yolov8_uav_master_manifest
            from uavdamage.validity import uav_alpha_validity

            assert sys.modules["scripts"] is unrelated_scripts
            assert build_yolov8_uav_master_manifest.should_reject_crop is uav_alpha_validity.should_reject_crop
        """)
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

    def test_old_imports_share_the_same_module(self):
        from scripts import uav_alpha_validity as checkout
        from uavdamage import uav_alpha_validity as previous
        from uavdamage.validity import uav_alpha_validity
        from scripts import orthomosaic_pilot as legacy_pilot
        from uavdamage.experiments.yolo.orthomosaic import orthomosaic_pilot

        self.assertIs(checkout, uav_alpha_validity)
        self.assertIs(previous, uav_alpha_validity)
        self.assertIs(legacy_pilot, orthomosaic_pilot)

    def test_direct_and_module_commands_have_the_same_options(self):
        root = Path(__file__).resolve().parents[1]
        commands = [
            ["scripts/build_uav_cross_event_folds.py"],
            ["-m", "scripts.build_uav_cross_event_folds"],
            ["-m", "uavdamage.build_uav_cross_event_folds"],
            ["-m", "uavdamage.data.build_uav_cross_event_folds"],
        ]
        help_text = []
        for command in commands:
            result = subprocess.run(
                [sys.executable, *command, "--help"],
                cwd=root, check=True, capture_output=True, text=True,
            )
            self.assertIn("--help", result.stdout)
            help_text.append(result.stdout)
        self.assertEqual(len(set(help_text)), 1)

    def test_all_compatibility_targets_resolve_without_loading_models(self):
        import ast

        root = Path(__file__).resolve().parents[1]
        for script in (root / "scripts").rglob("*.py"):
            if script.name in {"__init__.py", "_compat.py"}:
                continue
            with self.subTest(script=script):
                call = ast.parse(script.read_text()).body[-1].value
                target = call.args[1].value
                self.assertEqual(target.split(".")[0], "uavdamage")
                self.assertEqual(target.split(".")[-1], script.stem)
                self.assertTrue(root.joinpath(*target.split(".")).with_suffix(".py").is_file())

    def test_package_does_not_import_checkout_scripts(self):
        import ast

        root = Path(__file__).resolve().parents[1]
        for path in (root / "uavdamage").rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    names = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertNotEqual(name.split(".")[0], "scripts", path)
