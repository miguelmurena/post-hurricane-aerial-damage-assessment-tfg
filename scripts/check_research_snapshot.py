#!/usr/bin/env python3
"""Run the data-free research checks in separate Python processes."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    'test_yolov8_uav_protocol.py',
    'test_yolov8_uav_split.py',
    'test_yolov8_uav_final_event_seal.py',
    'test_uav_cross_event_folds.py',
    'test_yolov8_uav_matched_workload.py',
)


def main():
    failed = []
    for name in MODULES:
        print(f'\nChecking {name}', flush=True)
        result = subprocess.run(
            [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-p', name, '-v'],
            cwd=ROOT,
            check=False,
        )
        if result.returncode:
            failed.append(name)
    if failed:
        print('\nFailed modules: ' + ', '.join(failed), file=sys.stderr)
        return 1
    print('\nAll five data-free test modules passed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
