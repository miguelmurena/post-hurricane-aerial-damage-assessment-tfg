#!/usr/bin/env python3
"""Run the data-free research checks in separate Python processes."""
import subprocess
import sys

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT

logger = get_logger(__name__)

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
        logger.info(f'\nChecking {name}', extra={"flush": True})
        result = subprocess.run(
            [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-p', name, '-v'],
            cwd=ROOT,
            check=False,
        )
        if result.returncode:
            failed.append(name)
    if failed:
        logger.error('\nFailed modules: ' + ', '.join(failed), extra={"stderr": True})
        return 1
    logger.info('\nAll five data-free test modules passed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
