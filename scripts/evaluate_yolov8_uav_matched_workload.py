#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.reporting.evaluate_yolov8_uav_matched_workload."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.reporting.evaluate_yolov8_uav_matched_workload")
