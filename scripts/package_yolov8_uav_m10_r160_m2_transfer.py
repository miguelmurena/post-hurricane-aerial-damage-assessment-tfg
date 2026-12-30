#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.experiments.yolo.package_yolov8_uav_m10_r160_m2_transfer."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.experiments.yolo.package_yolov8_uav_m10_r160_m2_transfer")
