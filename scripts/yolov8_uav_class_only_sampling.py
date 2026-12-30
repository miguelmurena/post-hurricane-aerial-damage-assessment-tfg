#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.experiments.yolo.yolov8_uav_class_only_sampling."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.experiments.yolo.yolov8_uav_class_only_sampling")
