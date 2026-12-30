#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.legacy_satellite.visualize_segmentation_predictions."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.legacy_satellite.visualize_segmentation_predictions")
