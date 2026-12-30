#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.reporting.export_geotiff_rgb_preview."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.reporting.export_geotiff_rgb_preview")
