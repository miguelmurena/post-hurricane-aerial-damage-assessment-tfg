#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.reporting.export_uav_missing_data_report."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.reporting.export_uav_missing_data_report")
