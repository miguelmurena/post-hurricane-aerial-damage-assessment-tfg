#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.reporting.analyze_crasar_building_views."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.reporting.analyze_crasar_building_views")
