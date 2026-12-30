#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.data.select_best_building_crops."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.data.select_best_building_crops")
