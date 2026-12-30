#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.data.build_uav_cross_event_folds."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.data.build_uav_cross_event_folds")
