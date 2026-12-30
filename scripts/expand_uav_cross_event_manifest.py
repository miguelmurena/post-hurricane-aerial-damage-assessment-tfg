#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.data.expand_uav_cross_event_manifest."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.data.expand_uav_cross_event_manifest")
