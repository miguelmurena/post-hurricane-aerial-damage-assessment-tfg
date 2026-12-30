#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.validity.validate_uav_development_manifest."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.validity.validate_uav_development_manifest")
