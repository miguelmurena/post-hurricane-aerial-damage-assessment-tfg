#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.data.inspect_geotiff_metadata."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.data.inspect_geotiff_metadata")
