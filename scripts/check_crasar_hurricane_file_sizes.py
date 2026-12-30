#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.data.check_crasar_hurricane_file_sizes."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.data.check_crasar_hurricane_file_sizes")
