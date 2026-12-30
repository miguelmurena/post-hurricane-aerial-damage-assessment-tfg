#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.reporting.summarize_crasar_hurricane_files."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.reporting.summarize_crasar_hurricane_files")
