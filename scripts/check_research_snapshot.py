#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.check_research_snapshot."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.check_research_snapshot")
