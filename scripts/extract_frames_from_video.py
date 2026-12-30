#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.data.extract_frames_from_video."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.data.extract_frames_from_video")
