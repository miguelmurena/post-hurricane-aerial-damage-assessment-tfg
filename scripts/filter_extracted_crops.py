#!/usr/bin/env python3
"""Compatibility entry point for uavdamage.validity.filter_extracted_crops."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.validity.filter_extracted_crops")
