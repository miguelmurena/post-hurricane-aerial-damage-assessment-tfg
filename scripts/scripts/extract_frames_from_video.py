#!/usr/bin/env python3
"""Retain the earliest nested path for the video frame extractor."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from uavdamage._compat import forward

forward(__name__, "uavdamage.data.extract_frames_from_video")
