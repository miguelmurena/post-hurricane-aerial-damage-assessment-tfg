"""Allow the historical python scripts/file.py syntax from a checkout."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavdamage._compat import forward

__all__ = ["forward"]
