"""Compatibility for old checkout-only imports and module commands."""
from pathlib import Path

# Only direct-file entry points need to live beside the shell launchers.
__path__.append(str(Path(__file__).with_name("_aliases")))
