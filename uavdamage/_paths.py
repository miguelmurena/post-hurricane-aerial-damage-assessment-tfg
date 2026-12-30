"""Resolve repository resources independently of the depth of a subpackage."""
from pathlib import Path

# Editable installations and the standalone transfer keep code beside configs.
# A wheel installation reads experiment resources from the working directory.
_source = Path(__file__).resolve().parents[1]
ROOT = _source if (_source / "configs").is_dir() else Path.cwd()
