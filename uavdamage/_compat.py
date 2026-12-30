"""Keep older command paths working while the implementation lives in uavdamage."""
from importlib import import_module
import runpy
import sys


def forward(name: str, target: str) -> None:
    """Run a legacy command or reuse the canonical Python module object."""
    if name == "__main__":
        runpy.run_module(target, run_name="__main__", alter_sys=True)
    else:
        sys.modules[name] = import_module(target)
