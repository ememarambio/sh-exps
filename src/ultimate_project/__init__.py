"""Single-frame Shack-Hartmann wavefront sensor reconstruction and evaluation."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "optics",
    "data",
    "models",
    "training",
    "evaluation",
    "visualization",
    "cli",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = importlib.import_module(f"ultimate_project.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
