"""Smoke tests verifying the src-layout package skeleton."""

import importlib
from pathlib import Path

import pytest


SUBPACKAGES = (
    "ultimate_project",
    "ultimate_project.optics",
    "ultimate_project.data",
    "ultimate_project.models",
    "ultimate_project.training",
    "ultimate_project.evaluation",
    "ultimate_project.visualization",
)


@pytest.mark.parametrize("module_name", SUBPACKAGES)
def test_subpackage_imports_from_src(module_name: str) -> None:
    """Each skeleton subpackage imports from src/ultimate_project."""
    mod = importlib.import_module(module_name)
    mod_file = Path(mod.__file__).resolve()
    assert "src" in mod_file.parts
