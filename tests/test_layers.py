"""Check the import rules for jrt modules without executing their code."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Layer membership
# ---------------------------------------------------------------------------

# Locate src/ from this test file so pytest can run from any working directory.
SRC_ROOT = Path(__file__).resolve().parents[1] / "src"

# List each leaf relative to src/ so a deleted file still has a test.
LAYER_ZERO = {
    "jrt/utils/registry.py",
    "jrt/utils/schema.py",
}


# ---------------------------------------------------------------------------
# Helpers for reading imports
# ---------------------------------------------------------------------------

def package_from_path(path: Path, root: Path) -> str:
    """Return the dotted package containing a Python file under root."""
    return ".".join(path.parent.relative_to(root).parts)


def extract_imports(source: str, package: str | None = None) -> set[str]:
    """Collect import statements at any depth and resolve relative names."""
    tree = ast.parse(source)
    imports = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)

        elif isinstance(node, ast.ImportFrom):
            # In "from . import hashing", the AST stores the dot and no module.
            name = "." * node.level + (node.module or "")
            imports.add(resolve_name(name, package))

    return imports


# ---------------------------------------------------------------------------
# Layer 0 helpers
# ---------------------------------------------------------------------------

def layer_zero_violations(imports: set[str]) -> set[str]:
    """Return imports of jrt itself or any of its submodules."""
    return {name for name in imports if name.split(".")[0] == "jrt"}


def check_layer_zero_file(path: Path, root: Path) -> set[str]:
    """Check one source file using its location to resolve relative imports."""
    package = package_from_path(path, root)
    source = path.read_text(encoding="utf-8")
    imports = extract_imports(source, package)
    return layer_zero_violations(imports)


# ---------------------------------------------------------------------------
# Unit tests for import extraction and package names
# ---------------------------------------------------------------------------

# Keep original names for aliased imports and find imports inside functions.
# Comments and docstrings must never contribute imports.
def test_extract_imports():
    # Arrange
    source = """
import numpy as np
import pandas, scipy
from jrt.utils import registry

# import matplotlib

def example():
    '''import jrt.ml'''
    from jrt.datamodel import Model
"""

    expected = {
        "numpy",
        "pandas",
        "scipy",
        "jrt.utils",
        "jrt.datamodel",
    }

    # Act
    actual = extract_imports(source)

    # Assert
    assert expected == actual


# One dot starts in the current package. Two dots start in its parent.
def test_extract_relative_imports():
    # Arrange
    source = """
from .registry import Registry
from ..datamodel import Model
"""
    package = "jrt.utils"

    expected = {
        "jrt.utils.registry",
        "jrt.datamodel",
    }

    # Act
    actual = extract_imports(source, package)

    # Assert
    assert actual == expected


# The containing directory determines the package, including for __init__.py.
@pytest.mark.parametrize(
    "relative_path, expected",
    [
        ("jrt/utils/registry.py", "jrt.utils"),
        ("jrt/maths/linalg.py", "jrt.maths"),
        ("jrt/maths/sampling/domain.py", "jrt.maths.sampling"),
        ("jrt/__init__.py", "jrt"),
    ],
)
def test_package_from_path(relative_path, expected):
    # Arrange
    root = Path("src")
    path = root / relative_path

    # Act
    actual = package_from_path(path, root)

    # Assert
    assert actual == expected


# ---------------------------------------------------------------------------
# Layer 0 tests using sample code
# ---------------------------------------------------------------------------

# Reject jrt and its submodules while allowing unrelated names like jrt_extra.
def test_layer_zero_rejects_internal_imports():
    # Arrange
    source = """
import inspect
import jrt_extra
import jrt
from .hashing import fingerprint
from jrt.datamodel import Model
"""
    imports = extract_imports(source, package="jrt.utils")
    expected = {"jrt", "jrt.utils.hashing", "jrt.datamodel"}

    # Act
    actual = layer_zero_violations(imports)

    # Assert
    assert actual == expected


# Check both an allowed file and one that imports a sibling module.
@pytest.mark.parametrize(
    "source, expected",
    [
        ("import inspect\n", set()),
        ("import inspect\nfrom .hashing import fingerprint\n", {"jrt.utils.hashing"}),
    ],
)
def test_layer_zero_checks_python_file(tmp_path, source, expected):
    # Arrange
    root = tmp_path / "src"
    path = root / "jrt" / "utils" / "registry.py"
    path.parent.mkdir(parents=True)
    path.write_text(source, encoding="utf-8")

    # Act
    violations = check_layer_zero_file(path, root)

    # Assert
    assert violations == expected


# ---------------------------------------------------------------------------
# Repository checks for Layer 0
# ---------------------------------------------------------------------------

# Each declared file must exist and contain no imports from jrt.
@pytest.mark.parametrize("relative_path", sorted(LAYER_ZERO))
def test_layer_zero_module_has_no_internal_imports(relative_path):
    # Arrange
    path = SRC_ROOT / relative_path
    assert path.is_file(), f"Missing Layer 0 module: src/{relative_path}"

    # Act
    violations = check_layer_zero_file(path, SRC_ROOT)

    # Assert
    assert not violations, f"src/{relative_path} imports {sorted(violations)}"
