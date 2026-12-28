"""Check the import rules for JRT modules without executing their code."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from .architecture import (
    boundary_violations,
    check_repository,
    dependency_depths,
    extract_imports,
    package_from_path,
    read_graph,
)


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
    from jrt.datamodel import Dataset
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
from ..datamodel import Dataset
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
# Dependency graph and architectural boundaries
# ---------------------------------------------------------------------------

def test_foundations_can_have_different_depths_in_one_layer(tmp_path):
    """Discover modules, follow relative imports and distinguish imported symbols."""
    root = tmp_path / "src"
    sources = {
        "utils/hashing.py": "import hashlib, jrt_extra",
        "maths/stats.py": "from ..utils import hashing as h",
        "datamodel/__init__.py": "from .dataset import Dataset",
        "datamodel/attribute.py": "import fractions",
        "datamodel/table.py": "from . import attribute\nfrom jrt.maths.stats import mean",
        "datamodel/dataset.py": "from .table import Table\nfrom jrt.utils import hashing",
    }
    for relative, source in sources.items():
        path = root / "jrt" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")

    graph = read_graph(root)
    assert graph["jrt.datamodel.table"] == {"jrt.datamodel.attribute", "jrt.maths.stats"}
    assert graph["jrt.datamodel.dataset"] == {"jrt.datamodel.table", "jrt.utils.hashing"}
    assert not boundary_violations(graph)
    assert dependency_depths(graph) == {
        "jrt.utils.hashing": 0,
        "jrt.datamodel.attribute": 0,
        "jrt.maths.stats": 1,
        "jrt.datamodel.table": 2,
        "jrt.datamodel.dataset": 3,
        "jrt.datamodel": 4,
    }


def test_cycle_reports_the_imports_in_reading_order():
    """Each module imports the next one, including the edge back to the start."""
    graph = {"model": {"spec"}, "spec": {"units"}, "units": {"model"}}
    with pytest.raises(ValueError, match="model -> spec -> units -> model"):
        dependency_depths(graph)


@pytest.mark.parametrize(
    "source, target",
    [
        ("jrt.utils.registry", "jrt.utils.schema"),  # Protected leaf, even within utils.
        ("jrt.datamodel.attribute", "jrt.datamodel.table"),
        ("jrt.utils.hashing", "jrt.utils.schema"),
        ("jrt.data.pipeline", "jrt.plotting.frame"),
        ("jrt.ml.model", "jrt.datamodel.table"),     # Only evaluation sees tables.
        ("jrt.utils.helper", "jrt.maths.stats"),     # Reversed foundation dependency.
        ("jrt.maths.stats", "jrt.datamodel.table"),  # Same layer, wrong direction.
        ("jrt.datamodel.table", "jrt.ml.model"),     # Upward dependency.
        ("jrt.ml.model", "jrt.data.pipeline"),      # Separate application packages.
        ("jrt.data.pipeline", "jrt.ml.model"),
    ],
)
def test_an_acyclic_import_can_still_cross_a_boundary(source, target):
    graph = {source: {target}, target: set()}
    assert boundary_violations(graph) == [f"{source} -> {target}"]


# ---------------------------------------------------------------------------
# Cross-package permissions and test selection
# ---------------------------------------------------------------------------

def test_evaluation_can_import_the_data_model():
    graph = {"jrt.ml.evaluation.metrics": {"jrt.datamodel.table"}, "jrt.datamodel.table": set()}
    assert boundary_violations(graph) == []


def test_library_cannot_depend_on_local_experiments(tmp_path):
    source = tmp_path / "jrt" / "utils" / "helper.py"
    source.parent.mkdir(parents=True)
    source.write_text("def train():\n    from experiments.weather import loss\n")
    assert boundary_violations(read_graph(tmp_path)) == [
        "jrt.utils.helper -> experiments.weather (experiment code)"
    ]


def test_layer_selection_skips_other_layers_before_import(tmp_path):
    """Exercise real pytest discovery without adding a real higher-layer dependency."""
    tests = tmp_path / "tests"
    tests.mkdir()
    for name in ("__init__.py", "conftest.py", "architecture.py"):
        shutil.copy(Path(__file__).with_name(name), tests)
    for package in ("utils", "plotting"):
        (tests / package).mkdir()
    (tests / "utils/test_ok.py").write_text("def test_ok(): pass\n")
    (tests / "plotting/test_plot.py").write_text("raise AssertionError('Imported plotting')\n")
    command = [sys.executable, "-B", "-m", "pytest", "-q", "--layer", "0"]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr

    # Explicit paths bypass pytest's normal ignore hook.
    (tmp_path / "test_extra.py").write_text("def test_extra(): pass\n")
    result = subprocess.run(
        [*command, "tests/utils", "test_extra.py"], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "outside JRT Layer 0" in result.stderr


def test_jrt_imports_respect_the_architecture():
    """Include every source module, even if it has no dedicated tests yet."""
    check_repository()
