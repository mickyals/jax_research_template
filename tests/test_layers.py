"""Check the import rules for JRT modules without executing their code."""

import shutil
import subprocess
import sys
from graphlib import TopologicalSorter
from pathlib import Path

import pytest

from .architecture import (
    ALLOWED_IMPORTS,
    LAYER,
    SRC_ROOT,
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
    assert expected == actual.keys()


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
    assert actual.keys() == expected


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

@pytest.mark.parametrize("child", ["__init__.py", "jobs/__init__.py"])
def test_module_cannot_mask_a_package_or_its_missing_initialiser(tmp_path, child):
    package = tmp_path / "jrt/run"
    package.mkdir(parents=True)
    package.with_suffix(".py").touch()
    (package / "settings.json").write_text("{}")
    assert read_graph(tmp_path) == {"jrt.run": {}}

    (package / child).parent.mkdir(exist_ok=True)
    (package / child).touch()
    with pytest.raises(ValueError) as error:
        read_graph(tmp_path)
    assert str(error.value) == f"Conflicting paths for jrt.run: jrt/run.py and jrt/run/{child}"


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
    assert graph["jrt.datamodel.table"].keys() == {"jrt.datamodel.attribute", "jrt.maths.stats"}
    assert graph["jrt.datamodel.dataset"].keys() == {"jrt.datamodel.table", "jrt.utils.hashing"}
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
    graph = {"model": {"spec": "a:1"}, "spec": {"units": "b:1"}, "units": {"model": "c:1"}}
    with pytest.raises(ValueError, match="model -> spec -> units -> model"):
        dependency_depths(graph)


@pytest.mark.parametrize(
    "source, target",
    [
        ("jrt.utils.registry", "jrt.utils.schema"),  # Protected leaf, even within utils.
        ("jrt.utils.schema", "jrt.utils.registry"),
        ("jrt.datamodel.attribute", "jrt.datamodel.table"),
        ("jrt.utils.hashing", "jrt.utils.schema"),
        ("jrt.data.pipeline", "jrt.plotting.frame"),
        ("jrt.ml.model", "jrt.datamodel.table"),
        ("jrt.ml.evaluation.metrics", "jrt.datamodel.table"),  # Former exception.
        ("jrt.utils.helper", "jrt.maths.stats"),     # Reversed foundation dependency.
        ("jrt.maths.stats", "jrt.datamodel.table"),  # Same layer, wrong direction.
        ("jrt.datamodel.table", "jrt.ml.model"),     # Upward dependency.
        ("jrt.ml.model", "jrt.data.pipeline"),      # Separate application packages.
        ("jrt.data.pipeline", "jrt.ml.model"),
    ],
)
def test_an_acyclic_import_can_still_cross_a_boundary(source, target):
    graph = {source: {target: "example.py:1"}, target: {}}
    assert boundary_violations(graph) == [f"example.py:1: {source} -> {target} (forbidden import)"]


# ---------------------------------------------------------------------------
# Cross-package permissions and test selection
# ---------------------------------------------------------------------------

def test_package_permissions_form_an_acyclic_order():
    """Phase 3 counts directed permissions, including those of external projects."""
    assert ALLOWED_IMPORTS.keys() == LAYER.keys()
    policy = {**ALLOWED_IMPORTS, "experiments": set(LAYER)}
    assert set(TopologicalSorter(policy).static_order()) == policy.keys()
    assert sum(map(len, policy.values())) == 53


def test_evaluation_can_import_the_data_model():
    graph = {
        "jrt.evaluation.metrics": {"jrt.datamodel.table": "metrics.py:1"},
        "jrt.datamodel.table": {},
    }
    assert boundary_violations(graph) == []


def test_relative_type_checking_import_in_an_initialiser(tmp_path):
    package = tmp_path / "jrt/run"
    package.mkdir(parents=True)
    (package.parent / "ml.py").touch()
    (package / "__init__.py").write_text(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from .. import ml as model\n"
    )
    assert boundary_violations(read_graph(tmp_path)) == [
        "jrt/run/__init__.py:3: jrt.run -> jrt.ml (forbidden import)"
    ]


def test_missing_target_is_distinct_from_a_forbidden_import(tmp_path):
    source = tmp_path / "jrt/run/host.py"
    source.parent.mkdir(parents=True)
    source.write_text("import jrt.utils.missing\n")
    assert boundary_violations(read_graph(tmp_path)) == [
        "jrt/run/host.py:1: jrt.run.host -> jrt.utils.missing (missing module)"
    ]


def test_library_cannot_depend_on_local_experiments(tmp_path):
    source = tmp_path / "jrt" / "utils" / "helper.py"
    source.parent.mkdir(parents=True)
    source.write_text("def train():\n    from experiments.weather import loss\n")
    assert boundary_violations(read_graph(tmp_path)) == [
        "jrt/utils/helper.py:2: jrt.utils.helper -> experiments.weather (experiment code)"
    ]


def test_layer_selection_skips_other_layers_before_import(tmp_path):
    """Exercise real pytest discovery without adding a real higher-layer dependency."""
    tests = tmp_path / "tests"
    tests.mkdir()
    for name in ("__init__.py", "conftest.py", "architecture.py"):
        shutil.copy(Path(__file__).with_name(name), tests)
    for package in ("utils", "plotting", "acceptance"):
        (tests / package).mkdir()
    (tests / "utils/test_ok.py").write_text("def test_ok(): pass\n")
    (tests / "plotting/test_plot.py").write_text("raise AssertionError('Imported plotting')\n")
    (tests / "acceptance/test_arc_01.py").write_text("def test_arc(): pass\n")
    (tests / "acceptance/test_other.py").write_text("raise AssertionError('Imported other case')\n")
    command = [sys.executable, "-B", "-m", "pytest", "-q", "--layer", "0"]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout

    # Explicit paths bypass pytest's normal ignore hook.
    (tmp_path / "test_extra.py").write_text("def test_extra(): pass\n")
    result = subprocess.run(
        [*command, "tests/utils", "test_extra.py"], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "outside JRT Layer 0" in result.stderr


def test_jrt_imports_respect_the_architecture():
    """Include every source module, even if it has no dedicated tests yet."""
    check_repository(read_graph(SRC_ROOT))
