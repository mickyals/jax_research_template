"""Keep the published Python examples in sync with the package."""

import doctest
from pathlib import Path

import pytest

from jrt.datamodel import access, attribute, dataset, network, spatial, table
from jrt.utils import hashing, registry, schema


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "module",
    [access, attribute, dataset, network, spatial, table, hashing, registry, schema],
    ids=lambda module: module.__name__.split(".")[-1],
)
def test_public_docstrings(module):
    """Run examples inside the module's public API documentation."""
    result = doctest.testmod(module)
    assert result.attempted > 0
    assert result.failed == 0


@pytest.mark.parametrize(
    "page",
    [
        "README.md",
        "docs/datamodel-guide.md",
        "docs/guides/datamodel.md",
        "docs/guides/registry.md",
        "docs/guides/schema.md",
    ],
)
def test_documentation_page(page):
    """Start each page with a fresh namespace and keep state between its examples."""
    result = doctest.testfile(str(ROOT / page), module_relative=False, encoding="utf-8")
    assert result.attempted > 0
    assert result.failed == 0
