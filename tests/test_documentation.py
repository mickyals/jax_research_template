"""Keep the published Python examples in sync with the package."""

import doctest
import re
from pathlib import Path

import pytest
import yaml

from jrt.datamodel import availability, itemset, model, spec, structure
from jrt.utils import hashing, registry, schema


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "module",
    [availability, itemset, model, spec, structure, hashing, registry, schema],
    ids=["availability", "itemset", "model", "spec", "structure", "hashing", "registry", "schema"],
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
        "docs/guides/registry.md",
        "docs/guides/schema.md",
    ],
)
def test_documentation_page(page):
    """Start each page with a fresh namespace and keep state between its examples."""
    result = doctest.testfile(str(ROOT / page), module_relative=False, encoding="utf-8")
    assert result.attempted > 0
    assert result.failed == 0


def test_guide_variable_declarations():
    """Validate complete variable blocks independently of planned whole-model I/O."""
    guide = (ROOT / "docs/datamodel-guide.md").read_text(encoding="utf-8")
    examples = re.findall(r"^```yaml\n(.*?)^```", guide, flags=re.MULTILINE | re.DOTALL)
    checked = set()
    for block in examples:
        if "___" in block:  # The blank template deliberately supplies no values.
            continue
        document = yaml.safe_load(block)
        for name, fields in document.get("specs", {}).items():
            if document.get("name") == "user_months" and name in {"volume", "pnl"}:
                # A calendar month has no universal duration in seconds.
                assert fields["available"] == "month+1M"
                with pytest.raises(ValueError, match="Unsupported fixed duration unit 'M'"):
                    spec.Spec(**fields)
                continue
            declaration = spec.Spec(**fields)
            if document.get("name") == "field_svd_modes" and name in {
                "component", "speed", "explained_variance_ratio"
            }:
                # No training cutoff is given for these fitted results.
                assert declaration.available is None
            exported = declaration.to_dict()
            for key, value in fields.items():
                if key == "available":
                    value = str(availability.parse_available(value))
                assert exported[key] == value, (name, key)
            assert spec.Spec(**yaml.safe_load(yaml.safe_dump(exported))) == declaration
            checked.add(name)
    assert {"rain_rate", "t2m", "developed", "component"} <= checked
