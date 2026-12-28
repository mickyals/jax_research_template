"""The one production evidence selector due in M02."""

import pytest

from jrt.problem import ObservedSamples, evidence_registry


def test_observed_samples_owns_input_order_and_rejects_repeated_fields():
    registry = evidence_registry()
    names = ["x", "y"]
    selected = registry.build("observed_samples", inputs=names)
    names.reverse()
    assert isinstance(selected, ObservedSamples)
    assert selected.inputs == ("x", "y")
    assert registry.build("observed_samples", inputs=names).inputs == ("y", "x")
    with pytest.raises(ValueError, match="distinct"):
        registry.build("observed_samples", inputs=["x", "x"])
