"""Check the extension contract for structural declarations."""

import pytest

from jrt.datamodel.structure import Structure


def test_structure_cannot_be_instantiated_directly():
    with pytest.raises(TypeError, match="validate"):
        Structure()


def test_subclass_without_validation_remains_abstract():
    class Incomplete(Structure):
        pass

    with pytest.raises(TypeError, match="validate"):
        Incomplete()
