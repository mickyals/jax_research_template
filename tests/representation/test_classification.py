"""Typed labels, declared coverage and immutable mappings."""

import pytest

from jrt.datamodel import Attribute
from jrt.representation import ClassIndex


def test_class_coverage_cannot_change_positions_or_drop_absent_classes():
    attribute = Attribute("categorical", meaning="State", levels=("rare", "other", "common"))
    order = ["common", "rare", "other"]
    mapping = ClassIndex(attribute, labels=order)
    order.reverse()
    assert mapping.labels == ("common", "rare", "other")
    assert tuple(map(mapping.encode, attribute.levels)) == (1, 2, 0)
    assert tuple(map(mapping.decode, range(3))) == mapping.labels
    counts = mapping.coverage(iter(["other", "common", "common"]))
    assert list(counts.items()) == [("rare", 0), ("other", 1), ("common", 2)]
    assert mapping.distribution([0, 1, 0]).winners() == ("rare",)
    with pytest.raises(ValueError, match="Invalid label"):
        mapping.coverage(["other", "missing"])
    assert mapping.encode("rare") == 1


def test_only_a_permutation_of_explicit_categorical_levels_is_accepted():
    for attr in (Attribute("categorical", meaning="Unknown"),
                 Attribute("categorical", meaning="Per-pixel flag", levels=(0, 1), axes=("x",)),
                 Attribute("ordinal", meaning="Size", levels=("S", "M"))):
        with pytest.raises(ValueError, match="categorical.*explicit"):
            ClassIndex(attr)
    attr = Attribute("categorical", meaning="Flag", levels=(0, 1))
    for labels, message in [([0], "2 class outputs"), ([0, 0], "Duplicate"),
                            ([0, True], "Invalid label"), ([1., 0], "Invalid label")]:
        with pytest.raises(ValueError, match=message):
            ClassIndex(attr, labels)
    index = ClassIndex(attr)
    for i in (-1, 2, True, 1.0):
        with pytest.raises(ValueError, match="index"):
            index.decode(i)
    with pytest.raises(ValueError, match="Invalid label"):
        index.encode(True)


def test_distribution_owns_one_finite_vector_and_rejects_implicit_computation():
    class Lazy:
        def __dask_graph__(self):
            pytest.fail("Accessed the task graph")

        def __len__(self):
            pytest.fail("Accessed the lazy collection")

    index = ClassIndex(Attribute("categorical", meaning="State", levels=("one", "two")))
    with pytest.raises(TypeError, match="materialised"):
        index.distribution(Lazy())
    with pytest.raises(TypeError, match="materialised"):
        index.coverage(Lazy())
    for unordered in ({1: 30., 2: 4.}, {1, 2}):
        with pytest.raises(TypeError, match="ordered"):
            index.distribution(unordered)
    with pytest.raises(ValueError, match="2 class outputs"):
        index.distribution([1])
    for logits in ([0, float("nan")], [float("inf"), 1], [True, 0], [[1], [2]]):
        with pytest.raises(ValueError, match="finite"):
            index.distribution(logits)
    logits = [0, 0]
    answer = index.distribution(logits)
    logits[0] = 10
    assert answer.probabilities == {"one": .5, "two": .5}
    with pytest.raises(TypeError):
        answer.probabilities["one"] = 0
    assert answer.winners(tol=10**400) == ("one", "two")
    for value in (-1, True, float("inf"), float("nan"), None):
        with pytest.raises(ValueError, match="tolerance"):
            answer.winners(tol=value)
