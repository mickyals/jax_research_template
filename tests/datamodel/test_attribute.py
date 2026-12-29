"""Check what one attribute can say before it is used by a dataset."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime

import pytest

from jrt.datamodel import Attribute, Dataset, Table, rows


def test_one_component_is_distinct_from_a_scalar_without_adding_items():
    scalar = Attribute("quantitative", meaning="Reading")
    assert scalar == replace(scalar, axes=())
    axes = ["channel"]
    vector = replace(scalar, axes=axes)
    axes.clear()
    assert vector.axes == ("channel",)
    assert vector != scalar

    table = Table("Scan", {"x": scalar, "y": vector}, dimensions={"channel": 1}, cardinality=2)
    assert table.attribute_shape("x") == ()
    assert table.attribute_shape("y") == (1,)
    assert vector.check([3], dimensions=table.dimensions)
    with pytest.raises(ValueError, match="channel"):
        vector.check([3])
    with pytest.raises(TypeError, match="mapping"):
        vector.check([3], dimensions=["channel"])
    archive = Dataset("static", {"scans": table})
    records = [{"x": 3, "y": [3]}, {"x": 5, "y": [5]}]
    bound = archive.bind(scans=rows(records))
    bound.check()
    assert list(bound["scans"].items()) == [((0,), records[0]), ((1,), records[1])]
    for name, wrong in (("x", [3]), ("y", 3)):
        with pytest.raises(ValueError, match=f"scans.*row 0.*'{name}'"):
            archive.bind(scans=rows([{**records[0], name: wrong}, records[1]])).check()
    with pytest.raises(ValueError, match="y.*channel"):
        replace(table, dimensions={"band": 1})


def test_type_and_meaning_are_independent():
    station = Attribute("categorical", meaning="Station number")
    count = Attribute("quantitative", meaning="Number of instruments")
    assert station.check(7) is True
    assert count.check(7) is True
    assert station.ordering is None
    assert count.unit is None
    assert not count.temporal
    with pytest.raises(FrozenInstanceError):
        station.meaning = "Rank"


def test_ordinal_levels_are_owned_and_checked_without_sorting():
    levels = ["small", "medium", "large"]
    size = Attribute("ordinal", meaning="Shirt size", levels=levels)
    levels.clear()
    assert size.levels == ("small", "medium", "large")
    assert size.check("medium") is True
    with pytest.raises(ValueError, match="levels"):
        size.check("extra large")


def test_categorical_vocabulary_does_not_imply_rank_or_coerce_booleans():
    flag = Attribute("categorical", meaning="Flag", levels=[True, False])
    assert flag.ordering is None
    assert flag.check(False) is True
    with pytest.raises(ValueError, match="levels"):
        flag.check(1)
    assert flag != replace(flag, levels=[1, 0])


def test_diverging_order_can_have_a_named_or_numerical_centre():
    change = Attribute("quantitative", meaning="Change", ordering="diverging", centre=0)
    verdict = Attribute("ordinal", meaning="Verdict", ordering="diverging",
                        levels=["against", "neutral", "for"], centre="neutral")
    assert change.centre == 0
    assert verdict.centre == "neutral"
    with pytest.raises(ValueError, match="centre"):
        replace(verdict, centre="abstain")


def test_numerical_and_named_cycles():
    angle = Attribute("quantitative", meaning="Bearing", unit="degree",
                      ordering="cyclic", period=360)
    season = Attribute("ordinal", meaning="Season", ordering="cyclic",
                       levels=["spring", "summer", "autumn", "winter"])
    assert angle.period == 360
    assert season.period is None
    angle.check(-10)  # A period alone does not define an allowed interval.
    with pytest.raises(ValueError, match="period"):
        replace(angle, ordering="sequential")


def test_time_accepts_timestamps_or_elapsed_quantities():
    time = Attribute("quantitative", meaning="Observation time", temporal=True)
    assert time.check(0) is True
    assert time.check(datetime(2026, 12, 20)) is True
    with pytest.raises(ValueError, match="quantitative"):
        replace(time, temporal=False).check(datetime(2026, 12, 20))


@pytest.mark.parametrize("kind, fields, message", [
    ("quantitative", {"axes": "row"}, "axes"),
    ("quantitative", {"axes": ("row", "row")}, "duplicate"),
    ("quantitative", {"axes": (" ",)}, "blank"),
    ("cyclic", {}, "value_type"),
    ("categorical", {"ordering": "sequential"}, "ordering"),
    ("ordinal", {}, "levels"),
    ("ordinal", {"levels": [True, 1]}, "duplicate"),
    ("ordinal", {"levels": [[]]}, "levels"),
    ("quantitative", {"levels": [1]}, "levels"),
    ("quantitative", {"ordering": "ascending"}, "ordering"),
    ("quantitative", {"ordering": "diverging"}, "centre"),
    ("quantitative", {"centre": 0}, "centre"),
    ("quantitative", {"ordering": "cyclic"}, "period"),
    ("quantitative", {"ordering": "cyclic", "period": 0}, "period"),
    ("quantitative", {"ordering": "cyclic", "period": float("nan")}, "period"),
    ("ordinal", {"ordering": "cyclic", "levels": [1, 2], "period": 2}, "period"),
    ("quantitative", {"temporal": "yes"}, "temporal"),
    ("quantitative", {"unit": " "}, "unit"),
])
def test_invalid_declarations(kind, fields, message):
    with pytest.raises((ValueError, TypeError), match=message):
        Attribute(kind, meaning="Example", **fields)


@pytest.mark.parametrize("value", [None, True, float("inf"), "7"])
def test_quantities_need_real_finite_values(value):
    with pytest.raises(ValueError, match="quantitative"):
        Attribute("quantitative", meaning="Height").check(value)
