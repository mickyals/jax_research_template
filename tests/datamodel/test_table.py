"""Describe item identity independently of the observed rows."""

from dataclasses import replace

import pytest

from jrt.datamodel import Attribute, Grid, Table


def test_dimensions_are_local_and_resolve_by_name_in_each_attributes_order():
    grid = Grid.uniform(axes=(("row", 2), ("column", 3)), origin=(0, 0), step=(1, 1),
                        frame="sensor", unit="px")
    dimensions = dict(grid.axes)
    image = Attribute("quantitative", meaning="Intensity", axes=("row", "column"))
    quality = Attribute("ordinal", meaning="Quality", axes=("column", "row"),
                        levels=("low", "high"))
    table = Table("Frame", {"image": image, "quality": quality}, dimensions=dimensions)
    dimensions.clear()
    assert table.attribute_shape("image") == grid.shape
    assert table.attribute_shape("quality") == (3, 2)
    with pytest.raises(TypeError):
        table.dimensions["row"] = 4
    square = replace(table, dimensions={"column": 2, "row": 2})
    assert square.attribute_shape("image") == square.attribute_shape("quality") == (2, 2)
    assert image != replace(image, axes=quality.axes)
    with pytest.raises(ValueError, match="image.*column"):
        replace(square, dimensions={"row": 2, "other": 2})
    assert table.attribute_shape("image") == (2, 3)


@pytest.mark.parametrize("dimensions, message", [
    ({"x": True}, "integer"), ({"x": 2.0}, "integer"), ({"x": 0}, "positive"),
    ({" ": 1}, "blank"), (None, "mapping"),
])
def test_dimensions_need_names_and_lengths_even_if_unused(dimensions, message):
    with pytest.raises((TypeError, ValueError), match=message):
        Table("Frame", {"id": Attribute("categorical", meaning="ID")}, dimensions=dimensions)


def test_a_single_component_array_cannot_supply_a_scalar_key():
    mark = Attribute("categorical", meaning="Mark", axes=("slot",))
    table = Table("Frame", {"mark": mark}, dimensions={"slot": 1})
    with pytest.raises(ValueError, match="mark.*scalar"):
        replace(table, key=("mark",))


def test_implicit_index_does_not_reserve_a_column_name():
    identifier = Attribute("categorical", meaning="Person ID")
    people = Table(item="One person", attributes={"index": identifier})
    assert people.key == "index"
    assert people.key_names == ()
    assert people.values == ("index",)
    assert people.time_keys == ()
    explicit = replace(people, key=("index",))
    assert explicit.key_names == ("index",)
    assert explicit.values == ()


def test_table_owns_names_and_derives_roles_in_order():
    station = Attribute("categorical", meaning="Station identifier")
    hour = Attribute("quantitative", meaning="Elapsed time", temporal=True)
    attributes = {"hour": hour, "a": station, "station": station, "b": hour}
    key = ["station", "hour"]
    table = Table(item="Reading", attributes=attributes, key=key)
    attributes.clear()
    key.reverse()
    assert table.key == ("station", "hour")
    assert table.time_keys == ("hour",)
    assert table.values == ("a", "b")
    assert table.attributes["station"] is station
    assert replace(table, key=("station",)).time_keys == ()
    with pytest.raises(TypeError):
        table.attributes["other"] = hour
    with pytest.raises(ValueError, match="station"):
        replace(table, attributes={"hour": hour})
    assert "station" in table.attributes


@pytest.mark.parametrize("key, message", [
    (("unknown",), "unknown"), (["name", "name"], "duplicate"),
    ("name", "tuple"), ((), "empty"), ([1], "text"),
])
def test_an_explicit_key_names_distinct_attributes(key, message):
    with pytest.raises((TypeError, ValueError), match=message):
        Table(item="Person", attributes={"name": Attribute("categorical", meaning="Name")}, key=key)


@pytest.mark.parametrize("attributes, message", [
    ({}, "empty"), ({"": Attribute("ordinal", meaning="Rank", levels=[1])}, "blank"),
    ({"id": "categorical"}, "id"),
])
def test_invalid_attributes(attributes, message):
    with pytest.raises((TypeError, ValueError), match=message):
        Table(item="Person", attributes=attributes)
