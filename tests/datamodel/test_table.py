"""Describe item identity independently of the observed rows."""

from dataclasses import replace

import pytest

from jrt.datamodel import Attribute, Table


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
