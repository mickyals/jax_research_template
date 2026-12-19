"""Check how item sets describe the structure of a dataset."""

from dataclasses import FrozenInstanceError, replace

import pytest

from jrt.datamodel.itemset import ItemSet


def test_item_set_owns_its_key():
    key = ["station_id", "time"]
    item_set = ItemSet(key=key)

    assert key == ["station_id", "time"]
    key.clear()
    assert item_set.key == ("station_id", "time")
    with pytest.raises(FrozenInstanceError):
        item_set.key = ("time",)


@pytest.mark.parametrize("key", ["time", {"time"}])
def test_item_set_requires_a_list_or_tuple(key):
    with pytest.raises(TypeError, match="key"):
        ItemSet(key=key)


def test_item_set_rejects_an_empty_key():
    with pytest.raises(ValueError, match="key.*empty"):
        ItemSet(key=[])


def test_item_set_rejects_a_repeated_name_even_when_separated():
    key = ["time", "station_id", "time"]
    with pytest.raises(ValueError, match="key.*duplicate.*time"):
        ItemSet(key=key)
    assert key == ["time", "station_id", "time"]


@pytest.mark.parametrize("name", [42, 2.5, 1j, ["time"]])
def test_key_names_must_be_strings(name):
    with pytest.raises(TypeError, match="key.*string"):
        ItemSet(key=["station_id", name])


@pytest.mark.parametrize("name", ["", "  ", "___", "@#$"])
def test_key_names_need_an_alphanumeric_character(name):
    with pytest.raises(ValueError, match="key.*alphanumeric"):
        ItemSet(key=("station_id", name))


def test_key_preserves_spelling_and_order():
    names = ("Δ", "$pressure", "wind-speed", "temperature (K)", "2m_temperature", "7")
    assert ItemSet(key=names).key == names


def test_key_only_item_set_has_no_additional_variables():
    stations = ItemSet(key=["station_id"])
    assert stations.variables == ()
    assert stations.membership == {"station_id"}
    assert ItemSet(key=["station_id"], variables=[]) == stations


def test_item_set_stores_immutable_membership_from_both_fields():
    observations = ItemSet(key=["station_id", "time"], variables=["rain", "wind"])
    names = observations.membership

    assert isinstance(names, frozenset)
    assert names == {"station_id", "time", "rain", "wind"}
    assert observations.membership is names


def test_membership_cannot_be_supplied_independently():
    with pytest.raises(TypeError, match="membership"):
        ItemSet(key=["time"], membership=frozenset({"rain"}))


def test_item_set_owns_additional_variables_in_declaration_order():
    variables = ["rainfall", "evaporation"]
    observations = ItemSet(key=["station_id", "time"], variables=variables)

    assert variables == ["rainfall", "evaporation"]
    variables.clear()
    assert observations.variables == ("rainfall", "evaporation")
    with pytest.raises(FrozenInstanceError):
        observations.variables = ()


@pytest.mark.parametrize(
    "variables, error, message",
    [
        ("rain", TypeError, "list or tuple"),
        (["rain", 1], TypeError, "string"),
        (["rain", "___"], ValueError, "alphanumeric"),
        (["rain", "wind", "rain"], ValueError, "duplicate.*rain"),
    ],
)
def test_additional_variables_follow_the_same_name_rules(variables, error, message):
    with pytest.raises(error, match=f"variables.*{message}"):
        ItemSet(key=["time"], variables=variables)


def test_replacing_variables_rechecks_key_overlap_and_preserves_the_original():
    observations = ItemSet(key=["station_id", "time", "height"], variables=["rain"])
    updated = replace(observations, variables=(*observations.variables, "wind"))
    assert updated.variables == ("rain", "wind")
    assert updated.key == observations.key
    assert "wind" in updated.membership
    assert "wind" not in observations.membership

    with pytest.raises(ValueError, match="key.*variables") as error:
        replace(observations, variables=["rain", "time", "station_id"])
    assert "time" in str(error.value) and "station_id" in str(error.value)
    assert "height" not in str(error.value)
    assert observations.variables == ("rain",)
