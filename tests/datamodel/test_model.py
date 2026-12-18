"""Check availability references using catalogue metadata alone."""

from copy import deepcopy
from dataclasses import FrozenInstanceError

import pytest

from jrt.datamodel.availability import Availability
from jrt.datamodel.model import Model, resolve_anchor_references


# ---------------------------------------------------------------------------
# Resolve a declaration only after all of the item's anchors are known
# ---------------------------------------------------------------------------

def test_event_attribute_can_anchor_another_variable_without_changing_role():
    """The event can be reported later than the time it denotes."""
    specs = {
        "developed": {"available": "genesis_time+2D"},
        "genesis_time": {
            "value_type": "quantitative", "structural_role": "attribute",
            "is_anchor": True, "available": "self+6H",
        },
        "unreported": {},
    }
    original = deepcopy(specs)

    resolved = resolve_anchor_references(specs)

    assert resolved["developed"] == Availability("genesis_time", 2, "D")
    assert resolved["genesis_time"] == Availability("genesis_time", 6, "H")
    assert resolved["unreported"] is None
    assert specs == original


def test_t_uses_the_reference_time_even_with_a_variable_named_t():
    """A temperature variable called t does not shadow the item's clock."""
    specs = {
        "valid_time": {"is_anchor": True, "available": "always_known"},
        "t": {"available": "t-6H"},
    }
    resolved = resolve_anchor_references(specs, reference_time="valid_time")

    assert resolved["valid_time"] == Availability()
    assert resolved["t"] == Availability("valid_time", -6, "H")


# ---------------------------------------------------------------------------
# Reference permission and availability are separate declarations
# ---------------------------------------------------------------------------

def test_anchor_named_t_must_be_the_reference_clock():
    """A resolved point must still select the same clock on a second query."""
    clock = {"is_anchor": True, "available": "self"}
    specs = {"t": clock, "other": clock}
    model = Model(specs, reference_time="t")
    assert model.available_at(model.available("t")) == ["t"]
    for reference in ("other", None):
        with pytest.raises(ValueError, match="'t'.*reference"):
            Model(specs, reference_time=reference)


@pytest.mark.parametrize("reference", ["typo", "rain"])
def test_supplied_reference_must_be_an_anchor_even_when_unused(reference):
    with pytest.raises(ValueError, match="reference_time"):
        Model({"rain": {}}, reference_time=reference)


@pytest.mark.parametrize("name, error", [(True, TypeError), ("  ", ValueError)])
def test_non_anchor_names_are_nonblank_text(name, error):
    with pytest.raises(error, match="name"):
        Model({name: {"available": "always_known"}})


@pytest.mark.parametrize("name", ["self", "always_known"])
def test_keywords_cannot_be_anchor_names(name):
    with pytest.raises(ValueError, match="Reserved"):
        Model({name: {"is_anchor": True, "available": "self"}})


def test_position_alone_does_not_grant_anchor_permission():
    specs = {
        "time": {"structural_role": "position", "available": "always_known"},
        "rain": {"available": "time"},
    }
    with pytest.raises(ValueError, match="rain.*time.*is_anchor"):
        resolve_anchor_references(specs)


def test_anchor_requires_explicit_availability():
    with pytest.raises(ValueError, match="genesis_time.*available"):
        resolve_anchor_references({"genesis_time": {"is_anchor": True}})


def test_truthy_string_cannot_grant_permission():
    with pytest.raises(TypeError, match="time.*is_anchor"):
        resolve_anchor_references({"time": {"is_anchor": "false", "available": "self"}})


def test_unknown_anchor_names_the_variable_and_the_missing_reference():
    with pytest.raises(ValueError, match="developed.*genessis_time"):
        resolve_anchor_references({"developed": {"available": "genessis_time"}})


def test_t_requires_a_reference_time():
    with pytest.raises(ValueError, match="rain.*reference time"):
        resolve_anchor_references({"rain": {"available": "t"}})


# ---------------------------------------------------------------------------
# Catalogue queries use the chosen point in time, independently of ML roles
# ---------------------------------------------------------------------------

def test_available_at_includes_all_known_structural_roles_in_order():
    model = Model({
        "station_id": {"structural_role": "identifier", "available": "always_known"},
        "time": {"structural_role": "position", "is_anchor": True, "available": "self"},
        "rain": {"structural_role": "attribute", "available": "t+1H"},
        "wind": {"structural_role": "attribute", "available": "time+2H"},
    }, reference_time="time")

    assert model.available("rain") == Availability("time", 1, "H")
    assert model.available_at("time") == ["station_id", "time"]
    assert model.available_at(model.available("rain")) == ["station_id", "time", "rain"]


def test_availability_table_keeps_later_and_undetermined_rows():
    model = Model({
        "time": {"is_anchor": True, "available": "self"},
        "wind": {"available": "time+3H"},
        "genesis": {"is_anchor": True, "available": "self"},
        "unreported": {},
    })
    assert model.available("unreported") is None
    with pytest.raises(KeyError, match="absent"):
        model.available("absent")
    assert model.availability_table(at="time+1H") == [
        {"variable": "time", "available": "time", "status": "available"},
        {"variable": "wind", "available": "time+3H", "status": "later"},
        {"variable": "genesis", "available": "genesis", "status": "undetermined"},
        {"variable": "unreported", "available": None, "status": "undetermined"},
    ]
    assert model.available_at("genesis") == ["genesis"]


def test_queries_use_a_snapshot_of_anchor_permissions_and_declarations():
    specs = {"time": {"is_anchor": True, "available": "self"}}
    model = Model(specs)
    specs["time"]["is_anchor"] = False
    specs.clear()
    assert model.available_at("time") == ["time"]
    with pytest.raises(FrozenInstanceError):
        model.reference_time = "time"
    with pytest.raises(TypeError):
        model.specs["another"] = {}
    with pytest.raises(TypeError):
        model.specs["time"]["available"] = "always_known"


def test_editing_query_results_cannot_change_the_catalogue():
    """Notebook edits to lists or individual rows stay local to that result."""
    model = Model({"time": {"is_anchor": True, "available": "self"}})
    names = model.available_at("time")
    rows = model.availability_table("time")
    names.clear()
    rows[0]["status"] = "later"

    assert model.available_at("time") == ["time"]
    assert model.availability_table("time")[0]["status"] == "available"


@pytest.mark.parametrize("at", ["missing", "temperature", "self", "always_known"])
def test_decision_point_must_name_a_declared_anchor(at):
    model = Model({"temperature": {"available": "always_known"}})
    with pytest.raises(ValueError, match=at):
        model.available_at(at)
