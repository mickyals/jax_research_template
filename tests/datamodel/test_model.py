"""Check catalogue membership and availability without opening data."""

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from types import MappingProxyType

import pytest

from jrt.datamodel.availability import Availability
from jrt.datamodel.itemset import ItemSet
from jrt.datamodel.model import Model, resolve_anchor_references
from jrt.datamodel.spec import Spec


# ---------------------------------------------------------------------------
# Item sets may share variables and together must cover the catalogue
# ---------------------------------------------------------------------------

def test_orphan_variable():
    specs = {
        "station_id": Spec("categorical"),
        "time": Spec("quantitative"),
        "rainfall": Spec("quantitative", unit="mm"),
        "elevation": Spec("quantitative", unit="m"),
    }
    observations = ItemSet(key=["station_id", "time"], variables=["rainfall"])

    with pytest.raises(ValueError, match="elevation") as error:
        Model(specs, items={"observations": observations})
    assert "rainfall" not in str(error.value)


def test_empty_items_checks_membership_while_none_leaves_structure_undeclared():
    specs = {"station_id": Spec("categorical")}
    catalogue = Model(specs)
    assert catalogue.items is None
    assert Model(specs, items=None) == catalogue
    with pytest.raises(ValueError, match="station_id"):
        Model(specs, items={})
    assert Model({}, items={}).items == {}


@pytest.mark.parametrize(
    "observations, missing",
    [
        (ItemSet(key=["time", "station_id"]), "station_id"),
        (ItemSet(key=["time"], variables=["rainfall"]), "rainfall"),
    ],
)
def test_item_set_members_must_have_specs(observations, missing):
    with pytest.raises(ValueError, match=f"observations.*{missing}"):
        Model({"time": Spec("quantitative")}, items={"observations": observations})


def test_model_owns_item_sets_in_order_and_allows_shared_keys():
    catalogue = Model({
        "station_id": Spec("categorical"),
        "time": {"value_type": "quantitative", "is_anchor": True, "available": "self"},
        "rainfall": Spec("quantitative", available="time+1H"),
        "elevation": Spec("quantitative", unit="m"),
    })
    stations = ItemSet(key=["station_id"], variables=["elevation"])
    observations = ItemSet(key=["station_id", "time"], variables=["rainfall"])
    items = {"stations": stations, "observations": observations}
    model = replace(catalogue, items=MappingProxyType(items))
    items.clear()

    assert catalogue.items is None
    assert list(model.items) == ["stations", "observations"]
    assert model.items["stations"] == stations
    assert model.items["observations"] == observations
    assert model.available_at("time+1H") == ["time", "rainfall"]
    with pytest.raises(TypeError):
        model.items["stations"] = observations
    with pytest.raises(ValueError, match="elevation"):
        replace(model, items={"observations": observations})
    assert model.items["stations"] == stations


@pytest.mark.parametrize(
    "items, error, message",
    [
        ([], TypeError, "items.*mapping"),
        ({1: ItemSet(key=["time"])}, TypeError, "name.*string"),
        ({"": ItemSet(key=["time"])}, ValueError, "name"),
        ({"observations": {"key": ["time"]}}, TypeError, "observations.*ItemSet"),
    ],
)
def test_invalid_item_set_declarations(items, error, message):
    with pytest.raises(error, match=message):
        Model({"time": Spec("quantitative")}, items=items)


# ---------------------------------------------------------------------------
# Resolve a declaration only after all of the item's anchors are known
# ---------------------------------------------------------------------------

def test_event_can_anchor_another_variable_even_when_reported_later():
    """The event can be reported later than the time it denotes."""
    specs = {
        "developed": {"available": "genesis_time+2D"},
        "genesis_time": {
            "value_type": "quantitative",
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


def test_non_anchor_named_t_can_refer_to_a_different_anchor():
    specs = {
        "valid_time": {"is_anchor": True, "available": "always_known"},
        "t": {"available": "valid_time-6H"},
    }
    resolved = resolve_anchor_references(specs)

    assert resolved["valid_time"] == Availability()
    assert resolved["t"] == Availability("valid_time", -6, "H")


# ---------------------------------------------------------------------------
# Reference permission and availability are separate declarations
# ---------------------------------------------------------------------------

def test_model_rejects_incomplete_variable_declarations():
    fields = {"available": "always_known"}

    with pytest.raises(TypeError, match="value_type"):
        Model({"rain": fields})


def test_model_accepts_a_value_type_without_a_structural_role():
    model = Model({"height": {"value_type": "quantitative"}})
    assert model.specs["height"] == Spec("quantitative")


def test_model_rejects_a_removed_role_in_a_field_mapping():
    with pytest.raises(TypeError, match="structural_role"):
        Model({"height": {"value_type": "quantitative", "structural_role": "position"}})


def test_t_can_anchor_another_variable_by_name():
    clock = Spec("quantitative", is_anchor=True, available="self")
    model = Model({
        "other": clock,
        "t": clock,
        "rain": Spec("quantitative", available="t+1H"),
    })

    assert model.available("rain") == Availability("t", 1, "H")
    assert model.available_at("t") == ["t"]
    assert model.available_at(model.available("rain")) == ["t", "rain"]


def test_t_requires_anchor_permission_even_when_another_clock_exists():
    clock = Spec("quantitative", is_anchor=True, available="self")
    specs = {"time": clock, "t": Spec("quantitative")}
    with pytest.raises(ValueError, match="rain.*'t'.*is_anchor"):
        Model({**specs, "rain": Spec("quantitative", available="t")})
    with pytest.raises(ValueError, match="Decision point.*'t'.*is_anchor"):
        Model(specs).available_at("t")


@pytest.mark.parametrize(
    "name, error", [(True, TypeError), ("  ", ValueError), ("___", ValueError)]
)
def test_variable_names_require_text_with_an_alphanumeric_character(name, error):
    spec = Spec("quantitative", available="always_known")
    with pytest.raises(error, match="name"):
        Model({name: spec})


def test_variable_names_allow_more_than_anchor_names():
    name = "$Δ (°)"
    model = Model({name: Spec("quantitative")})
    assert model.available(name) is None

    clock = Spec("quantitative", is_anchor=True, available="self")
    with pytest.raises(ValueError, match="Invalid availability anchor"):
        Model({name: clock})


@pytest.mark.parametrize("name", ["self", "always_known"])
def test_keywords_cannot_be_anchor_names(name):
    clock = Spec("quantitative", is_anchor=True, available="self")

    with pytest.raises(ValueError, match="Reserved"):
        Model({name: clock})


def test_declaring_time_as_always_known_does_not_grant_anchor_permission():
    specs = {
        "time": {"available": "always_known"},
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


def test_missing_t_does_not_select_the_only_declared_anchor():
    specs = {"time": Spec("quantitative", is_anchor=True, available="self")}
    with pytest.raises(ValueError, match="rain.*unknown anchor 't'"):
        Model({**specs, "rain": Spec("quantitative", available="t")})
    with pytest.raises(ValueError, match="Decision point.*unknown anchor 't'"):
        Model(specs).availability_table("t")


# ---------------------------------------------------------------------------
# Catalogue queries use the chosen point in time, independently of ML roles
# ---------------------------------------------------------------------------

def test_available_at_includes_all_known_variables_in_catalogue_order():
    model = Model({
        "station_id": Spec("categorical", available="always_known"),
        "time": Spec("quantitative", is_anchor=True, available="self"),
        "rain": Spec("quantitative", available="time+1H"),
        "wind": Spec("quantitative", available="time+2H"),
    })

    assert model.available("rain") == Availability("time", 1, "H")
    assert model.available_at("time") == ["station_id", "time"]
    assert model.available_at(model.available("rain")) == ["station_id", "time", "rain"]


def test_availability_table_keeps_later_and_undetermined_rows():
    model = Model({
        "time": Spec("quantitative", is_anchor=True, available="self"),
        "wind": Spec("quantitative", available="time+3H"),
        "genesis": Spec("quantitative", is_anchor=True, available="self"),
        "unreported": Spec("quantitative"),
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
    clock = Spec("quantitative", is_anchor=True, available="self")
    rain = Spec("quantitative", bounds=[0, None], available="time+1H")
    specs = {"time": clock.to_dict(), "rain": rain.to_dict()}
    model = Model(specs)

    specs["time"]["is_anchor"] = False
    specs["rain"]["available"] = "always_known"
    specs["rain"]["bounds"][0] = -1
    specs.clear()

    assert model.available_at("time") == ["time"]
    assert model.specs["rain"] == rain
    with pytest.raises(FrozenInstanceError):
        model.specs = {}
    with pytest.raises(TypeError):
        model.specs["another"] = clock
    with pytest.raises(FrozenInstanceError):
        model.specs["time"].available = "always_known"
    with pytest.raises(TypeError):
        model.specs["rain"].bounds[0] = -1
    assert model.specs["rain"].bounds == (0.0, None)


def test_replacing_a_spec_in_the_input_mapping_leaves_the_catalogue_unchanged():
    rain = Spec("quantitative", bounds=[0, None])
    specs = {"rain": rain}
    model = Model(specs)

    specs["rain"] = Spec("quantitative", bounds=[0, 100])

    assert model.specs["rain"] == rain


def test_editing_query_results_cannot_change_the_catalogue():
    """Notebook edits to lists or individual rows stay local to that result."""
    clock = Spec("quantitative", is_anchor=True, available="self")
    model = Model({"time": clock})

    names = model.available_at("time")
    rows = model.availability_table("time")
    names.clear()
    rows[0]["status"] = "later"

    assert model.available_at("time") == ["time"]
    assert model.availability_table("time")[0]["status"] == "available"


@pytest.mark.parametrize("at", ["missing", "temperature", "self", "always_known"])
def test_decision_point_must_name_a_declared_anchor(at):
    temperature = Spec("quantitative", available="always_known")
    model = Model({"temperature": temperature})

    with pytest.raises(ValueError, match=at):
        model.available_at(at)
