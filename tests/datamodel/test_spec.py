"""Check variable vocabulary and the guarantees of a frozen Spec."""

from dataclasses import FrozenInstanceError, replace
from math import tau

import pytest
import yaml

from jrt.datamodel.availability import Availability
from jrt.datamodel.spec import Missing, Scale, Spec, StructuralRole, ValueType, dtype_family
from jrt.utils.hashing import fingerprint


# ---------------------------------------------------------------------------
# Value meaning and dataset structure are independent of the experiment
# ---------------------------------------------------------------------------

def test_value_types_keep_cyclicity_separate():
    assert set(ValueType) == {"categorical", "ordinal", "quantitative"}
    with pytest.raises(ValueError):
        Spec(value_type="cyclic", structural_role="position")


def test_structural_roles_exclude_experiment_assignments():
    assert set(StructuralRole) == {"identifier", "position", "attribute"}
    with pytest.raises(ValueError):
        Spec(value_type="quantitative", structural_role="target")


# ---------------------------------------------------------------------------
# Construction and immutability
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "value_type, structural_role",
    [
        ("quantitative", "position"),
        (ValueType.QUANTITATIVE, StructuralRole.POSITION),
        ("quantitative", StructuralRole.POSITION),
        (ValueType.QUANTITATIVE, "position"),
    ],
)
def test_spec_stores_enum_members(value_type, structural_role):
    latitude = Spec(value_type=value_type, structural_role=structural_role)

    # StrEnum members compare equal to their strings. Identity checks conversion.
    assert latitude.value_type is ValueType.QUANTITATIVE
    assert latitude.structural_role is StructuralRole.POSITION


@pytest.mark.parametrize("field", ["value_type", "structural_role"])
def test_spec_rejects_null_required_fields(field):
    fields = {"value_type": "categorical", "structural_role": "attribute"}
    fields[field] = None
    with pytest.raises(TypeError, match=field):
        Spec(**fields)


def test_spec_cannot_be_reassigned_after_construction():
    latitude = Spec(value_type="quantitative", structural_role="position")
    with pytest.raises(FrozenInstanceError):
        latitude.structural_role = StructuralRole.ATTRIBUTE


# ---------------------------------------------------------------------------
# Optional unit and dtype declarations
# ---------------------------------------------------------------------------

def test_omitted_unit_and_dtype_stay_unspecified():
    wind = Spec("quantitative", "attribute")
    assert wind.unit is None
    assert wind.dtype is None


def test_unit_and_dtype_can_be_declared_independently():
    """Dimensionless is explicit, and dtype spelling can be case sensitive."""
    ratio = Spec("quantitative", "attribute", unit="1")
    count = Spec("quantitative", "attribute", dtype="Int64")
    assert (ratio.unit, ratio.dtype) == ("1", None)
    assert (count.unit, count.dtype) == (None, "Int64")


@pytest.mark.parametrize("field", ["unit", "dtype"])
def test_optional_fields_require_text_when_declared(field):
    with pytest.raises(TypeError, match=field):
        Spec("quantitative", "attribute", **{field: 1})
    with pytest.raises(ValueError, match=field):
        Spec("quantitative", "attribute", **{field: "  "})


# ---------------------------------------------------------------------------
# Physical bounds and independent normalisation and plotting ranges
# ---------------------------------------------------------------------------

def test_ranges_are_frozen_and_normalised_without_mutating_the_input():
    limits = [0, None]
    temperature = Spec("quantitative", "attribute", unit="K", bounds=limits)
    assert type(limits[0]) is int
    limits[0] = -1
    assert temperature.bounds == (0.0, None)
    assert type(temperature.bounds[0]) is float
    assert temperature.data_range is None
    assert temperature.display_range is None


def test_ranges_can_touch_physical_limits_without_containing_each_other():
    latitude = Spec(
        "quantitative", "position", bounds=(-90, 90),
        data_range=[-90, 60], display_range=[-60, 90],
    )
    assert latitude.data_range == (-90.0, 60.0)
    assert latitude.display_range == (-60.0, 90.0)


@pytest.mark.parametrize(
    "field, bounds, interval",
    [
        ("data_range", [0, None], [-1, 300]),
        ("display_range", [-90, 90], [-80, 100]),
        ("display_range", [0, None], [None, -1]),  # Only the upper endpoint is given.
        ("data_range", [None, 90], [91, None]),
    ],
)
def test_each_specified_endpoint_must_respect_physical_bounds(field, bounds, interval):
    with pytest.raises(ValueError, match=rf"{field}.*bounds"):
        Spec("quantitative", "attribute", bounds=bounds, **{field: interval})


def test_float_conversion_cannot_round_an_endpoint_back_inside_bounds():
    limit = 2**53
    with pytest.raises(ValueError, match="data_range"):
        Spec("quantitative", "attribute", bounds=(0, limit), data_range=(0, limit + 1))


@pytest.mark.parametrize(
    "field, interval, error",
    [
        ("bounds", "01", TypeError),
        ("data_range", [1], ValueError),
        ("display_range", [3, 2], ValueError),
        ("bounds", [False, 1], TypeError),
        ("data_range", [0, float("nan")], ValueError),
        ("display_range", [-float("inf"), 1], ValueError),
    ],
)
def test_invalid_ranges_name_the_field(field, interval, error):
    with pytest.raises(error, match=rf"^{field}\b"):
        Spec("quantitative", "attribute", **{field: interval})


# ---------------------------------------------------------------------------
# Category membership and ordering
# ---------------------------------------------------------------------------

def test_explicit_order_defines_the_categories_and_preserves_rank():
    ranks = ["low", "moderate", "high"]
    severity = Spec("ordinal", "attribute", order=ranks)
    ranks.reverse()
    assert severity.categories == severity.order == ("low", "moderate", "high")


def test_declaring_categories_alone_does_not_assign_rank():
    labels = ["tipping", "weighing"]
    gauge = Spec("categorical", "attribute", categories=labels)
    labels.clear()
    assert gauge.categories == ("tipping", "weighing")
    assert gauge.order is None


def test_explicit_order_can_rearrange_but_not_change_declared_categories():
    labels = ["tipping", "weighing"]
    gauge = Spec("categorical", "attribute", categories=labels, order=labels[::-1])
    assert gauge.categories == gauge.order == ("weighing", "tipping")
    with pytest.raises(ValueError, match="order.*categories"):
        Spec("categorical", "attribute", categories=labels, order=["tipping", "other"])


@pytest.mark.parametrize("left, right", [(True, 1), (1, 1.0)])
def test_label_types_distinguish_specs_but_cannot_collide_within_one_vocabulary(left, right):
    a = Spec("categorical", "attribute", categories=[left])
    b = Spec("categorical", "attribute", categories=[right])
    assert a != b
    assert len({a, b, Spec(**a.to_dict())}) == 2
    assert fingerprint(a.to_dict()) != fingerprint(b.to_dict())
    with pytest.raises(ValueError, match="duplicate"):
        Spec("categorical", "attribute", categories=[left, right])


def test_explicit_order_cannot_silently_replace_boolean_labels_with_integers():
    with pytest.raises(ValueError, match="order.*categories"):
        Spec("categorical", "attribute", categories=[True, False], order=[1, 0])


@pytest.mark.parametrize(
    "direction, expected",
    [("ascending", (1, 2, 10)), ("descending", (10, 2, 1))],
)
def test_sort_direction_orders_declared_values_numerically(direction, expected):
    levels = [10, 1, 2]
    spec = Spec("ordinal", "attribute", categories=levels, order=direction)
    assert spec.categories == expected
    assert spec.order == direction
    assert levels == [10, 1, 2]


def test_sort_direction_can_wait_for_observed_categories():
    spec = Spec("ordinal", "attribute", order="ascending")
    assert spec.categories is None
    assert spec.order == "ascending"


@pytest.mark.parametrize(
    "value_type, fields, message",
    [
        ("ordinal", {"categories": ["low", "high"]}, "order"),
        ("quantitative", {"order": "ascending"}, "order"),
        ("quantitative", {"categories": [1, 2]}, "categories"),
        ("categorical", {"order": "random"}, "order"),
        ("ordinal", {"order": []}, "order"),
        ("categorical", {"categories": ["rain", "rain"]}, "categories"),
    ],
)
def test_invalid_category_declarations(value_type, fields, message):
    with pytest.raises(ValueError, match=message):
        Spec(value_type, "attribute", **fields)


def test_a_nested_list_cannot_escape_into_a_frozen_spec():
    with pytest.raises(TypeError, match="^categories"):
        Spec("categorical", "attribute", categories=[["rain"]])


# ---------------------------------------------------------------------------
# Period describes a cycle in the variable's own unit
# ---------------------------------------------------------------------------

def test_fingerprint_number_types():
    """A2. Integer and float spellings of one period describe the same cycle."""
    longitude = Spec("quantitative", "position", period=360)
    equivalent = Spec("quantitative", "position", period=360.0)
    assert type(longitude.period) is float
    assert fingerprint(longitude.to_dict()) == fingerprint(equivalent.to_dict())


def test_signed_zero_does_not_change_a_spec_fingerprint():
    spec = Spec("quantitative", "attribute", display_anchor=-0.0, bounds=[-0.0, None])
    positive = replace(spec, display_anchor=0, bounds=[0, None])
    labels = Spec("categorical", "attribute", categories=[-0.0])
    assert fingerprint(spec.to_dict()) == fingerprint(positive.to_dict())
    assert fingerprint(labels.to_dict()) == fingerprint(replace(labels, categories=[0.0]).to_dict())


def test_period_is_independent_of_the_declared_interval():
    """A regional extent cannot tell us whether a coordinate wraps."""
    regional = Spec("quantitative", "position", bounds=(-20, 20))
    bearing = Spec("quantitative", "attribute", unit="rad", period=tau)
    assert regional.period is None
    assert bearing.period == tau
    assert bearing.bounds is None


@pytest.mark.parametrize(
    "period, error",
    [
        (True, TypeError),
        ("360", TypeError),
        (0, ValueError),
        (-1, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
    ],
)
def test_period_must_be_a_positive_finite_number(period, error):
    with pytest.raises(error, match="^period"):
        Spec("quantitative", "attribute", period=period)


@pytest.mark.parametrize("value_type", ["categorical", "ordinal"])
def test_ordered_labels_do_not_establish_a_numeric_cycle(value_type):
    with pytest.raises(ValueError, match="period.*quantitative"):
        Spec(value_type, "attribute", order=["day", "night"], period=2)


# ---------------------------------------------------------------------------
# Colour scales, numerical anchors and dtype families
# ---------------------------------------------------------------------------

def test_colour_defaults_do_not_change_with_period_or_imply_a_palette():
    longitude = Spec("quantitative", "position", period=360)
    assert longitude.scale is None
    assert longitude.effective_scale is Scale.SEQUENTIAL
    assert replace(longitude, scale=Scale.CYCLIC).effective_scale is Scale.CYCLIC
    assert Spec("categorical", "attribute").effective_scale is None


def test_diverging_colours_and_normalisation_can_use_different_centres():
    anomaly = Spec(
        "quantitative", "attribute", scale="diverging", display_anchor=0, data_anchor=1.5
    )
    assert anomaly.effective_scale == "diverging"
    assert anomaly.data_anchor == 1.5
    assert type(anomaly.display_anchor) is float and anomaly.display_anchor == 0


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"scale": "diverging", "data_anchor": 0}, "display_anchor"),
        ({"scale": "cyclic"}, "period"),
        ({"scale": "logarithmic"}, "scale"),
        ({"data_anchor": float("inf")}, "data_anchor"),
    ],
)
def test_invalid_scale_declarations(settings, message):
    with pytest.raises(ValueError, match=message):
        Spec("quantitative", "attribute", **settings)


@pytest.mark.parametrize(
    "value_type, dtype, field",
    [
        ("categorical", "string", "scale"),
        ("categorical", "string", "display_anchor"),
        ("quantitative", "complex64", "data_anchor"),
        ("quantitative", "complex128", "scale"),
    ],
)
def test_categorical_and_complex_values_have_no_numeric_colour_or_anchors(
    value_type, dtype, field
):
    value = "sequential" if field == "scale" else 0
    with pytest.raises(ValueError, match=field):
        Spec(value_type, "attribute", dtype=dtype, **{field: value})


def test_complex_family():
    """A14. A complex dtype has no implicit colour scale, even with a modulus range."""
    amplitude = Spec("quantitative", "attribute", dtype="complex128", bounds=[0, None])
    with pytest.raises(ValueError, match="complex.*quantitative"):
        Spec("categorical", "attribute", dtype="complex64")
    assert amplitude.is_complex
    assert amplitude.effective_scale is None
    assert not Spec("quantitative", "attribute", dtype="float64").is_complex


def test_dtype_families_recognise_common_backend_spellings():
    examples = {
        "float32": "float", "Int64": "int", "uint8": "int", "bool": "bool",
        "category": "text", "datetime64[ns]": "datetime", "timedelta64[s]": "timedelta",
        "complex64": "complex", "custom": None, None: None,
    }
    assert {name: dtype_family(name) for name in examples} == examples


# ---------------------------------------------------------------------------
# Timing and missing observations
# ---------------------------------------------------------------------------

def test_availability_normalises_without_looking_up_the_owner():
    measured = Spec("quantitative", "attribute", available="t+60min")
    assert measured.available == "t+1H"
    assert measured == replace(measured, available=Availability("t", 1, "H"))
    assert measured.anchor_name == "t"
    assert not measured.is_anchor


def test_time_anchor_permission_is_independent_of_numeric_anchors():
    event = Spec("categorical", "attribute", is_anchor=True, available="always_known")
    assert event.is_anchor and event.available == "always_known"
    assert event.data_anchor is None and event.display_anchor is None


@pytest.mark.parametrize(
    "settings, error, field",
    [
        ({"is_anchor": 1, "available": "self"}, TypeError, "^is_anchor"),
        ({"is_anchor": True}, ValueError, "available"),
        ({"available": "always_known+1"}, ValueError, "available"),
        ({"available": False}, TypeError, "^available"),
        ({"missing": "always_known"}, ValueError, "missing"),
    ],
)
def test_invalid_timing_and_missing_declarations(settings, error, field):
    with pytest.raises(error, match=field):
        Spec("quantitative", "attribute", **settings)


def test_missing_values_and_undeclared_timing_are_independent():
    spec = Spec("quantitative", "attribute")
    assert spec.missing is Missing.NONE
    assert spec.available is None and spec.anchor_name is None
    gap = replace(spec, missing="unknown", available="always_known")
    assert gap.missing == "unknown" and gap.available == "always_known"


# ---------------------------------------------------------------------------
# Provenance, labels and configuration round trips
# ---------------------------------------------------------------------------

def test_spec_owns_source_names_and_exports_independent_configuration():
    sources = ["u", "v"]
    speed = Spec(
        "quantitative", "attribute", unit="m s-1", bounds=[0, None],
        derived_from=sources, derivation="hypot(u, v)", long_name="Wind speed",
        standard_name="wind_speed", symbol="V", meta="At 10 m",
    )
    sources.clear()
    exported = speed.to_dict()
    # Check original values independently of the constructor used to reload them.
    assert exported["derivation"] == "hypot(u, v)"
    assert exported["long_name"] == "Wind speed"
    assert exported["standard_name"] == "wind_speed"
    assert exported["symbol"] == "V"
    assert exported["meta"] == "At 10 m"
    assert exported["derived_from"] == ["u", "v"]
    assert exported["bounds"] == [0.0, None]
    assert Spec(**exported) == speed
    exported["derived_from"].clear()
    assert speed.derived_from == ("u", "v")
    assert speed.available is None


def test_spec_exports_native_scalars_and_keeps_falsy_declarations():
    directions = Spec(
        "quantitative", "position", unit="degrees_east", period=360,
        scale="diverging", display_anchor=0, available="always_known",
    )
    config = directions.to_dict()
    assert config["display_anchor"] == 0.0
    assert config["is_anchor"] is False and config["missing"] == "none"
    assert "data_anchor" not in config
    assert Spec(**yaml.safe_load(yaml.safe_dump(config))) == directions


def test_enum_labels_export_as_plain_values():
    labels = Spec("categorical", "attribute", categories=list(StructuralRole))
    saved = yaml.safe_load(yaml.safe_dump(labels.to_dict()))
    assert Spec(**saved) == labels
    assert saved["categories"] == [
        "identifier", "position", "attribute"
    ]


def test_reference_and_time_format_survive_round_trip_without_opening_data():
    stamp = Spec(
        "quantitative", "position", dtype="string", tz="UTC", fmt="%Y-%m-%d",
        is_anchor=True, available="self", references="observations.time",
        missing="not_applicable",
    )
    fields = stamp.to_dict()
    assert fields["tz"] == "UTC" and fields["fmt"] == "%Y-%m-%d"
    assert fields["references"] == "observations.time"
    assert fields["missing"] == "not_applicable"
    assert Spec(**fields) == stamp


@pytest.mark.parametrize(
    "field, value, error",
    [
        ("derived_from", "wind", TypeError),
        ("derived_from", ["u", " "], ValueError),
        ("meta", {"notes": []}, TypeError),
        ("references", "station_id", ValueError),
    ],
)
def test_invalid_metadata_names_the_field(field, value, error):
    with pytest.raises(error, match=rf"^{field}"):
        Spec("quantitative", "attribute", **{field: value})
