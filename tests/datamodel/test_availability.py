"""Test how availability is represented before a dataset is opened."""

import operator
from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from jrt.datamodel.availability import (
    Availability,
    Footprint,
    Offset,
    is_available_by,
    parse_available,
    shift_available,
)


# ---------------------------------------------------------------------------
# Frozen timing records
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "record, field, replacement",
    [
        (Offset(1, "H"), "unit", None),
        (Footprint(Offset(-1), Offset(0)), "lo", Offset(1)),
        (Availability("time"), "anchor", "always_known"),
    ],
)
def test_timing_fields_cannot_be_reassigned(record, field, replacement):
    """A shared timing record must keep the meaning checked at construction."""
    with pytest.raises(FrozenInstanceError):
        setattr(record, field, replacement)


# ---------------------------------------------------------------------------
# Offsets without an anchor
# ---------------------------------------------------------------------------

def test_offset_can_be_shared_by_different_anchors():
    """Binding a duration to an anchor keeps its exact value and unit."""
    delay = Offset(Fraction(1, 3), "min")

    assert delay == Offset(20, "s")
    assert delay != Offset(20)
    assert Availability("t", delay) == Availability("t", 20, "s")
    assert Availability("self", delay) == Availability("self", 20, "s")


def test_offset_cannot_be_given_a_second_unit():
    with pytest.raises(ValueError, match="unit"):
        Availability("time", Offset(1, "H"), "min")


# ---------------------------------------------------------------------------
# Offset arithmetic
# ---------------------------------------------------------------------------

def test_step_arithmetic_can_cross_zero():
    """Subtraction preserves operand order, even when the result is negative."""
    first, second = Offset(5), Offset(8)

    assert first - second == Offset(-3)
    assert first + Offset(-3) == Offset(2)


def test_duration_arithmetic_is_exact_across_units():
    """A fractional second must survive conversion and cancellation."""
    minute = Offset(1, "min")
    third = Offset(Fraction(1, 3), "s")
    total = minute + third

    assert total == Offset(Fraction(181, 3), "s")
    assert total - minute == third
    assert total - total == Offset(0)


def test_unitless_zero_can_participate_in_duration_arithmetic():
    """Normalisation erases the unit on zero, whichever side it appears on."""
    delay = Offset(30, "min")
    zero = Offset(0)

    assert zero + delay == delay + zero == delay
    assert zero - delay == Offset(-30, "min")
    assert delay - zero == delay


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
def test_nonzero_steps_and_durations_cannot_be_combined(operation):
    """One step may take any amount of time."""
    with pytest.raises(ValueError, match="steps.*durations"):
        operation(Offset(1), Offset(1, "s"))


# ---------------------------------------------------------------------------
# Construction and normalisation
# ---------------------------------------------------------------------------

def test_default_availability_is_always_known():
    """Calling the constructor explicitly declares availability at every point."""
    available = Availability()

    assert available.anchor == "always_known"
    assert available.offset == 0
    assert available.unit is None
    assert str(available) == "always_known"


def test_step_offset_preserves_the_anchor_and_step_count():
    """Five solver iterations have no implied duration."""
    available = Availability("iteration", 5)

    assert available.anchor == "iteration"
    assert available.offset == 5
    assert available.unit is None
    assert str(available) == "iteration+5"


def test_zero_offset_reduces_to_the_bare_anchor():
    """The unit must disappear from the stored value as well as the display."""
    available = Availability("time", Fraction(0), "h")

    assert type(available.offset) is int
    assert available.unit is None
    assert available == Availability("time")
    assert str(available) == "time"


# ---------------------------------------------------------------------------
# Shifting availability without changing the original declaration
# ---------------------------------------------------------------------------

def test_shift_preserves_the_anchor_when_crossing_zero():
    original = Availability("iteration", 5)
    assert shift_available(original, Offset(-8)) == Availability("iteration", -3)
    assert original == Availability("iteration", 5)


def test_duration_shift_can_return_to_the_bare_anchor():
    """Start at a bare anchor and cancel the duration in different units."""
    start = Availability("issue_time")
    later = shift_available(start, Offset(1, "min"))
    assert later == Availability("issue_time", 60, "s")
    assert shift_available(later, Offset(-60, "s")) == start


def test_shift_rejects_mixing_steps_with_elapsed_time():
    with pytest.raises(ValueError, match="steps.*durations"):
        shift_available(Availability("iteration", 5), Offset(1, "H"))


def test_shifting_always_known_preserves_prior_knowledge():
    """A prescribed schedule is still known when evaluated six hours later."""
    assert shift_available(Availability(), Offset(6, "H")) == Availability()


def test_always_known_still_requires_a_valid_shift():
    with pytest.raises(TypeError, match="Offset"):
        shift_available(Availability(), "6H")


# ---------------------------------------------------------------------------
# Availability at a decision point
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "available, at, expected",
    [
        ("time+60min", "time+1H", True),  # Include the exact boundary.
        ("iteration-2", "iteration-3", False),
        ("t-1/3s", "t", True),            # Zero works with either kind of offset.
        ("always_known", "iteration-1", True),
        (None, "t", None),
        ("issue_time", "valid_time+1D", None),
        ("t+1", "t+1s", None),            # The duration of a step is unknown.
    ],
)
def test_availability_by_a_decision_point(available, at, expected):
    """A later value and an undecidable comparison have different answers."""
    assert is_available_by(available, at) is expected


# ---------------------------------------------------------------------------
# Temporal footprints
# ---------------------------------------------------------------------------

def test_footprint_requires_offsets_even_for_zero():
    with pytest.raises(TypeError, match="Offset"):
        Footprint(0, Offset(1))


def test_footprint_rejects_reversed_bounds_after_unit_conversion():
    with pytest.raises(ValueError, match="lo.*hi"):
        Footprint(Offset(90, "min"), Offset(1, "H"))


def test_footprint_cannot_mix_steps_with_durations():
    with pytest.raises(ValueError, match="steps.*durations"):
        Footprint(Offset(-1), Offset(1, "s"))


def test_footprint_can_read_a_single_past_sample():
    """A lagged point has equal bounds and need not include the output stamp."""
    window = Footprint(Offset(-60, "min"), Offset(-1, "H"))
    assert window.lo == window.hi == Offset(-1, "H")


# ---------------------------------------------------------------------------
# Availability expressions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("always_known", Availability()),
        ("_time2", Availability("_time2")),
        ("iteration+5", Availability("iteration", 5)),
        ("self-6H", Availability("self", -6, "H")),
        ("genesis_time+0.1s", Availability("genesis_time", Fraction(1, 10), "s")),
        ("t+1/3s", Availability("t", Fraction(1, 3), "s")),
        ("t-0ms", Availability("t")),
    ],
)
def test_parse_available_preserves_meaning(text, expected):
    """The canonical display must also be a valid configuration expression."""
    parsed = parse_available(text)
    assert parsed == expected
    assert parse_available(str(parsed)) == parsed


@pytest.mark.parametrize("name", ["2time", "forecast-time", "café", "time "])
def test_constructor_and_parser_share_the_anchor_grammar(name):
    with pytest.raises(ValueError, match="anchor"):
        Availability(name)
    with pytest.raises(ValueError):
        parse_available(name)


@pytest.mark.parametrize("text", ["always_known+0", "t+1/0s", "t+1/2", "t+-5", "t+1H!"])
def test_invalid_expressions_fail_before_normalisation(text):
    with pytest.raises(ValueError):
        parse_available(text)


# ---------------------------------------------------------------------------
# Exact physical durations
# ---------------------------------------------------------------------------

def test_equivalent_durations_share_one_representation():
    """Whole seconds still carry a physical unit and an exact Fraction."""
    hour = Availability("time", 1, "h")

    assert isinstance(hour.offset, Fraction)
    assert hour.offset == 3600
    assert hour.unit == "s"
    assert hour == Availability("time", 60, "min")
    assert str(hour) == "time+1H"


def test_a_step_and_a_second_are_distinct():
    """Equal magnitudes do not establish a relationship between coordinates."""
    assert Availability("t", 1) != Availability("t", 1, "s")


def test_fractional_milliseconds_preserve_sign_and_precision():
    """A third of a millisecond cannot round-trip through a float exactly."""
    earlier = Availability("t", Fraction(-1, 3), "ms")

    assert earlier.offset == Fraction(-1, 3000)
    assert earlier.offset * 3 == -Availability("t", 1, "ms").offset
    assert str(earlier) == "t-1/3000s"


@pytest.mark.parametrize(
    "offset, unit, expected",
    [
        (7, "d", "t+1W"),
        (-48, "H", "t-2D"),
        (5400, "s", "t+90min"),
        (Fraction(1, 3), "s", "t+1/3s"),
        (Fraction(1, 10**12), "s", "t+1ps"),
        (Fraction(1, 10**18), "s", "t+1as"),
    ],
)
def test_display_uses_the_largest_exact_whole_unit(offset, unit, expected):
    """Keep the sign and fall back to exact seconds when no unit divides evenly."""
    assert str(Availability("t", offset, unit)) == expected


# ---------------------------------------------------------------------------
# Invalid constructions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "anchor, offset, unit, field",
    [
        (None, 0, None, "anchor"),
        ("iteration", 1.5, None, "offset"),
        ("iteration", Fraction(1, 2), None, "offset"),
        ("time", 0.1, "s", "offset"),
        ("iteration", True, None, "offset"),  # bool is a subclass of int.
        ("time", 0, 42, "unit"),
    ],
)
def test_wrong_type_names_the_invalid_field(anchor, offset, unit, field):
    """Reject invalid types at construction, before formatting or arithmetic."""
    with pytest.raises(TypeError, match=field):
        Availability(anchor, offset, unit)


@pytest.mark.parametrize(
    "anchor, unit, field",
    [
        ("  ", None, "anchor"),
        ("time", "  ", "unit"),
    ],
)
def test_whitespace_only_names_are_rejected(anchor, unit, field):
    """Whitespace alone cannot name a coordinate or a unit."""
    with pytest.raises(ValueError, match=field):
        Availability(anchor, 0, unit)


def test_always_known_rejects_a_step_offset():
    """A value known at every decision point cannot become available later."""
    with pytest.raises(ValueError, match="always_known"):
        Availability("always_known", 1)


def test_always_known_rejects_a_unit_before_zero_normalisation():
    """Clearing the unit first would silently accept this invalid declaration."""
    with pytest.raises(ValueError, match="always_known"):
        Availability("always_known", 0, "h")


def test_zero_offset_cannot_hide_an_unsupported_unit():
    """Minutes use 'min'. Check the spelling before discarding a zero unit."""
    with pytest.raises(ValueError, match="unit"):
        Availability("time", 0, "m")
