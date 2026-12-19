"""Describe when a value first becomes available."""

import re
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType


# Use the same name grammar for direct construction and configuration text.
_ANCHOR = r"[A-Za-z_][A-Za-z0-9_]*"
_EXPRESSION = re.compile(
    rf"(?P<anchor>{_ANCHOR})"
    r"(?:"
    r"(?P<sign>[+-])"
    r"(?P<magnitude>[0-9]+(?:[./][0-9]+)?)"
    r"(?P<unit>[A-Za-z]+)?"
    r")?"
)

# Display tries these units from largest to smallest. Keep all factors exact.
_SECONDS_PER_UNIT = MappingProxyType({
    "W": Fraction(7 * 24 * 60 * 60),
    "D": Fraction(24 * 60 * 60),
    "H": Fraction(60 * 60),
    "min": Fraction(60),
    "s": Fraction(1),
    "ms": Fraction(1, 10**3),
    "us": Fraction(1, 10**6),
    "ns": Fraction(1, 10**9),
    "ps": Fraction(1, 10**12),
    "fs": Fraction(1, 10**15),
    "as": Fraction(1, 10**18),
})


def validate_anchor_name(name: str) -> None:
    """Check the spelling of an anchor independently of its catalogue."""
    if not isinstance(name, str):
        raise TypeError("The availability anchor must be a string.")
    if not re.fullmatch(_ANCHOR, name):
        raise ValueError(f"Invalid availability anchor {name!r}.")


@dataclass(frozen=True)
class Offset:
    """Represent a signed step count or fixed duration without an anchor.

    Parameters
    ----------
    value : int or Fraction
        Whole steps or an exact multiple of the specified unit.
    unit : str or None, default=None
        Omit for steps. Durations accept W, D, H, min, s, ms, us, ns, ps,
        fs and as. Lowercase w, d and h are also accepted.

    Raises
    ------
    TypeError
        If the value or unit has the wrong type, including boolean values.
    ValueError
        If the unit is unsupported.

    Notes
    -----
    Representation invariants

    - The offset is frozen. Step counts are integers with no unit.
    - Nonzero durations are exact ``Fraction`` values in seconds with unit ``"s"``.
    - Every zero is stored as integer 0 with no unit.

    Arithmetic leaves both operands unchanged. Zero works on either scale.
    Combining nonzero steps and durations raises ``ValueError``.

    Examples
    --------
    >>> Offset(60, "min") == Offset(1, "H")
    True
    >>> delay = Offset(6, "H") + Offset(30, "min")
    >>> print(Availability("time", delay))
    time+390min
    >>> delay - Offset(6, "H") == Offset(30, "min")
    True
    """

    value: int | Fraction
    unit: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, (int, Fraction)):
            raise TypeError("An offset must be an integer or Fraction.")
        if self.unit is None:
            if not isinstance(self.value, int):
                raise TypeError("A step offset must be an integer.")
            return

        if not isinstance(self.unit, str):
            raise TypeError("The offset unit must be a string or None.")
        if not self.unit.strip():
            raise ValueError("The offset unit cannot be blank.")
        unit = self.unit.upper() if self.unit in ("w", "d", "h") else self.unit
        if unit not in _SECONDS_PER_UNIT:
            raise ValueError(f"Unsupported fixed duration unit {self.unit!r}.")

        # Validate first so a zero offset cannot hide an invalid unit.
        if self.value == 0:
            object.__setattr__(self, "value", 0)
            object.__setattr__(self, "unit", None)
        else:
            seconds = self.value * _SECONDS_PER_UNIT[unit]
            object.__setattr__(self, "value", seconds)
            object.__setattr__(self, "unit", "s")

    def _common_unit(self, other: "Offset") -> str | None:
        """Use the nonzero operand's unit when the other offset is zero."""
        if self.value != 0 and other.value != 0 and self.unit != other.unit:
            raise ValueError("Cannot combine steps and durations without a time per step.")
        return self.unit or other.unit

    def __add__(self, other: "Offset") -> "Offset":
        """Add two compatible offsets without changing either operand."""
        if not isinstance(other, Offset):
            return NotImplemented
        unit = self._common_unit(other)
        return Offset(self.value + other.value, unit)

    def __sub__(self, other: "Offset") -> "Offset":
        """Subtract the right offset from the left offset."""
        if not isinstance(other, Offset):
            return NotImplemented
        unit = self._common_unit(other)
        return Offset(self.value - other.value, unit)


@dataclass(frozen=True)
class Footprint:
    """Describe the earliest and latest samples read relative to an output stamp.

    Parameters
    ----------
    lo, hi : Offset
        First and last offsets read by the operation. Negative values read
        earlier samples and positive values read later ones.

    Raises
    ------
    TypeError
        If either bound is not an Offset.
    ValueError
        If the bounds mix steps and durations or the first exceeds the last.

    Notes
    -----
    Representation invariants

    - The footprint is frozen and shares its two immutable ``Offset`` objects
      with the caller.
    - Nonzero bounds use the same scale. A zero bound works on either scale.
    - The first offset cannot exceed the last. Equal bounds select one point.

    A window may lie entirely before or after its timestamp.

    Examples
    --------
    >>> centred = Footprint(Offset(-3, "H"), Offset(3, "H"))
    >>> centred.hi - centred.lo == Offset(6, "H")
    True
    """

    lo: Offset
    hi: Offset

    def __post_init__(self) -> None:
        if not isinstance(self.lo, Offset) or not isinstance(self.hi, Offset):
            raise TypeError("Footprint bounds lo and hi must both be Offset objects.")
        if (self.hi - self.lo).value < 0:
            raise ValueError("Footprint lo must be less than or equal to hi.")


@dataclass(frozen=True, init=False)
class Availability:
    """Describe when a value can first be computed.

    Parameters
    ----------
    anchor : str, default="always_known"
        Coordinate or event name. Start with an ASCII letter or underscore,
        then use ASCII letters, digits or underscores. The model resolves
        ``self`` to the owning variable. The reserved value ``always_known`` means the
        value is known at every decision point.
    offset : int, Fraction or Offset, default=0
        Signed displacement from the anchor. A positive value means later.
        Supply a numeric value or a previously constructed ``Offset``.
    unit : str or None, default=None
        Duration unit for a numeric offset. Omit when passing an ``Offset``.

    Raises
    ------
    TypeError
        If a field has the wrong type, including a boolean offset.
    ValueError
        If the anchor is invalid, the unit is unsupported or supplied twice,
        or ``always_known`` has a nonzero offset or a unit.

    Notes
    -----
    Representation invariants

    - The instance is frozen. The anchor follows the same name grammar as
      ``parse_available``. The catalogue checks whether it can be referenced.
    - Offset and unit follow the ``Offset`` invariants. Equivalent durations
      on the same anchor have the same equality and hash behaviour.
    - ``always_known`` stands alone. Calling ``Availability()`` declares it
      explicitly. A missing configuration field makes no such declaration.
    - A step count carries no implied conversion to elapsed time.

    Examples
    --------
    >>> earlier = Availability("iteration", -5)
    >>> earlier
    Availability(anchor='iteration', offset=-5, unit=None)
    >>> print(earlier)
    iteration-5
    >>> delay = Availability("t", Fraction(3, 2), "h")
    >>> delay
    Availability(anchor='t', offset=Fraction(5400, 1), unit='s')
    >>> print(delay)
    t+90min
    """

    anchor: str
    offset: int | Fraction
    unit: str | None

    def __init__(
        self,
        anchor: str = "always_known",
        offset: int | Fraction | Offset = 0,
        unit: str | None = None,
    ) -> None:
        validate_anchor_name(anchor)
        if isinstance(offset, Offset):
            if unit is not None:
                raise ValueError("Omit the unit when passing an Offset.")
        else:
            offset = Offset(offset, unit)

        # Check the supplied unit even if normalising a zero erased it.
        if anchor == "always_known" and (offset.value != 0 or unit is not None):
            raise ValueError("always_known cannot have an offset or a unit.")
        object.__setattr__(self, "anchor", anchor)
        object.__setattr__(self, "offset", offset.value)
        object.__setattr__(self, "unit", offset.unit)

    def __str__(self) -> str:
        """Show durations in the largest whole unit or as exact fractional seconds."""
        if self.offset == 0:
            return self.anchor
        if self.unit is None:
            return f"{self.anchor}{self.offset:+d}"

        for unit, seconds in _SECONDS_PER_UNIT.items():
            count = self.offset / seconds
            if count.denominator == 1:
                return f"{self.anchor}{count.numerator:+d}{unit}"

        sign = "+" if self.offset > 0 else "-"
        return f"{self.anchor}{sign}{abs(self.offset)}s"


def parse_available(text: str) -> Availability:
    """Parse an availability expression without looking up a dataset variable.

    Parameters
    ----------
    text : str
        An anchor with an optional signed offset. Steps must be whole numbers.
        Durations can use integers, decimals or fractions followed by a unit.

    Returns
    -------
    Availability
        A normalised offset with the original anchor, including any shorthand.

    Raises
    ------
    TypeError
        If the supplied expression is not a string.
    ValueError
        If the expression is malformed or the offset is invalid.

    Examples
    --------
    >>> print(parse_available("self+0.5H"))
    self+30min
    """
    if not isinstance(text, str):
        raise TypeError("An availability expression must be a string.")
    match = _EXPRESSION.fullmatch(text)
    if match is None:
        raise ValueError(f"Invalid availability expression {text!r}.")

    anchor = match["anchor"]
    if match["sign"] is None:
        return Availability(anchor)
    # The constructor cannot distinguish an explicit +0 from an omitted offset.
    if anchor == "always_known":
        raise ValueError("always_known must stand alone.")

    magnitude = match["magnitude"]
    unit = match["unit"]
    if unit is None:
        if not magnitude.isdecimal():
            raise ValueError(f"A step offset must be a whole number in {text!r}.")
        offset = int(magnitude)
    else:
        # Convert the captured digits directly, avoiding a float round-trip.
        try:
            offset = Fraction(magnitude)
        except ZeroDivisionError:
            raise ValueError(f"Zero denominator in {text!r}.") from None
    return Availability(anchor, -offset if match["sign"] == "-" else offset, unit)


def shift_available(available: Availability, shift: Offset) -> Availability:
    """Move availability earlier or later while keeping the same anchor.

    Parameters
    ----------
    available : Availability
        Original declaration, which remains unchanged.
    shift : Offset
        Signed displacement. Positive values move later, negative values earlier.

    Returns
    -------
    Availability
        The shifted declaration. A value known at every decision point
        remains ``always_known`` under any valid shift.

    Raises
    ------
    TypeError
        If the arguments are not an Availability and an Offset.
    ValueError
        If the shift would combine nonzero steps and a physical duration.

    Examples
    --------
    >>> original = parse_available("time+6H")
    >>> print(shift_available(original, Offset(30, "min")))
    time+390min
    >>> print(shift_available(original, Offset(-6, "H")))
    time
    """
    if not isinstance(available, Availability):
        raise TypeError("available must be an Availability.")
    if not isinstance(shift, Offset):
        raise TypeError("shift must be an Offset.")
    if available.anchor == "always_known":
        return available

    current = Offset(available.offset, available.unit)
    return Availability(available.anchor, current + shift)


def _decision_point(at: Availability | str) -> Availability:
    """Require a point that can be identified without an owning variable."""
    if isinstance(at, str):
        at = parse_available(at)
    if not isinstance(at, Availability):
        raise TypeError("at must be an Availability or an availability expression.")
    if at.anchor in ("self", "always_known"):
        raise ValueError(f"{at.anchor!r} cannot identify a decision point.")
    return at


def is_available_by(
    available: Availability | str | None, at: Availability | str
) -> bool | None:
    """Compare a declaration with an inclusive decision point.

    Parameters
    ----------
    available : Availability, str or None
        When a variable becomes known. None means undeclared.
    at : Availability or str
        An anchor with an optional offset, such as ``iteration+5``.

    Returns
    -------
    bool or None
        True if known by the decision point, False if known later, or None
        if the available information cannot establish the order.

    Raises
    ------
    ValueError
        If an expression is invalid or the decision point uses ``self`` or
        ``always_known`` instead of a coordinate or event.

    Notes
    -----
    This comparison uses only timing. Resolve catalogue references before
    comparing different names for the same coordinate. A bare anchor is
    zero in either steps or seconds.

    Examples
    --------
    >>> is_available_by("time+6H", "time+12H")
    True
    >>> is_available_by("time+6H", "time+3H")
    False
    """
    at = _decision_point(at)
    if available is None:
        return None
    if isinstance(available, str):
        available = parse_available(available)
    if not isinstance(available, Availability):
        raise TypeError("available must be an Availability, an expression or None.")
    if available.anchor == "always_known":
        return True
    if available.anchor != at.anchor:
        return None
    if available.offset != 0 and at.offset != 0 and available.unit != at.unit:
        return None
    return available.offset <= at.offset
