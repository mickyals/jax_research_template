"""Describe the meaning and structural role of a dataset variable."""

import re
from dataclasses import dataclass, fields
from enum import IntEnum, StrEnum
from math import isfinite

from .availability import Availability, parse_available


class ValueType(StrEnum):
    """Classify values by the comparisons they support.

    Categories distinguish groups. Ordinal values also admit an ordering.
    Quantitative values have meaningful numerical differences. A hurricane
    category can be ordinal even when stored as an integer.

    Examples
    --------
    >>> ValueType("ordinal") is ValueType.ORDINAL
    True
    """

    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"
    QUANTITATIVE = "quantitative"


class StructuralRole(StrEnum):
    """Describe how a variable relates to an item in the dataset.

    An identifier names an entity, a position locates it in space or time,
    and an attribute describes an observed or derived property. The item set
    declares its key separately. Latitude remains a position even when it
    helps identify a grid cell.

    Examples
    --------
    >>> str(StructuralRole.POSITION)
    'position'
    """

    IDENTIFIER = "identifier"
    POSITION = "position"
    ATTRIBUTE = "attribute"


class Scale(StrEnum):
    """Choose the default mapping from ordered values to colours."""

    SEQUENTIAL = "sequential"
    DIVERGING = "diverging"
    CYCLIC = "cyclic"


class Missing(StrEnum):
    """Describe whether a missing observation is unexpected, unknown or inapplicable."""

    NONE = "none"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


def dtype_family(dtype: str | None) -> str | None:
    """Classify a declared dtype without importing an array backend.

    Parameters
    ----------
    dtype : str or None
        A type name such as ``"Int64"``, ``"complex128"`` or ``"datetime64[ns]"``.

    Returns
    -------
    str or None
        The family used for compatibility checks. Unknown and omitted
        declarations return None. Precision and time resolution stay in
        the original dtype string.

    Raises
    ------
    TypeError
        If a supplied dtype is neither text nor None.
    """
    if dtype is None:
        return None
    if not isinstance(dtype, str):
        raise TypeError("dtype must be a string or None.")
    name = dtype.lower()
    if name in ("str", "string", "category", "object"):
        return "text"
    if name in ("bool", "boolean"):
        return "bool"
    time = re.fullmatch(r"(datetime|timedelta)(?:64)?(?:\[.+\])?", name)
    if time:
        return time[1]
    numeric = re.fullmatch(r"(float|bfloat|int|uint|complex)[0-9]*", name)
    if numeric:
        return {"uint": "int", "bfloat": "float"}.get(numeric[1], numeric[1])
    return None


_Interval = tuple[float | None, float | None]
_RangeInput = _Interval | list[float | None]
_Label = str | int | float | bool
_Labels = tuple[_Label, ...]
_LabelInput = _Labels | list[_Label]


def _check_text(field: str, value: str) -> None:
    """Require nonblank text without changing the researcher's spelling."""
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string.")
    if not value.strip():
        raise ValueError(f"{field} cannot be blank.")


def _optional_float(field: str, value: float | None) -> float | None:
    """Preserve an omitted value or store a finite number without rounding."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number or None.")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{field} is too large for a float.") from None
    if not isfinite(number):
        raise ValueError(f"{field} must be finite.")
    if number != value:
        raise ValueError(f"{field} value {value} cannot be stored exactly as a float.")
    return 0.0 if number == 0 else number


def _normalise_range(
    field: str, interval: _RangeInput | None, bounds: _Interval | None = None
) -> _Interval | None:
    """Copy an ordered pair and check both endpoints against any physical limits."""
    if interval is None:
        return None
    if not isinstance(interval, (list, tuple)):
        raise TypeError(f"{field} must be a list or tuple of two endpoints.")
    if len(interval) != 2:
        raise ValueError(f"{field} must have exactly two endpoints.")

    low = _optional_float(f"{field} lower endpoint", interval[0])
    high = _optional_float(f"{field} upper endpoint", interval[1])
    if low is not None and high is not None and low > high:
        raise ValueError(f"{field} lower endpoint {low} exceeds upper endpoint {high}.")

    if bounds is not None:
        minimum, maximum = bounds
        # Even a single declared endpoint must satisfy both physical limits.
        for value in (low, high):
            if value is None:
                continue
            if (minimum is not None and value < minimum) or (
                maximum is not None and value > maximum
            ):
                raise ValueError(f"{field} endpoint {value} is outside bounds {bounds}.")
    return low, high


def _labels(field: str, values: _LabelInput) -> _Labels:
    """Preserve the supplied sequence while checking membership for duplicates."""
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{field} must be a list or tuple of labels.")
    if not values:
        raise ValueError(f"{field} cannot be empty.")

    # Preserve label types, but reject pairs that collide in a Python lookup.
    seen = set()
    labels = []
    for label in values:
        if isinstance(label, (IntEnum, StrEnum)):
            label = label.value
        if not isinstance(label, (str, int, float, bool)):
            raise TypeError(f"{field} labels must be strings, numbers or booleans.")
        if isinstance(label, float) and not isfinite(label):
            raise ValueError(f"{field} labels must be finite.")
        if label in seen:
            raise ValueError(f"{field} contains duplicate label {label!r}.")
        seen.add(label)
        labels.append(0.0 if isinstance(label, float) and label == 0 else label)
    return tuple(labels)


def _normalise_categories(
    value_type: ValueType,
    categories: _LabelInput | None,
    order: str | _LabelInput | None,
) -> tuple[_Labels | None, str | _Labels | None]:
    """Resolve declared labels without consulting any observed data."""
    if value_type is ValueType.QUANTITATIVE:
        if categories is not None or order is not None:
            raise ValueError("Quantitative variables cannot declare categories or order.")
        return None, None
    if value_type is ValueType.ORDINAL and order is None:
        raise ValueError("An ordinal variable requires an order.")

    labels = None if categories is None else _labels("categories", categories)
    if order is None:
        return labels, None

    if isinstance(order, str):
        if order not in ("ascending", "descending"):
            raise ValueError("order must be 'ascending', 'descending' or a label sequence.")
        # Retain the direction even when a later reader must discover the labels.
        if labels is not None:
            try:
                labels = tuple(sorted(labels, reverse=order == "descending"))
            except TypeError:
                raise TypeError("These categories require an explicit order.") from None
        return labels, order

    sequence = _labels("order", order)
    if labels is not None:
        # Python considers True == 1, but changing a label's type changes its encoding.
        declared = {(type(label), label) for label in labels}
        ordered = {(type(label), label) for label in sequence}
        if ordered != declared:
            raise ValueError("Explicit order must contain exactly the declared categories.")
    return sequence, sequence


def _check_scale(
    value_type: ValueType,
    is_complex: bool,
    scale: Scale | None,
    data_anchor: float | None,
    display_anchor: float | None,
    period: float | None,
) -> None:
    """Check colour and normalisation metadata independently of time anchors."""
    if value_type is ValueType.CATEGORICAL or is_complex:
        if scale is not None or data_anchor is not None or display_anchor is not None:
            raise ValueError(
                "Categorical and complex values cannot declare scale, data_anchor "
                "or display_anchor."
            )
    if scale is Scale.DIVERGING and display_anchor is None:
        raise ValueError("A diverging scale requires display_anchor.")
    if scale is Scale.CYCLIC and period is None:
        raise ValueError("A cyclic scale requires period.")


def _normalise_availability(
    is_anchor: bool, available: str | Availability | None
) -> str | None:
    """Check timing locally. Only the catalogue can resolve named references."""
    if not isinstance(is_anchor, bool):
        raise TypeError("is_anchor must be a boolean.")
    if available is None:
        if is_anchor:
            raise ValueError("An anchor must declare available.")
        return None
    if isinstance(available, str):
        try:
            available = parse_available(available)
        except ValueError as error:
            raise ValueError(f"available: {error}") from error
    if not isinstance(available, Availability):
        raise TypeError("available must be an expression, an Availability or None.")
    return str(available)


def _source_names(names: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    """Snapshot source names in the order used by the derivation."""
    if names is None:
        return ()
    if not isinstance(names, (list, tuple)):
        raise TypeError("derived_from must be a list or tuple of variable names.")
    for name in names:
        _check_text("derived_from", name)
    return tuple(names)


@dataclass(frozen=True, init=False, eq=False)
class Spec:
    """Describe one variable independently of its experimental use.

    Parameters
    ----------
    value_type : ValueType or str
        How to interpret values, such as ``"quantitative"``.
    structural_role : StructuralRole or str
        How the variable relates to an item, such as ``"position"``.
    unit : str or None, default=None
        Declared unit, such as ``"m s-1"``. Use ``"1"`` for a dimensionless ratio.
    dtype : str or None, default=None
        Declared data type, such as ``"float32"``.
    bounds : list, tuple or None, default=None
        Inclusive physical limits in the variable's unit.
    data_range : list, tuple or None, default=None
        Reference interval for normalisation.
    display_range : list, tuple or None, default=None
        Preferred interval for plotting.
    categories : list, tuple or None, default=None
        Permitted labels for categorical or ordinal values.
    order : str, list, tuple or None, default=None
        Explicit label sequence, ``"ascending"`` or ``"descending"``. Required
        for ordinal variables and optional for categorical variables.
    period : int, float or None, default=None
        Length of one complete cycle in the variable's unit. Omit when no
        cycle is declared.
    scale : Scale, str or None, default=None
        Preferred colour scale. See ``effective_scale`` for the default.
    data_anchor, display_anchor : int, float or None, default=None
        Independent centres for normalisation and colour in the variable's unit.
    is_anchor : bool, default=False
        Allow other variables to refer to this variable in their timing.
    available : str, Availability or None, default=None
        When the value becomes known. Omission leaves timing undeclared.
        Required when ``is_anchor`` is true.
    missing : Missing, str or None, default="none"
        Meaning of an absent observation. Independent of its availability.
        Passing None selects the default.
    derived_from : list or tuple of str, optional
        Names of source variables in calculation order.
    derivation : str, optional
        Description of the calculation. Stored as text and never executed.
    long_name, standard_name, symbol : str, optional
        Readable label, vocabulary name and mathematical symbol.
    references : str, optional
        Foreign key in the form ``item_set_or_model.variable``.
    tz, fmt : str, optional
        Time zone and parsing format for time values.
    meta : str, optional
        Free-text notes about this variable.

    Raises
    ------
    TypeError
        If a field has the wrong type or the labels cannot be sorted together.
    ValueError
        If an enum value is unknown, a unit or dtype is blank, or a range
        has the wrong length, is reversed or exceeds the physical bounds.
        Numeric endpoints must be exactly representable as finite floats.
        Invalid or conflicting category declarations also raise this error.
        A period must be positive, finite and restricted to quantitative values.
        Scale, anchor, reference and timing declarations must be consistent.

    Notes
    -----
    Representation invariants

    - A spec is frozen. Construction leaves caller-owned lists unchanged and
      stores sequences as tuples. Later edits to the lists cannot affect it.
    - The two required fields are enum members. A declared unit or dtype is
      a nonblank string with its original spelling.
    - Ranges are ordered pairs of finite floats with None for an open side.
      Each data and display endpoint respects the declared physical bounds.
    - Numeric zeros have one spelling within a scalar type. Equality and
      hashing distinguish the scalar types of labels in different specs.
      A vocabulary rejects labels that collide under Python equality.
    - Declared categories are nonempty and unique. An explicit order supplies
      exactly those labels and their types. A sorting direction can remain
      pending when categories are unknown.
    - Ordinal variables require an order. Categorical variables may omit it.
      Quantitative variables have neither categories nor an order.
    - A declared period is a positive finite float on a quantitative variable.
      It describes wrapping independently of bounds and presentation.
    - A recognised complex dtype requires a quantitative variable.
    - A diverging scale has a display anchor. A cyclic scale has a period.
      Categorical and complex values have no scale or numerical anchors.
    - An availability anchor has explicit timing. Timing is canonical text
      or None. Named references are resolved later by the catalogue.
    - Missingness is always explicit. Source names form an immutable tuple.
      Descriptive metadata is text. Construction never reads the data.

    Examples
    --------
    >>> latitude = Spec(value_type="quantitative", structural_role="position")
    >>> latitude.value_type is ValueType.QUANTITATIVE
    True
    >>> latitude == Spec(ValueType.QUANTITATIVE, StructuralRole.POSITION)
    True
    >>> wind = Spec("quantitative", "attribute", unit="m s-1", dtype="float32")
    >>> wind.unit, wind.dtype
    ('m s-1', 'float32')
    >>> temperature = Spec("quantitative", "attribute", unit="K", bounds=[0, None])
    >>> temperature.bounds
    (0.0, None)
    >>> severity = Spec("ordinal", "attribute", order=["low", "moderate", "high"])
    >>> severity.categories
    ('low', 'moderate', 'high')
    >>> longitude = Spec("quantitative", "position", unit="degrees_east", period=360)
    >>> longitude.period
    360.0
    >>> report = Spec("quantitative", "attribute", available="t+60min", missing="unknown")
    >>> report.available
    't+1H'
    >>> report
    Spec(value_type='quantitative', structural_role='attribute', is_anchor=False, available='t+1H', missing='unknown')
    >>> Spec(**report.to_dict()) == report
    True
    """

    value_type: ValueType
    structural_role: StructuralRole
    unit: str | None
    dtype: str | None
    bounds: _Interval | None
    data_range: _Interval | None
    display_range: _Interval | None
    categories: _Labels | None
    order: str | _Labels | None
    period: float | None
    scale: Scale | None
    data_anchor: float | None
    display_anchor: float | None
    is_anchor: bool
    available: str | None
    missing: Missing
    derived_from: tuple[str, ...]
    derivation: str | None
    long_name: str | None
    standard_name: str | None
    symbol: str | None
    references: str | None
    tz: str | None
    fmt: str | None
    meta: str | None

    def __init__(
        self,
        value_type: ValueType | str,
        structural_role: StructuralRole | str,
        unit: str | None = None,
        dtype: str | None = None,
        bounds: _RangeInput | None = None,
        data_range: _RangeInput | None = None,
        display_range: _RangeInput | None = None,
        categories: _LabelInput | None = None,
        order: str | _LabelInput | None = None,
        period: float | None = None,
        scale: Scale | str | None = None,
        data_anchor: float | None = None,
        display_anchor: float | None = None,
        is_anchor: bool = False,
        available: str | Availability | None = None,
        missing: Missing | str | None = Missing.NONE,
        derived_from: list[str] | tuple[str, ...] | None = None,
        derivation: str | None = None,
        long_name: str | None = None,
        standard_name: str | None = None,
        symbol: str | None = None,
        references: str | None = None,
        tz: str | None = None,
        fmt: str | None = None,
        meta: str | None = None,
    ) -> None:
        # StrEnum members are strings, so both input forms follow the same path.
        if not isinstance(value_type, str):
            raise TypeError("value_type must be a ValueType or string.")
        if not isinstance(structural_role, str):
            raise TypeError("structural_role must be a StructuralRole or string.")

        value_type = ValueType(value_type)
        structural_role = StructuralRole(structural_role)

        text_fields = {
            "unit": unit, "dtype": dtype, "derivation": derivation,
            "long_name": long_name, "standard_name": standard_name, "symbol": symbol,
            "references": references, "tz": tz, "fmt": fmt, "meta": meta,
        }
        for field, value in text_fields.items():
            if value is not None:
                _check_text(field, value)
        is_complex = dtype_family(dtype) == "complex"
        if is_complex and value_type is not ValueType.QUANTITATIVE:
            raise ValueError("A complex dtype requires a quantitative variable.")
        if references is not None:
            parts = references.split(".")
            if len(parts) != 2 or not all(part.strip() for part in parts):
                raise ValueError("references must have the form item_set_or_model.variable.")
        derived_from = _source_names(derived_from)

        bounds = _normalise_range("bounds", bounds)
        data_range = _normalise_range("data_range", data_range, bounds)
        display_range = _normalise_range("display_range", display_range, bounds)
        categories, order = _normalise_categories(value_type, categories, order)
        period = _optional_float("period", period)
        if period is not None:
            if value_type is not ValueType.QUANTITATIVE:
                raise ValueError("period is only valid for quantitative variables.")
            if period <= 0:
                raise ValueError("period must be positive.")

        if scale is not None:
            if not isinstance(scale, str):
                raise TypeError("scale must be a Scale, string or None.")
            try:
                scale = Scale(scale)
            except ValueError:
                raise ValueError(f"Unknown colour scale {scale!r}.") from None
        data_anchor = _optional_float("data_anchor", data_anchor)
        display_anchor = _optional_float("display_anchor", display_anchor)
        _check_scale(value_type, is_complex, scale, data_anchor, display_anchor, period)

        available = _normalise_availability(is_anchor, available)
        if missing is None:
            missing = Missing.NONE
        _check_text("missing", missing)
        try:
            missing = Missing(missing)
        except ValueError:
            raise ValueError(f"Unknown missing declaration {missing!r}.") from None

        # Commit the validated snapshot only after all cross-field checks pass.
        object.__setattr__(self, "value_type", value_type)
        object.__setattr__(self, "structural_role", structural_role)
        for field, value in text_fields.items():
            object.__setattr__(self, field, value)
        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "data_range", data_range)
        object.__setattr__(self, "display_range", display_range)
        object.__setattr__(self, "categories", categories)
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "period", period)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "data_anchor", data_anchor)
        object.__setattr__(self, "display_anchor", display_anchor)
        object.__setattr__(self, "is_anchor", is_anchor)
        object.__setattr__(self, "available", available)
        object.__setattr__(self, "missing", missing)
        object.__setattr__(self, "derived_from", derived_from)

    def _identity(self) -> tuple:
        """Include label types because Python considers True, 1 and 1.0 equal."""
        # Explicit order supplies categories, so one type sequence covers both.
        values = tuple(getattr(self, field.name) for field in fields(self))
        label_types = tuple(type(label) for label in self.categories or ())
        return values, label_types

    def __eq__(self, other: object) -> bool:
        """Compare the complete normalised declarations, including label types."""
        if type(other) is not type(self):
            return NotImplemented
        return self._identity() == other._identity()

    def __hash__(self) -> int:
        """Use the same declaration identity for Python sets and mappings."""
        return hash(self._identity())

    def __repr__(self) -> str:
        """Show the variable's configuration without unused optional fields."""
        args = ", ".join(f"{key}={value!r}" for key, value in self.to_dict().items())
        return f"Spec({args})"

    @property
    def is_complex(self) -> bool:
        """Whether the declared dtype belongs to the complex family."""
        return dtype_family(self.dtype) == "complex"

    @property
    def effective_scale(self) -> Scale | None:
        """Return the preferred scale or the default for the value type."""
        if self.value_type is ValueType.CATEGORICAL or self.is_complex:
            return None
        return self.scale or Scale.SEQUENTIAL

    @property
    def anchor_name(self) -> str | None:
        """Return the unresolved timing name, including shorthand, or None."""
        return None if self.available is None else parse_available(self.available).anchor

    def to_dict(self) -> dict[str, object]:
        """Export one variable as a fresh configuration mapping.

        Returns
        -------
        dict
            Plain strings and lists replace enums and tuples. Undeclared
            fields and empty source lists are omitted. Zero, False and the
            explicit missing-value policy survive a round trip.
        """
        result = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None or value == ():
                continue
            if isinstance(value, (StrEnum, IntEnum)):
                value = value.value
            elif isinstance(value, tuple):
                value = [
                    item.value if isinstance(item, (StrEnum, IntEnum)) else item
                    for item in value
                ]
            result[field.name] = value
        return result
