"""Meanings and comparisons supported by individual values."""

from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from datetime import date, timedelta
from html import escape
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType


def _text(name, value):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be text.")
    if not value.strip():
        raise ValueError(f"{name} cannot be blank.")


def _sequence(name, values):
    if not isinstance(values, (tuple, list)):
        raise TypeError(f"{name} must be a list or tuple.")
    return tuple(values)


def _names(name, values):
    names = _sequence(name, values)
    if not names:
        raise ValueError(f"{name} cannot be empty.")
    for entry in names:
        _text(name, entry)
    if len(set(names)) != len(names):
        raise ValueError(f"{name} contains duplicate names.")
    return names


def _named(name, mapping, expected):
    """Own a mapping and share only validated, immutable declarations."""
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    snapshot = dict(mapping)
    if not snapshot:
        raise ValueError(f"{name} cannot be empty.")
    for key, value in snapshot.items():
        _text(f"{name} key", key)
        if not isinstance(value, expected):
            raise TypeError(f"Invalid declaration for {name} entry {key!r}.")
    return MappingProxyType(snapshot)


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    return isinstance(value, Integral) or isfinite(value)


def _label(value):
    return isinstance(value, (str, bool)) or _finite(value)


@dataclass(frozen=True)
class Attribute:
    """Describe one property independently of its name and role in a dataset.

    Parameters
    ----------
    value_type : str
        'categorical' for equality, 'ordinal' for rank or 'quantitative'
        for numerical differences.
    meaning : str
        What this property represents.
    unit : str, optional
        Unit in the source's vocabulary. No conversion is implied.
    temporal : bool, default=False
        Whether the property denotes time. A table supplies its key role.
    levels : sequence, optional
        Distinct labels, required in rank order for ordinal properties.
        For categories the sequence specifies membership only.
    ordering : str, optional
        'sequential', 'diverging' or 'cyclic' for ordered properties.
    centre : number or label, optional
        Required reference for a diverging order.
    period : number, optional
        Required positive length of a quantitative cycle in the given unit.

    Notes
    -----
    Representation invariants

    - Meaning and any unit are nonblank. The temporal flag is Boolean.
    - Levels form an owned tuple of distinct labels with retained types.
      Ordinal levels have rank order. Quantities have no levels.
    - Categories have no ordering. Only diverging order has a centre.
      Only cyclic quantities have a period, which is finite and positive.

    Examples
    --------
    >>> size = Attribute("ordinal", meaning="Shirt size", levels=["S", "M", "L"])
    >>> size.levels
    ('S', 'M', 'L')
    """

    value_type: str
    _: KW_ONLY
    meaning: str
    unit: str | None = None
    temporal: bool = False
    levels: tuple = ()
    ordering: str | None = None
    centre: Real | str | None = None
    period: Real | None = None
    _level_types: tuple = field(init=False, repr=False)

    def __post_init__(self):
        _text("meaning", self.meaning)
        if self.unit is not None:
            _text("unit", self.unit)
        if not isinstance(self.temporal, bool):
            raise TypeError("temporal must be a boolean.")
        if self.value_type not in ("categorical", "ordinal", "quantitative"):
            raise ValueError(f"Unknown value_type {self.value_type!r}.")
        if self.ordering not in (None, "sequential", "diverging", "cyclic"):
            raise ValueError(f"Unknown ordering {self.ordering!r}.")
        if self.value_type == "categorical" and self.ordering is not None:
            raise ValueError("A categorical attribute has no intrinsic ordering.")

        levels = _sequence("levels", self.levels)
        if self.value_type == "ordinal" and not levels:
            raise ValueError("An ordinal attribute requires levels.")
        if self.value_type == "quantitative" and levels:
            raise ValueError("A quantitative attribute cannot have levels.")
        if not all(_label(level) for level in levels):
            raise ValueError("levels must contain strings, booleans or finite numbers.")
        if len(set(levels)) != len(levels):
            raise ValueError("levels contain duplicate or indistinguishable labels.")
        object.__setattr__(self, "levels", levels)
        object.__setattr__(self, "_level_types", tuple(map(type, levels)))

        if self.ordering == "diverging":
            if self.value_type == "ordinal":
                if not self._has_level(self.centre):
                    raise ValueError("The diverging centre must be a declared level.")
            elif not _finite(self.centre):
                raise ValueError("A diverging quantity requires a finite centre.")
        elif self.centre is not None:
            raise ValueError("Only a diverging order has a centre.")

        if self.value_type == "quantitative" and self.ordering == "cyclic":
            if not _finite(self.period) or self.period <= 0:
                raise ValueError("A cyclic quantity requires a positive finite period.")
        elif self.period is not None:
            raise ValueError("Only a cyclic quantity has a numerical period.")

    def _has_level(self, value):
        return any(type(value) is type(level) and value == level for level in self.levels)

    def _repr_html_(self):
        """Inspect this property independently of its name in a table or field."""
        facts = [("Meaning", self.meaning), ("Type", self.value_type),
                 ("Temporal", self.temporal), ("Unit", self.unit),
                 ("Levels", self.levels or None), ("Ordering", self.ordering),
                 ("Centre", self.centre), ("Period", self.period)]
        rows = "".join(
            f'<tr><th scope="row">{name}</th><td>{escape(str(value))}</td></tr>'
            for name, value in facts if value is not None
        )
        return f"<table><tbody>{rows}</tbody></table>"

    def check(self, value) -> bool:
        """Check one observed value without casting it.

        Returns
        -------
        bool
            True if the value satisfies the declaration.

        Raises
        ------
        ValueError
            If a label is invalid or the value cannot represent the declared
            quantity. Temporal quantities also admit dates and durations.
        """
        if self.value_type == "quantitative":
            temporal_value = self.temporal and isinstance(value, (date, timedelta))
            if not temporal_value and not _finite(value):
                raise ValueError(f"Expected a finite quantitative value, got {value!r}.")
        elif not _label(value) or (self.levels and not self._has_level(value)):
            raise ValueError(f"Invalid label {value!r} for {self.meaning} (levels {self.levels!r}).")
        return True
