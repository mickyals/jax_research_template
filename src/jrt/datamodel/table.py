"""Tables of discrete items with named attributes."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from . import _display
from .attribute import Attribute, _named, _names, _text


@dataclass(frozen=True)
class Table:
    """Describe a collection of items, with one value per attribute per item.

    Parameters
    ----------
    item : str
        What a single row represents.
    attributes : mapping of str to Attribute
        Properties named locally to this table, in declaration order.
    key : sequence of str or 'index', default='index'
        Use the zero-based row index within a snapshot, or name one or
        more attributes whose values together identify a row. Use
        ('index',) to select an explicit column named 'index'.
    cardinality : int, optional
        Expected number of rows, including zero. Omit when unknown.

    Notes
    -----
    Representation invariants

    - The item description is nonblank. The owned, read-only mapping
      preserves the order of at least one named, frozen attribute.
    - Identity uses the row index within the current snapshot or an
      ordered nonempty tuple of distinct declared names.
    - Cardinality is unknown or a nonnegative integer. Only a scan can
      verify that count and the uniqueness of explicit keys.

    Examples
    --------
    >>> name = Attribute("categorical", meaning="First name")
    >>> people = Table(item="One person", attributes={"name": name})
    >>> people.key, people.values
    ('index', ('name',))
    """

    item: str
    attributes: Mapping[str, Attribute]
    key: tuple[str, ...] | Literal["index"] = "index"
    cardinality: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        _text("item", self.item)
        if self.cardinality is not None:
            if isinstance(self.cardinality, bool) or not isinstance(self.cardinality, int):
                raise TypeError("Table cardinality must be an integer.")
            if self.cardinality < 0:
                raise ValueError("Table cardinality cannot be negative.")
        object.__setattr__(self, "attributes", _named("attributes", self.attributes, Attribute))
        if self.key != "index":
            key = _names("key", self.key)
            for name in key:
                if name not in self.attributes:
                    raise ValueError(f"Undeclared key attribute {name!r}.")
            object.__setattr__(self, "key", key)

    def __repr__(self):
        return (f"Table(item={self.item!r}, attributes={len(self.attributes)}, "
                f"key={self.key!r}, cardinality={self.cardinality!r})")

    def __str__(self):
        return _display.tables([("", self)], html=False)

    def _repr_html_(self):
        """Show identity, counts and the first five attributes in declaration order."""
        return _display.tables([("", self)], html=True)

    @property
    def key_names(self) -> tuple[str, ...]:
        """Return explicit key names in lookup order, empty for the implicit index."""
        return () if self.key == "index" else self.key

    @property
    def values(self) -> tuple[str, ...]:
        """Return non-key attribute names in declaration order."""
        return tuple(name for name in self.attributes if name not in self.key_names)

    @property
    def time_keys(self) -> tuple[str, ...]:
        """Identify the temporal keys that make this table time-varying."""
        return tuple(name for name in self.key_names if self.attributes[name].temporal)
