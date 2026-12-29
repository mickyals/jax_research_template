"""Tables of discrete items with named attributes."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from . import _display
from .attribute import Attribute, _length, _named, _names, _text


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
        more scalar attributes whose values together identify a row. Use
        ('index',) to select an explicit column named 'index'.
    cardinality : int, optional
        Expected number of rows, including zero. Omit when unknown.
    dimensions : mapping of str to int, optional
        Named component counts shared by the attributes of one item.
        Use dict(grid.axes) to reuse a grid's names and lengths.

    Notes
    -----
    Representation invariants

    - The item description is nonblank. The owned, read-only mapping
      preserves the order of at least one named, frozen attribute.
    - The owned, read-only dimensions have positive integer lengths.
      Each attribute axis resolves by name in this table.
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
    dimensions: Mapping[str, int] = field(default_factory=dict, kw_only=True)

    def __post_init__(self):
        _text("item", self.item)
        if self.cardinality is not None:
            if isinstance(self.cardinality, bool) or not isinstance(self.cardinality, int):
                raise TypeError("Table cardinality must be an integer.")
            if self.cardinality < 0:
                raise ValueError("Table cardinality cannot be negative.")
        object.__setattr__(self, "attributes", _named("attributes", self.attributes, Attribute))
        if not isinstance(self.dimensions, Mapping):
            raise TypeError("dimensions must be a mapping.")
        dimensions = dict(self.dimensions)
        for axis, length in dimensions.items():
            _text("dimension name", axis)
            _length(axis, length)
        object.__setattr__(self, "dimensions", MappingProxyType(dimensions))
        for name, attribute in self.attributes.items():
            if attribute.axes:
                self.attribute_shape(name)
        if self.key != "index":
            key = _names("key", self.key)
            for name in key:
                if name not in self.attributes:
                    raise ValueError(f"Undeclared key attribute {name!r}.")
                if self.attributes[name].axes:
                    raise ValueError(f"Key attribute {name!r} must be scalar.")
            object.__setattr__(self, "key", key)

    def __repr__(self):
        return (f"Table(item={self.item!r}, attributes={len(self.attributes)}, "
                f"key={self.key!r}, cardinality={self.cardinality!r})")

    def __str__(self):
        return _display.tables([("", self)], html=False)

    def _repr_html_(self):
        """Show identity, counts and the first five attributes in declaration order."""
        return _display.tables([("", self)], html=True)

    def attribute_shape(self, name: str) -> tuple[int, ...]:
        """Return one item's shape in the attribute's axis order, () for a scalar."""
        try:
            return self.attributes[name]._shape(self.dimensions)
        except ValueError as error:
            raise ValueError(f"Attribute {name!r}: {error}") from error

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
