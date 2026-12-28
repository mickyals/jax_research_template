"""Uniform sampling grids, measured fields and position-only geometry."""

from collections.abc import Iterable, Iterator, Mapping, Set
from dataclasses import dataclass, field
from itertools import pairwise
from numbers import Integral, Real
from types import MappingProxyType

from .attribute import Attribute, _finite, _named, _names, _sequence, _text


def _coordinates(name, values, size):
    coordinates = _sequence(name, values)
    if len(coordinates) != size or not all(map(_finite, coordinates)):
        raise ValueError(f"{name} requires {size} finite coordinates.")
    return coordinates


def _pairs(name, pairs):
    pairs = tuple(_sequence(name, pair) for pair in _sequence(name, pairs))
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError(f"{name} requires pairs.")
    return pairs


@dataclass(frozen=True)
class Grid:
    """Locate point samples on a uniform grid in a shared coordinate frame.

    Parameters
    ----------
    axes : sequence of (name, length) pairs
        Distinct directions with positive lengths in logical indexing order.
    origin, step : sequences of numbers
        First sample position and signed nonzero spacing along each axis.
    frame : str
        Coordinate system identifier supplied by the researcher.
    unit : str
        Shared spatial unit of the origin and step.

    Notes
    -----
    Representation invariants

    - The ordered axes, origin and step are owned tuples of equal nonzero
      length. Axis names are distinct and lengths are positive integers.
      Origins and steps are finite. Steps may be negative but never zero.
    - The frame and unit are nonblank. For an in-bounds integer index i,
      coordinate k is origin[k] + step[k] * i[k] in that unit. Neighbours
      differ by one axial step without wraparound.

    Examples
    --------
    >>> grid = Grid.uniform(axes=[("east", 2), ("north", 3)], origin=(0, 0),
    ...                     step=(10, 20), frame="harbour", unit="m")
    >>> grid.position((1, 2))
    (10, 40)
    """

    axes: tuple[tuple[str, int], ...]
    origin: tuple[Real, ...]
    step: tuple[Real, ...]
    frame: str
    unit: str

    def __post_init__(self):
        _text("frame", self.frame)
        _text("unit", self.unit)
        axes = _pairs("axes", self.axes)
        _names("axes", [name for name, _ in axes])
        for name, length in axes:
            if isinstance(length, bool) or not isinstance(length, int) or length < 1:
                raise ValueError(f"Axis {name!r} needs a positive integer length.")
        origin = _coordinates("origin", self.origin, len(axes))
        step = _coordinates("step", self.step, len(axes))
        if 0 in step:
            raise ValueError("A grid step cannot be zero.")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "step", step)

    @classmethod
    def uniform(cls, *, axes, origin, step, frame, unit) -> "Grid":
        """Construct a grid with constant spacing in each direction."""
        return cls(axes, origin, step, frame, unit)

    @property
    def shape(self) -> tuple[int, ...]:
        """Return sample counts in axis order."""
        return tuple(length for _, length in self.axes)

    def _index(self, index):
        if not isinstance(index, tuple) or len(index) != len(self.axes):
            raise IndexError(f"Expected a tuple of {len(self.axes)} indices.")
        for i, (axis, length) in zip(index, self.axes):
            if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < length:
                raise IndexError(f"Invalid {axis} index {i!r}.")
        return tuple(map(int, index))

    def position(self, index: tuple[int, ...]) -> tuple:
        """Return physical coordinates for an in-bounds integer index."""
        return tuple(x + i * dx for x, i, dx in zip(self.origin, self._index(index), self.step))

    def neighbours(self, index: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
        """Yield indices differing by one step along exactly one axis."""
        index = self._index(index)
        for k, length in enumerate(self.shape):
            for adjacent in (index[k] - 1, index[k] + 1):
                if 0 <= adjacent < length:
                    yield (*index[:k], adjacent, *index[k + 1:])


@dataclass(frozen=True)
class Field:
    """Associate measurements of a continuous phenomenon with grid positions.

    Parameters
    ----------
    grid : Grid
        Sampling locations common to all measurements.
    attributes : mapping of str to Attribute
        Scalar values recorded at each sample position.
    vectors : mapping, optional
        A vector name maps to ordered (axis, attribute) pairs. Components
        must be distinct numerical measurements with matching unit declarations.

    Notes
    -----
    Representation invariants

    - The field shares a frozen grid and owns read-only mappings of named
      attributes and vectors. A vector name cannot shadow a measurement.
    - Each vector owns at least two ordered component pairs. Directions
      are distinct grid axes. Components are distinct quantitative
      attributes with matching units. Shape checks require bound arrays.
    """

    grid: Grid
    attributes: Mapping[str, Attribute]
    vectors: Mapping[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.grid, Grid):
            raise TypeError("A field needs a Grid.")
        attributes = _named("attributes", self.attributes, Attribute)
        if not isinstance(self.vectors, Mapping):
            raise TypeError("vectors must be a mapping.")
        axes = {name for name, _ in self.grid.axes}
        vectors = {}
        for name, components in self.vectors.items():
            _text("vector name", name)
            if name in attributes:
                raise ValueError(f"Vector {name!r} conflicts with a measured attribute.")
            pairs = _pairs(f"vector {name!r}", components)
            if len(pairs) < 2:
                raise ValueError(f"Vector {name!r} needs at least two components.")
            _names("vector directions", [axis for axis, _ in pairs])
            _names("vector components", [key for _, key in pairs])
            for axis, key in pairs:
                if axis not in axes:
                    raise ValueError(f"Unknown vector direction {axis!r}.")
                if key not in attributes or attributes[key].value_type != "quantitative":
                    raise ValueError(f"Expected quantitative vector component {key!r}.")
            if len({attributes[key].unit for _, key in pairs}) != 1:
                raise ValueError(f"Vector {name!r} has inconsistent component units.")
            vectors[name] = pairs
        object.__setattr__(self, "attributes", attributes)
        object.__setattr__(self, "vectors", MappingProxyType(vectors))


@dataclass(frozen=True)
class Geometry:
    """Describe one open polyline using positions alone.

    Parameters
    ----------
    kind : str
        'polyline' connects consecutive vertices in the supplied order.
    coordinates : sequence of str
        Distinct coordinate names in position order.
    frame, unit : str
        Coordinate system identifier and common unit.

    Notes
    -----
    Representation invariants

    The sole kind is an open polyline. The owned coordinate tuple contains
    distinct nonblank names in vertex order. The frame and unit are
    nonblank. Observed vertices are supplied separately.
    """

    kind: str
    coordinates: tuple[str, ...]
    frame: str
    unit: str

    def __post_init__(self):
        if self.kind != "polyline":
            raise ValueError("Supported geometry kind is 'polyline'.")
        _text("frame", self.frame)
        _text("unit", self.unit)
        object.__setattr__(self, "coordinates", _names("coordinates", self.coordinates))


@dataclass(frozen=True, eq=False)
class BoundGeometry:
    """Read positions from a borrowed, repeatable vertex sequence.

    Notes
    -----
    Representation invariants

    The binding borrows the iterable and stores no iterator state.
    The caller preserves vertex order. A complete check requires at least
    two finite positions, each matching the declared coordinate count.
    """

    name: str
    description: Geometry
    _points: Iterable = field(repr=False)

    def __post_init__(self):
        if (isinstance(self._points, (Iterator, Mapping, Set, str, bytes))
                or not isinstance(self._points, Iterable)):
            raise TypeError(f"{self.name} needs a repeatable ordered sequence of positions.")

    def positions(self) -> Iterator[tuple]:
        """Yield finite positions with the declared number of coordinates."""
        size = len(self.description.coordinates)
        count = 0
        for count, point in enumerate(self._points, start=1):
            yield _coordinates(f"{self.name} vertex {count - 1}", point, size)
        if count < 2:
            raise ValueError(f"{self.name} needs at least two vertices.")

    def check(self) -> None:
        """Check all positions and require enough vertices to form a line."""
        for _ in self.positions():
            pass

    def segments(self) -> Iterator[tuple[tuple, tuple]]:
        """Yield ordered pairs of successive positions without closing the line."""
        return pairwise(self.positions())


@dataclass(frozen=True, eq=False)
class BoundField:
    """Access borrowed arrays indexed in the declared grid order.

    Notes
    -----
    Representation invariants

    The binding retains a mapping owned by the caller and a frozen field.
    Sample and vector reads follow the declaration's axis and component
    order. Only a full check verifies every branch of each required array.
    """

    name: str
    description: Field
    _arrays: Mapping = field(repr=False)

    def __post_init__(self):
        if not isinstance(self._arrays, Mapping):
            raise TypeError(f"{self.name} needs arrays by attribute name.")

    def _array(self, name):
        if name not in self._arrays:
            raise ValueError(f"{self.name} lacks array {name!r}.")
        return self._arrays[name]

    def _value(self, name, index, value):
        try:
            self.description.attributes[name].check(value)
        except ValueError as error:
            raise ValueError(f"{self.name}.{name} at {index}: {error}") from error
        return value

    def _read(self, name, index):
        value = self._array(name)
        try:
            for i in index:
                value = value[i]
        except (TypeError, IndexError, KeyError) as error:
            raise ValueError(f"{self.name}.{name} has no sample at {index}.") from error
        return self._value(name, index, value)

    def sample(self, index: tuple[int, ...]) -> dict:
        """Return a fresh mapping of the measurements at a sample index."""
        index = self.description.grid._index(index)
        return {name: self._read(name, index) for name in self.description.attributes}

    def vector(self, name: str, index: tuple[int, ...]) -> tuple:
        """Return the named vector components in the declared basis order."""
        index = self.description.grid._index(index)
        return tuple(self._read(key, index) for _, key in self.description.vectors[name])

    def check(self) -> None:
        """Verify the shape of every branch and the value at every sample."""
        shape = self.description.grid.shape

        def walk(name, values, index):
            if len(index) == len(shape):
                self._value(name, index, values)
                return
            if (isinstance(values, (str, bytes, Mapping)) or not hasattr(values, "__len__")
                    or len(values) != shape[len(index)]):
                raise ValueError(f"{self.name}.{name} expected shape {shape}, mismatch at {index}.")
            for i in range(len(values)):
                walk(name, values[i], (*index, i))

        for name in self.description.attributes:
            walk(name, self._array(name), ())
