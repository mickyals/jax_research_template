"""Reindex named scalar measurements without changing the items that own them."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from jrt.datamodel import Grid, Table
from jrt.datamodel.access import BoundTable
from jrt.datamodel.attribute import _names


def grid(axes, channels):
    """Defer the grid view until a reader supplies the source and position maps.

    Parameters
    ----------
    axes : sequence of str
        Two distinct grid axes in array order.
    channels : sequence of str
        Distinct input channels in the requested order.

    Returns
    -------
    callable
        Call with (source, grid, positions) to construct a GridView.
    """
    axes = _names("axes", axes)
    channels = _names("channels", channels)
    if len(axes) != 2:
        raise ValueError("Supply two grid axes.")

    def resolve(source, grid, positions=None):
        if not isinstance(grid, Grid) or tuple(name for name, _ in grid.axes) != axes:
            raise ValueError(f"Expected grid axes {axes!r} in this order.")
        if not isinstance(positions, Mapping) or positions.keys() != set(channels):
            raise ValueError(f"Supply a position map for grid channels {channels!r}.")
        return GridView(source, grid, {name: positions[name] for name in channels})

    return resolve


def _channel(source, grid, channel, positions, used):
    """Check pairs before reducing them to a lookup, then order by destination."""
    if isinstance(positions, Mapping):
        pairs = positions.items()
    elif isinstance(positions, (list, tuple)):
        pairs = positions
    else:
        raise ValueError(f"Supply a position map for {channel!r}.")
    lookup = {}
    component = None
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"Expected (index, name) pairs for {channel!r}.")
        index, name = pair
        try:
            grid.position(index)
        except IndexError as error:
            raise ValueError(f"Invalid position {index!r} for {channel!r}.") from error
        if index in lookup:
            raise ValueError(f"Duplicate position {index} for {channel!r}.")
        if not isinstance(name, str) or name not in source.attributes:
            raise ValueError(f"Unknown source attribute {name!r} at {channel!r} {index}.")
        if name in used:
            raise ValueError(f"Repeated source attribute {name!r} at {channel!r} {index}.")
        attribute = source.attributes[name]
        if name in source.key_names or attribute.axes:
            raise ValueError(f"Expected a scalar non-key attribute, got {name!r}.")
        if component is not None and attribute != component:
            raise ValueError(f"Inconsistent declarations for {channel!r} at {index}, {name!r}.")
        component = attribute
        used.add(name)
        lookup[index] = name
    ordered = {}
    height, width = grid.shape
    for i in range(height):
        for j in range(width):
            if (i, j) not in lookup:
                raise ValueError(f"Missing position {(i, j)} for {channel!r}.")
            ordered[i, j] = lookup[i, j]
    axes = tuple(name for name, _ in grid.axes)
    return MappingProxyType(ordered), replace(component, axes=axes)


@dataclass(frozen=True)
class GridView:
    """Group named scalar attributes into two-dimensional arrays on the same items.

    Parameters
    ----------
    source : Table
        The native declaration. Keys and ungrouped attributes pass through.
    grid : Grid
        The two destination axes in indexing order, with their coordinate frame.
    positions : mapping
        Each channel name maps zero-based (i, j) indices to source column
        names. Supply a mapping or a list of (index, name) pairs per channel.
        Use pairs to detect repeated positions before dictionary construction.

    Notes
    -----
    The owned, read-only maps cover every grid position once per channel.
    A source column can appear only once and each channel has one common
    scalar declaration. The destination table preserves item identity and
    cardinality. Inspect the declarations and maps without opening a source.
    The researcher supplies the correspondence and its scientific meaning.
    """

    source: Table
    grid: Grid
    positions: Mapping = field(repr=False)
    channels: tuple[str, ...] = field(init=False)
    destination: Table = field(init=False)

    def __post_init__(self):
        if not isinstance(self.source, Table):
            raise TypeError("A grid view needs a source Table.")
        if not isinstance(self.grid, Grid) or len(self.grid.axes) != 2:
            raise ValueError("A grid view needs a two-dimensional Grid.")
        if not isinstance(self.positions, Mapping) or not self.positions:
            raise ValueError("Supply a position map for each grid channel.")
        dimensions = dict(self.source.dimensions)
        for axis, length in self.grid.axes:
            if dimensions.setdefault(axis, length) != length:
                raise ValueError(f"Conflicting length for dimension {axis!r}.")
        used = set()
        maps, attributes = {}, {}
        for channel, positions in self.positions.items():
            if channel in self.source.attributes:
                raise ValueError(f"Channel {channel!r} shadows a source attribute.")
            maps[channel], attributes[channel] = _channel(
                self.source, self.grid, channel, positions, used)
        retained = {k: v for k, v in self.source.attributes.items() if k not in used}
        destination = replace(self.source, attributes={**retained, **attributes},
                              dimensions=dimensions)
        object.__setattr__(self, "positions", MappingProxyType(maps))
        object.__setattr__(self, "channels", tuple(maps))
        object.__setattr__(self, "destination", destination)

    def bind(self, table: BoundTable) -> BoundTable:
        """Borrow a matching table and project only the requested channels and fields.

        The returned table keeps the part name and scans in native order.
        Reading a channel builds a tuple of rows, each a tuple of unchanged
        components. Keep the underlying snapshot stable during each read.
        """
        if not isinstance(table, BoundTable) or table.description != self.source:
            raise ValueError("The bound table does not match the grid view's source.")
        height, width = self.grid.shape

        def scan(names):
            requested = []
            for name in names:
                if name in self.positions:
                    requested.extend(self.positions[name].values())
                else:
                    requested.append(name)
            for _, row in table.items(names=requested):
                item = {}
                for name in names:
                    if name in self.positions:
                        lookup = self.positions[name]
                        item[name] = tuple(tuple(row[lookup[i, j]] for j in range(width))
                                           for i in range(height))
                    else:
                        item[name] = row[name]
                yield item

        return BoundTable(table.name, self.destination, scan)

    def recover(self, row: Mapping) -> dict:
        """Restore a complete view row to its original names and declaration order.

        Pass the whole row, including any explicit keys. Keep the part name
        and implicit row key alongside it when using an implicit index.
        """
        if not isinstance(row, Mapping) or row.keys() != self.destination.attributes.keys():
            raise ValueError("Expected a complete grid view row.")
        native = {}
        for name, attribute in self.destination.attributes.items():
            value = row[name]
            attribute.check(value, dimensions=self.destination.dimensions)
            if name in self.positions:
                for (i, j), column in self.positions[name].items():
                    native[column] = value[i][j]
            else:
                native[name] = value
        return {name: native[name] for name in self.source.attributes}
