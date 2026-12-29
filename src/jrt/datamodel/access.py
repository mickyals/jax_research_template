"""Read logical table items and follow links without opening a store."""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral

from .attribute import _names
from .network import Network, Tree
from .table import Table


type Scan = Callable[[tuple[str, ...]], Iterable[Mapping[str, object]]]


def _identifier(value):
    """Keep Boolean labels distinct from 0 and 1 during lookup and traversal."""
    return isinstance(value, bool), value


def _check_key(table: Table, key, name):
    """Check a proposed address against a declaration before scanning for it."""
    names = table.key_names
    if not isinstance(key, tuple) or len(key) != (len(names) or 1):
        raise ValueError(f"{name} requires a tuple key for {table.key!r}.")
    if not names:
        index = key[0]
        if isinstance(index, bool) or not isinstance(index, Integral) or index < 0:
            raise ValueError("An implicit row index must be a nonnegative integer.")
    for column, value in zip(names, key):
        table.attributes[column].check(value)


def rows(records: Iterable[Mapping]) -> Scan:
    """Borrow records for repeatable scans in source order.

    Parameters
    ----------
    records : iterable of mappings
        Keep the records stable throughout each operation. For a one-shot
        iterator supply a function that creates a fresh iterator instead.

    Examples
    --------
    >>> read = rows([{"name": "Amy", "age": 8}])
    >>> list(read(("name",)))
    [{'name': 'Amy'}]
    """
    if isinstance(records, Iterator) or not isinstance(records, Iterable):
        raise TypeError("rows needs a repeatable iterable of mappings.")

    def scan(names):
        for i, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise ValueError(f"row {i} must be a mapping.")
            # Indexing a missing key in a defaultdict would create a value.
            for name in names:
                if name not in record:
                    raise ValueError(f"row {i} lacks attribute {name!r}.")
            yield {name: record[name] for name in names}

    return scan


def columns(data: Mapping[str, Sequence]) -> Scan:
    """Borrow aligned columns and reject unequal lengths before yielding.

    Parameters
    ----------
    data : mapping
        Each column supports length and zero-based indexing. A scan reads
        only requested values. The source owner guarantees alignment.
    """
    if not isinstance(data, Mapping):
        raise TypeError("columns needs a mapping.")

    def scan(names):
        for name in names:
            if name not in data:
                raise ValueError(f"Missing column {name!r}.")
        lengths = {len(column) for column in data.values()}
        if len(lengths) != 1:
            raise ValueError("Columns must have the same length.")
        for i in range(lengths.pop()):
            yield {name: data[name][i] for name in names}

    return scan


@dataclass(frozen=True, eq=False)
class BoundTable:
    """Access a table through a borrowed, repeatable scan.

    Notes
    -----
    Representation invariants

    - The binding pairs a frozen declaration with a borrowed scan callable.
      It retains no row index or validation result. The caller supplies a
      repeatable scan in stable source order for each operation.
    - Keys are tuples, including a single ID or zero-based row index.
      Each result is a fresh dictionary. Indexed values borrow the source
      arrays. A failed lookup leaves no cursor on the binding.
    """

    name: str
    description: Table
    _scan: Scan = field(repr=False)

    def __post_init__(self):
        if not callable(self._scan):
            raise TypeError(f"{self.name} requires a scan function, rows(...) or columns(...).")

    def items(self, *, names=None) -> Iterator[tuple[tuple, dict]]:
        """Yield (key, row) pairs in source order, without a uniqueness check.

        Parameters
        ----------
        names : sequence of str, optional
            Attributes to return, in order. Omit to retrieve all attributes.
        """
        attributes = self.description.attributes
        selected = tuple(attributes) if names is None else _names("names", names)
        for name in selected:
            if name not in attributes:
                raise KeyError(name)
        keys = self.description.key_names
        dimensions = self.description.dimensions
        requested = tuple(dict.fromkeys((*keys, *selected)))
        try:
            for i, record in enumerate(self._scan(requested)):
                if not isinstance(record, Mapping):
                    raise ValueError(f"row {i} must be a mapping.")
                for name in requested:
                    if name not in record:
                        raise ValueError(f"row {i} lacks attribute {name!r}.")
                    try:
                        attributes[name].check(record[name], dimensions=dimensions)
                    except ValueError as error:
                        raise ValueError(f"row {i}, attribute {name!r}: {error}") from error
                key = tuple(record[name] for name in keys) if keys else (i,)
                yield key, {name: record[name] for name in selected}
        except ValueError as error:
            raise ValueError(f"{self.name}: {error}") from error

    def _duplicate(self, key, first, second):
        return ValueError(f"{self.name}: duplicate key {key!r} at rows {first} and {second}.")

    def check(self) -> None:
        """Check values, explicit key uniqueness and any declared cardinality."""
        seen = {}
        count = 0
        for i, (key, _) in enumerate(self.items()):
            count += 1
            if self.description.key_names:
                if key in seen:
                    raise self._duplicate(key, seen[key], i)
                seen[key] = i
        expected = self.description.cardinality
        if expected is not None and count != expected:
            raise ValueError(f"{self.name}: expected {expected} items, found {count}.")

    def at(self, key: tuple, *, names=None) -> dict:
        """Look up exactly one item, optionally projecting selected names.

        Boolean labels are distinct from numbers when finding a match
        and checking for a second one.

        Raises
        ------
        KeyError
            Unknown attribute or missing key.
        ValueError
            Invalid key, invalid scanned value or a repeated matching key.
            Explicit lookup scans to the end to exclude a second match.
        """
        _check_key(self.description, key, self.name)
        match = first = None
        for i, (candidate, row) in enumerate(self.items(names=names)):
            if candidate != key:
                continue
            if not self.description.key_names:
                return row
            if any(_identifier(a) != _identifier(b) for a, b in zip(candidate, key)):
                continue
            if first is not None:
                raise self._duplicate(key, first, i)
            first, match = i, row
        if match is None:
            raise KeyError(key)
        return match


@dataclass(frozen=True, eq=False)
class BoundNetwork:
    """Follow links using the same two bound tables as a tabular analysis.

    Notes
    -----
    Representation invariants

    Dataset binding shares the exact node and link bindings referenced by
    the declaration. Membership sets and tree edges live only during a
    check. The caller must keep both sources stable across those scans.
    """

    name: str
    description: Network
    nodes: BoundTable
    links: BoundTable

    def check(self) -> None:
        """Check endpoint membership and any tree constraint on a stable source."""
        ids = {_identifier(key[0]) for key, _ in self.nodes.items()}
        endpoints = self.description.endpoints
        edges = []
        for key, link in self.links.items(names=tuple(dict.fromkeys(endpoints))):
            for name in endpoints:
                value = link[name]
                context = f"{self.name}: {self.links.name} {key!r} endpoint {name!r}"
                try:
                    _check_key(self.nodes.description, (value,), self.nodes.name)
                except ValueError as error:
                    raise ValueError(f"{context} has invalid ID {value!r}: {error}") from error
                if _identifier(value) not in ids:
                    raise ValueError(f"{context} references unknown node {value!r}.")
            if isinstance(self.description, Tree):
                edges.append(tuple(_identifier(link[name]) for name in endpoints))
        if isinstance(self.description, Tree):
            try:
                self.description._check_tree(ids, edges)
            except ValueError as error:
                raise ValueError(f"{self.name}: {error}") from error

    def incident(self, node) -> Iterator[dict]:
        """Yield each link touching this node once, including self-loops."""
        self.nodes.at((node,))
        target = _identifier(node)
        for _, row in self.links.items():
            if any(_identifier(row[name]) == target for name in self.description.endpoints):
                yield row

    def outgoing(self, node) -> Iterator[dict]:
        """Yield links leaving a node of a directed network in source order."""
        if not self.description.directed:
            raise ValueError("Outgoing links require a directed network.")
        source = self.description.endpoints[0]
        for row in self.incident(node):
            if _identifier(row[source]) == _identifier(node):
                yield row
