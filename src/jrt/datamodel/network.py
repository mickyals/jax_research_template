"""Relationships over existing tables of nodes and links."""

from collections.abc import Mapping
from dataclasses import dataclass

from .attribute import _sequence, _text
from .table import Table


@dataclass(frozen=True)
class Network:
    """Use the items in one table as links between items in another.

    Parameters
    ----------
    nodes, links : str
        Dataset part names. Node IDs are single values or implicit row indices.
    endpoints : pair of str
        Scalar link attribute names. In a directed network the source comes first.
        Dataset validation requires distinct names. Equal node IDs in those
        fields describe a self-loop.
    directed : bool, default=False
        Whether endpoint order specifies direction.

    Notes
    -----
    Representation invariants

    - Table names are nonblank. The owned endpoint tuple contains two
      nonblank names in order. Direction is a Boolean.
    - A dataset checks that both table names resolve, the endpoints name
      distinct link attributes and node identity uses a single value.
      Link identity belongs to the link table, so parallel links are valid.
    - The declaration holds no rows. Endpoint membership needs a snapshot.

    Examples
    --------
    >>> routes = Network("stations", "journeys", ["from", "to"], directed=True)
    >>> routes.endpoints
    ('from', 'to')
    """

    nodes: str
    links: str
    endpoints: tuple[str, str]
    directed: bool = False

    def __post_init__(self):
        _text("nodes", self.nodes)
        _text("links", self.links)
        endpoints = _sequence("endpoints", self.endpoints)
        if len(endpoints) != 2:
            raise ValueError("A link requires two endpoints.")
        for name in endpoints:
            _text("endpoint", name)
        if not isinstance(self.directed, bool):
            raise TypeError("directed must be a boolean.")
        object.__setattr__(self, "endpoints", endpoints)

    def validate(self, parts: Mapping[str, object]) -> None:
        """Check table references and distinct endpoint fields before binding.

        Raises
        ------
        ValueError
            A table or endpoint field is missing, a field plays both roles,
            or a node needs more than one identifier component.
        """
        for name in (self.nodes, self.links):
            if not isinstance(parts.get(name), Table):
                raise ValueError(f"Expected a table named {name!r}.")
        nodes, links = parts[self.nodes], parts[self.links]
        if len(nodes.key_names) > 1:
            raise ValueError("Each endpoint needs a single node identifier.")
        for name in self.endpoints:
            if name not in links.attributes:
                raise ValueError(f"Missing endpoint {name!r} on {self.links!r}.")
            if links.attributes[name].axes:
                raise ValueError(f"Endpoint {name!r} on {self.links!r} must be scalar.")
        if self.endpoints[0] == self.endpoints[1]:
            raise ValueError(
                f"Expected distinct endpoint fields, got {self.endpoints!r} on {self.links!r}."
            )


@dataclass(frozen=True)
class Tree(Network):
    """Require a connected acyclic network when checking the bound data.

    Parameters
    ----------
    nodes, links, endpoints, directed
        As for Network. Directed edges go from parent to child. Each
        non-root node has one parent. Undirected trees have no chosen root.

    Notes
    -----
    Representation invariants

    A tree stores the same references as a network. It stores no inferred
    root or traversal state. A successful snapshot check establishes at
    least one node, connectivity and exactly one fewer link than nodes.
    A directed tree also has one root and one parent per other node.
    """

    def _check_tree(self, nodes: set, edges: list[tuple]) -> None:
        # With n - 1 edges, connectivity rules out cycles, parallel edges
        # and loops. For a rooted tree also check orientation from the root.
        if not nodes or len(edges) != len(nodes) - 1:
            raise ValueError("A tree needs n >= 1 nodes and n - 1 links.")
        adjacent = {node: [] for node in nodes}
        roots = nodes.copy()
        for start, end in edges:
            adjacent[start].append(end)
            if self.directed:
                roots.discard(end)
            else:
                adjacent[end].append(start)
        if self.directed and len(roots) != 1:
            raise ValueError("A directed tree needs one root and one parent per child.")
        pending = [next(iter(roots))]
        seen = set()
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(adjacent[node])
        if seen != nodes:
            raise ValueError("A tree must connect every node without cycles.")
