"""Combine named declarations and bind them to already accessible data."""

from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from html import escape
from pathlib import PurePath
from types import MappingProxyType

from . import _display
from .access import BoundNetwork, BoundTable
from .attribute import _named, _text
from .network import Network, Tree
from .spatial import BoundField, BoundGeometry, Field, Geometry
from .table import Table


def _cell(value) -> str:
    """Keep source labels inside one Markdown cell."""
    text = " ".join(str(value).splitlines())
    text = escape(text, quote=False)
    for char in r"\|`*_[]":
        text = text.replace(char, "\\" + char)
    return text


def _structure(part):
    """Describe structural facts shared by the terminal, HTML and Markdown."""
    if isinstance(part, Table):
        kind = "multidimensional table" if len(part.key_names) > 1 else "table"
        identity, count = _display.table_facts(part)
        lines = [
            part.item,
            f"Discrete items and attributes, {kind}, {identity}.",
            f"Declared items {count}. No spatial positions declared by this table.",
        ]
        if part.dimensions:
            lines.append(_display.dimension_summary(part))
        return lines
    if isinstance(part, Geometry):
        return [f"{part.kind} geometry, positions in {part.frame} "
                f"({part.unit}) ordered by {part.coordinates}."]
    if isinstance(part, Field):
        grid = part.grid
        lines = [
            f"Field sampled at positions on a uniform grid in {grid.frame} "
            f"({grid.unit}). Shape {grid.shape}, axes {grid.axes}, "
            f"origin {grid.origin}, step {grid.step}."
        ]
        for name, pairs in part.vectors.items():
            lines.append(f"Vector {name} with components {pairs}.")
        return lines
    kind = "tree" if isinstance(part, Tree) else "network"
    direction = "directed" if part.directed else "undirected"
    left, right = part.endpoints
    return [f"{direction} {kind} with nodes from {part.nodes} and links from "
            f"{part.links}. Endpoints ({left}, {right})."]


@dataclass(frozen=True)
class Dataset:
    """Describe a collection of named parts before any sources are opened.

    Parameters
    ----------
    availability : str
        'static' for a fixed archive or 'dynamic' for a source that can change
        during the session. A temporal key is independent of this choice.
    parts : mapping
        Named declarations. Networks refer to two table parts by name.
    name, description : str, optional
        Display name and short description of the dataset.
    location : str or pathlib.PurePath, optional
        Displayable source location. Omit credentials and private tokens.
        Paths are stored as text without checking the filesystem.

    Notes
    -----
    Representation invariants

    - Availability is static or dynamic. Any supplied metadata is nonblank.
    - The owned, read-only mapping preserves declaration order and contains
      at least one named, frozen part. Networks reference declared tables
      and two distinct endpoint attributes, regardless of part order.
    - Inspection uses only declarations. Item counts and actual node
      membership can be verified only with observations.

    Examples
    --------
    >>> from jrt.datamodel import Attribute, Dataset, Table
    >>> names = Table("Person", {"name": Attribute("categorical", meaning="Name")})
    >>> archive = Dataset(availability="static", parts={"people": names})
    >>> "implicit row index" in archive.describe()
    True
    """

    availability: str
    parts: Mapping[str, Table | Network | Field | Geometry]

    _: KW_ONLY
    name: str | None = None
    description: str | None = None
    location: str | PurePath | None = None

    def __post_init__(self):
        if isinstance(self.location, PurePath):
            object.__setattr__(self, "location", str(self.location))
        for key in ("name", "description", "location"):
            value = getattr(self, key)
            if value is not None:
                _text(key, value)
        if self.availability not in ("static", "dynamic"):
            raise ValueError("Dataset availability must be 'static' or 'dynamic'.")
        parts = _named("parts", self.parts, (Table, Network, Field, Geometry))
        for name, part in parts.items():
            if isinstance(part, Network):
                try:
                    part.validate(parts)
                except ValueError as error:
                    raise ValueError(f"{name}: {error}") from error
        object.__setattr__(self, "parts", parts)

    def __repr__(self):
        name = f"name={self.name!r}, " if self.name is not None else ""
        return f"Dataset({name}availability={self.availability!r}, parts={len(self.parts)})"

    def __str__(self):
        return self._overview(html=False)

    def _repr_html_(self):
        """Render a compact notebook summary without opening any source."""
        return self._overview(html=True)

    def _overview(self, *, html):
        title = self.name or "Dataset"
        size = len(self.parts)
        info = [f"{self.availability} · {size} {'part' if size == 1 else 'parts'}"]
        if self.description:
            info.insert(0, self.description)
        if self.location:
            info.append(f"Location · {self.location}")
        if html:
            lines = [f"<h3>{escape(title)}</h3>", *(f"<p>{escape(t)}</p>" for t in info)]
        else:
            lines = [title, *info]
        tables = [(name, p) for name, p in self.parts.items() if isinstance(p, Table)]
        if tables:
            lines.append(_display.tables(tables, html=html))
        for name, part in self.parts.items():
            if isinstance(part, Table):
                continue
            text = " ".join(_structure(part))
            if html:
                lines.append(f"<p><strong>{escape(name)}</strong> · {escape(text)}</p>")
            else:
                lines.append(f"{name} · {text}")
            if isinstance(part, Field):
                lines.append(_display.preview(part.attributes, html=html))
        return "\n".join(lines)

    def describe(self) -> str:
        """Return complete Markdown with every declared attribute and no observations."""
        lines = []
        if self.name:
            lines.extend([f"## {_cell(self.name)}", ""])
        if self.description:
            lines.extend([_cell(self.description), ""])
        if self.location:
            lines.extend([f"Location · {_cell(self.location)}", ""])
        lines.append(f"Dataset availability is **{self.availability}**.")
        for name, part in self.parts.items():
            lines.extend(["", f"### {_cell(name)}", ""])
            lines.extend(_cell(text) for text in _structure(part))
            if isinstance(part, (Table, Field)):
                keys = part.key_names if isinstance(part, Table) else ()
                lines.extend(["", "| " + " | ".join(_display.HEADERS) + " |",
                              "| " + " | ".join(["---"] * len(_display.HEADERS)) + " |"])
                for row in _display.attribute_rows(part.attributes, keys):
                    lines.append("| " + " | ".join(map(_cell, row)) + " |")
        return "\n".join(lines)

    def bind(self, /, **sources) -> "BoundDataset":
        """Pair each data-bearing part with a source without reading values.

        Parameters
        ----------
        **sources
            A scan callable per table, named arrays per field and an ordered
            sequence of vertices per geometry. Networks reuse bound tables.
            Keep sources alive and stable for the duration of each operation.

        Raises
        ------
        ValueError
            Missing or extra source names.
        """
        required = {name for name, part in self.parts.items() if not isinstance(part, Network)}
        missing = required - sources.keys()
        extra = sources.keys() - required
        if missing or extra:
            raise ValueError(f"Missing sources {sorted(missing)}, extra sources {sorted(extra)}.")
        bound = {}
        for name, part in self.parts.items():
            if isinstance(part, Table):
                bound[name] = BoundTable(name, part, sources[name])
            elif isinstance(part, Field):
                bound[name] = BoundField(name, part, sources[name])
            elif isinstance(part, Geometry):
                bound[name] = BoundGeometry(name, part, sources[name])
        for name, part in self.parts.items():
            if isinstance(part, Network):
                bound[name] = BoundNetwork(name, part, bound[part.nodes], bound[part.links])
        return BoundDataset(self, MappingProxyType(bound))


@dataclass(frozen=True, eq=False)
class BoundDataset:
    """Keep a description together with borrowed sources.

    Notes
    -----
    Representation invariants

    - The read-only parts created by binding share the original declarations.
      Networks share the bound tables. Each data-bearing part borrows its source.
    - The caller keeps sources stable and finite for each operation.
      No check result or discovered count is retained.
    """

    description: Dataset
    _parts: Mapping = field(repr=False)

    def __str__(self):
        return str(self.description)

    def _repr_html_(self):
        """Show only declared facts, even when sources are bound."""
        return self.description._repr_html_()

    def __getitem__(self, name):
        return self._parts[name]

    def check(self) -> None:
        """Scan the full snapshot, checking individual parts before relationships.

        Raises
        ------
        ValueError
            The first violated declaration, with source context.
        """
        for part in self._parts.values():
            part.check()
