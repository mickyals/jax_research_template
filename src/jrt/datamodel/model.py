"""Check item membership and inspect availability without opening data."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from .availability import (
    Availability,
    _decision_point,
    is_available_by,
    parse_available,
    validate_anchor_name,
)
from .itemset import ItemSet, _validate_variable_name
from .spec import Spec


def _snapshot_items(
    items: Mapping[str, ItemSet], specs: Mapping[str, Spec]
) -> Mapping[str, ItemSet]:
    """Freeze the item-set mapping after checking coverage in both directions."""
    if not isinstance(items, Mapping):
        raise TypeError("items must be a mapping of names to ItemSet objects or None.")

    snapshot = dict(items)
    orphans = set(specs)
    for name, group in snapshot.items():
        _validate_variable_name(name, "Item set name")
        if not isinstance(group, ItemSet):
            raise TypeError(f"Item set {name!r} must be an ItemSet.")

        unknown = sorted(var for var in group.membership if var not in specs)
        if unknown:
            raise ValueError(f"Item set {name!r} references undeclared variables {unknown!r}.")
        orphans.difference_update(group.membership)

    if orphans:
        raise ValueError(f"Orphan variables {sorted(orphans)!r} belong to no item set.")
    return MappingProxyType(snapshot)


def _timing_fields(spec: Spec | Mapping[str, object]) -> dict[str, object]:
    """Extract anchor permission and declared timing for the resolver."""
    if isinstance(spec, Spec):
        if spec.available is None:
            return {"is_anchor": spec.is_anchor}
        return {"is_anchor": spec.is_anchor, "available": spec.available}

    fields = {"is_anchor": spec.get("is_anchor", False)}
    if "available" in spec:
        # Preserve explicit invalid values for the resolver to diagnose.
        fields["available"] = spec["available"]
    return fields


def _resolve_anchor(
    value: Availability,
    specs: Mapping[str, Mapping[str, object]],
    owner: str | None = None,
) -> Availability:
    """Resolve a variable declaration or a decision point against the same anchors."""
    target = value.anchor
    source = repr(owner) if owner is not None else "Decision point"
    if target == "always_known":
        return value
    if target == "self" and owner is not None:
        target = owner

    if target not in specs:
        raise ValueError(f"{source} references unknown anchor {target!r}.")
    if not specs[target].get("is_anchor", False):
        raise ValueError(f"{source} references {target!r} without is_anchor: true.")
    return value if target == value.anchor else replace(value, anchor=target)


def resolve_anchor_references(
    specs: Mapping[str, Mapping[str, object]],
) -> dict[str, Availability | None]:
    """Resolve declared availability within the supplied variable mapping.

    Parameters
    ----------
    specs : mapping
        Logical names mapped to their configuration fields. Only ``is_anchor``
        and ``available`` are read. Each name must be a string containing a
        Unicode alphanumeric character. Anchors must also satisfy the
        availability expression grammar and declare their availability.
        A reference to ``t`` requires a permitted anchor named ``t``.

    Returns
    -------
    dict
        New mapping in declaration order, with ``self`` resolved to its owner.
        An omitted declaration on a non-anchor remains unknown (``None``).

    Raises
    ------
    TypeError
        If a declaration has the wrong type.
    ValueError
        If a declaration is invalid, missing for an anchor or references a
        variable without permission.

    Notes
    -----
    References identify coordinates or events. A reporting delay on the
    anchor describes when its value is known, without moving the event.
    This check leaves the input intact. It does not check physical dimensions
    or determine whether a derived feature is usable at a decision point.

    Examples
    --------
    >>> specs = {
    ...     "genesis_time": {"is_anchor": True, "available": "self"},
    ...     "developed": {"available": "genesis_time+2D"},
    ... }
    >>> print(resolve_anchor_references(specs)["genesis_time"])
    genesis_time
    """
    # Validate permissions first so references can point to later declarations.
    for name, spec in specs.items():
        _validate_variable_name(name, "Variable name")
        if not isinstance(spec, Mapping):
            raise TypeError(f"{name!r} must have a mapping of spec fields.")
        is_anchor = spec.get("is_anchor", False)
        if not isinstance(is_anchor, bool):
            raise TypeError(f"{name!r}.is_anchor must be a boolean.")
        if is_anchor:
            if "available" not in spec:
                raise ValueError(f"Anchor {name!r} must declare 'available'.")
            if name in ("always_known", "self"):
                raise ValueError(f"Reserved keyword {name!r} cannot name an anchor.")
            validate_anchor_name(name)

    resolved: dict[str, Availability | None] = {}
    for name, spec in specs.items():
        if "available" not in spec:
            resolved[name] = None
            continue

        text = spec["available"]
        if not isinstance(text, str):
            raise TypeError(f"{name!r}.available must be a string.")
        try:
            value = parse_available(text)
        except ValueError as error:
            raise ValueError(f"{name!r}.available: {error}") from error

        resolved[name] = _resolve_anchor(value, specs, owner=name)
    return resolved


@dataclass(frozen=True)
class Model:
    """Describe a variable catalogue with optional named item sets.

    Parameters
    ----------
    specs : mapping
        Logical variable names mapped to frozen ``Spec`` objects or complete
        field mappings in catalogue order. Each mapping must supply
        ``value_type`` and any fields required for that declaration.
    items : mapping of str to ItemSet or None, default=None
        Omit or pass None to leave structure undeclared. When supplied,
        item sets may share variables and together must cover exactly the
        variables in ``specs``. An empty mapping covers no variables.

    Raises
    ------
    TypeError
        If a declaration has the wrong type, including an item set supplied
        as a raw dictionary.
    ValueError
        If a name, specification or timing reference is invalid, a variable
        has no item set, or an item set names an undeclared variable.

    Notes
    -----
    Representation invariants

    - The frozen model owns a read-only mapping of names to immutable specs.
      It can share existing specs safely. Editing the input mapping or its
      nested lists leaves the catalogue unchanged.
    - Resolved availability has one entry per variable in catalogue order.
      An omitted declaration is stored as None, distinct from ``always_known``.
    - Variable and item-set names contain a Unicode alphanumeric character.
    - The model snapshots the item-set mapping in declaration order and
      shares its frozen ItemSet values. The snapshot is read-only.
    - Each anchor has explicit permission and a declaration. Every resolved
      reference names a permitted anchor in the catalogue.

    Queries use the same snapshot on every call. Editing a returned list
    or table row leaves the catalogue and later queries unchanged.

    Examples
    --------
    >>> model = Model({
    ...     "time": Spec("quantitative", is_anchor=True, available="self"),
    ...     "rain": {"value_type": "quantitative", "available": "time+1H"},
    ... })
    >>> print(model.available("rain"))
    time+1H
    >>> model.available_at("time+1H")
    ['time', 'rain']
    >>> observations = ItemSet(key=["time"], variables=["rain"])
    >>> structured = replace(model, items={"observations": observations})
    >>> structured.items["observations"].key
    ('time',)
    """

    specs: Mapping[str, Spec | Mapping[str, object]]
    items: Mapping[str, ItemSet] | None = None
    _availability: Mapping[str, Availability | None] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        specs: dict[str, Spec] = {}
        for name, declaration in self.specs.items():
            if isinstance(declaration, Spec):
                specs[name] = declaration
            elif isinstance(declaration, Mapping):
                specs[name] = Spec(**declaration)
            else:
                raise TypeError(f"{name!r} must have a Spec or a mapping of spec fields.")

        resolved = resolve_anchor_references(
            {name: _timing_fields(spec) for name, spec in specs.items()}
        )
        if self.items is not None:
            object.__setattr__(self, "items", _snapshot_items(self.items, specs))
        object.__setattr__(self, "specs", MappingProxyType(specs))
        object.__setattr__(self, "_availability", MappingProxyType(resolved))

    # Deferred: let researchers add a derived variable's spec and provenance
    # to a new catalogue. Keep that operation separate from availability queries.

    def available(self, var: str) -> Availability | None:
        """Return a known variable's declaration, or None if its timing is omitted.

        Raises
        ------
        KeyError
            If the variable is absent from the catalogue.
        """
        return self._availability[var]

    def _compare_at(self, at: Availability | str) -> Iterator[tuple[str, bool | None]]:
        """Resolve the query once, then compare each variable in catalogue order."""
        permissions = {name: {"is_anchor": spec.is_anchor} for name, spec in self.specs.items()}
        point = _resolve_anchor(_decision_point(at), permissions)
        for name, value in self._availability.items():
            yield name, is_available_by(value, point)

    def available_at(self, at: Availability | str) -> list[str]:
        """List variables known by the specified point, including labels and identifiers.

        Parameters
        ----------
        at : Availability or str
            An inclusive decision point on a declared anchor. A resolved
            declaration from ``available(var)`` can supply this point when
            it names an anchor. Neither None nor ``always_known`` is a point.

        Raises
        ------
        ValueError
            If the expression is invalid or does not name a permitted anchor.
        """
        return [name for name, known in self._compare_at(at) if known is True]

    def availability_table(self, at: Availability | str) -> list[dict[str, str | None]]:
        """Show every variable's resolved declaration and status at a decision point.

        Parameters
        ----------
        at : Availability or str
            The same inclusive decision point used by ``available_at``.

        Returns
        -------
        list of dict
            Fresh rows in catalogue order. Status is ``available``, ``later``
            or ``undetermined``. An absent declaration appears as None.
        """
        status = {True: "available", False: "later", None: "undetermined"}
        rows = []
        for name, known in self._compare_at(at):
            value = self.available(name)
            rows.append({
                "variable": name,
                "available": str(value) if value is not None else None,
                "status": status[known],
            })
        return rows
