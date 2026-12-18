"""Inspect declared availability in a dataset catalogue without opening data."""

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


def _resolve_anchor(
    value: Availability,
    specs: Mapping[str, Mapping[str, object]],
    reference_time: str | None,
    owner: str | None = None,
) -> Availability:
    """Resolve a variable declaration or a decision point against the same anchors."""
    target = value.anchor
    source = repr(owner) if owner is not None else "Decision point"
    if target == "always_known":
        return value
    if target == "self" and owner is not None:
        target = owner
    elif target == "t":
        if reference_time is None:
            raise ValueError(f"{source} uses 't' without an item set reference time.")
        target = reference_time

    if target not in specs:
        raise ValueError(f"{source} references unknown anchor {target!r}.")
    if not specs[target].get("is_anchor", False):
        raise ValueError(f"{source} references {target!r} without is_anchor: true.")
    return value if target == value.anchor else replace(value, anchor=target)


def resolve_anchor_references(
    specs: Mapping[str, Mapping[str, object]], *, reference_time: str | None = None
) -> dict[str, Availability | None]:
    """Resolve declared availability for the variables of one item set.

    Parameters
    ----------
    specs : mapping
        Logical names mapped to their configuration fields. Only ``is_anchor``
        and ``available`` are read. Names must be nonblank strings and an
        anchor must declare its availability.
    reference_time : str, optional
        Logical name represented by ``t`` in this item set. If supplied, it must
        name a permitted anchor. An anchor named ``t`` must itself be this clock.

    Returns
    -------
    dict
        New mapping in declaration order, with ``self`` and ``t`` resolved.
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
    if reference_time is not None and not isinstance(reference_time, str):
        raise TypeError("reference_time must be an anchor name or None.")

    # Validate permissions first so references can point to later declarations.
    for name, spec in specs.items():
        if not isinstance(name, str):
            raise TypeError(f"Variable name {name!r} must be a string.")
        if not name.strip():
            raise ValueError("A variable name cannot be blank.")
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
            # Passing available(name) back as a query must preserve its clock.
            if name == "t" and reference_time != "t":
                raise ValueError("Anchor 't' must be the explicit reference_time.")

    if reference_time is not None:
        if reference_time not in specs or not specs[reference_time].get("is_anchor", False):
            raise ValueError(f"reference_time {reference_time!r} must name a declared anchor.")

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

        resolved[name] = _resolve_anchor(value, specs, reference_time, owner=name)
    return resolved


@dataclass(frozen=True)
class Model:
    """Inspect declared availability for one item set.

    Parameters
    ----------
    specs : mapping
        Variable names and their fields in catalogue order.
    reference_time : str, optional
        Anchor represented by ``t``.

    Notes
    -----
    Representation invariants

    - The model is frozen. It owns read-only copies of the catalogue mapping
      and each variable's field mapping. Deeper metadata remains shared.
    - Resolved availability has one entry per variable in catalogue order.
      An omitted declaration is stored as None, distinct from ``always_known``.
    - Variable names are nonblank strings. A supplied reference clock is
      an anchor. An anchor called ``t`` is always that reference clock.
    - Each anchor has explicit permission and a declaration. Every resolved
      reference names a permitted anchor in this item set.

    Queries use the same snapshot on every call. Editing a returned list
    or table row leaves the catalogue and later queries unchanged.

    Examples
    --------
    >>> model = Model({
    ...     "time": {"is_anchor": True, "available": "self"},
    ...     "rain": {"available": "t+1H"},
    ... }, reference_time="time")
    >>> print(model.available("rain"))
    time+1H
    >>> model.available_at("t+1H")
    ['time', 'rain']
    """

    specs: Mapping[str, Mapping[str, object]]
    reference_time: str | None = None
    _availability: Mapping[str, Availability | None] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        resolved = resolve_anchor_references(self.specs, reference_time=self.reference_time)
        specs = {name: MappingProxyType(dict(spec)) for name, spec in self.specs.items()}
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
        point = _resolve_anchor(_decision_point(at), self.specs, self.reference_time)
        for name, value in self._availability.items():
            yield name, is_available_by(value, point)

    def available_at(self, at: Availability | str) -> list[str]:
        """List variables known by the specified point, including labels and keys.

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
