"""Describe how items in a dataset are identified."""

import re
from dataclasses import dataclass, field


def _validate_variable_name(name: str, label: str) -> None:
    """Check a logical name without changing its spelling."""
    if not isinstance(name, str):
        raise TypeError(f"{label} {name!r} must be a string.")
    # Python's Unicode \w includes alphanumeric characters and the underscore.
    if not re.search(r"[^\W_]", name):
        raise ValueError(f"{label} {name!r} must contain an alphanumeric character.")


def _normalise_names(field: str, names: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Snapshot distinct variable names in declaration order."""
    if not isinstance(names, (list, tuple)):
        raise TypeError(f"{field} must be a list or tuple of variable names.")
    names = tuple(names)
    seen = set()
    for name in names:
        _validate_variable_name(name, f"{field} name")
        if name in seen:
            raise ValueError(f"{field} contains duplicate name {name!r}.")
        seen.add(name)
    return names


@dataclass(frozen=True)
class ItemSet:
    """Declare which variables identify an item and which others describe it.

    Parameters
    ----------
    key : list or tuple of str
        A nonempty sequence of distinct variable names in key order.
    variables : list or tuple of str, default=()
        Additional variables belonging to this item set. Key variables
        already belong to the item set and must be omitted here.

    Attributes
    ----------
    membership : frozenset of str
        All names from ``key`` and ``variables``, stored once at construction.
        Use the two tuples when declaration order matters.

    Raises
    ------
    TypeError
        If a field has the wrong container type or a name is not a string.
    ValueError
        If the key is empty, a name repeats within or across the two fields,
        or a name lacks a Unicode alphanumeric character.

    Notes
    -----
    The frozen item set stores two disjoint tuples in declaration order.
    Names retain their spelling, including spaces and punctuation.
    Construction leaves the caller's lists unchanged. Later edits to those
    lists cannot change the item set. Construction checks the declaration only.
    Checking that key values identify unique observations requires data.

    Examples
    --------
    >>> ItemSet(key=("station_id",)).key
    ('station_id',)
    >>> observations = ItemSet(key=["station_id", "time"], variables=["rain"])
    >>> observations.variables
    ('rain',)
    >>> "time" in observations.membership
    True
    """

    key: list[str] | tuple[str, ...]
    variables: list[str] | tuple[str, ...] = ()
    membership: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        key = _normalise_names("key", self.key)
        if not key:
            raise ValueError("key cannot be empty.")

        variables = _normalise_names("variables", self.variables)
        key_names = frozenset(key)
        overlap = key_names.intersection(variables)
        if overlap:
            raise ValueError(f"key and variables both contain {sorted(overlap)!r}.")

        object.__setattr__(self, "key", key)
        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "membership", key_names.union(variables))
