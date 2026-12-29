"""Apply a study function to named, eligible observations by key."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from inspect import signature
from types import MappingProxyType

from jrt.datamodel import Table
from jrt.datamodel.access import BoundTable, _check_key, _identifier
from jrt.datamodel.attribute import _text


def _address(key):
    """Use the same Boolean versus numeric distinction as BoundTable.at."""
    return tuple(map(_identifier, key))


def _check_address(table, key, context):
    _check_key(table, key, context)
    if not table.key_names and table.cardinality is not None and key[0] >= table.cardinality:
        raise ValueError(f"{context} index {key!r} exceeds the declared cardinality.")


def _match(table, names, needed):
    """Keep only the permitted cells and require one match per requested key."""
    found = {}
    for key, row in table.items(names=names):
        address = _address(key)
        if address not in needed:
            continue
        if address in found:
            raise ValueError(f"{table.name}: duplicate key {key!r}.")
        _, fields = needed[address]
        found[address] = {name: row[name] for name in fields}
    for address, (key, _) in needed.items():
        if address not in found:
            raise KeyError(f"{table.name}: missing source key {key!r}.")
    return found


@dataclass(frozen=True, eq=False)
class Application:
    """Align named arguments of a supplied operation on one source table.

    Parameters
    ----------
    operation : callable
        Called by keyword once per requested occurrence. Return a mapping
        with exactly the non-key attributes of the destination.
    source, destination : Table
        Input and result declarations. Each can have its own key and axes.
    arguments : mapping
        Each argument name selects a pair (source attribute, key map).
        Each map sends destination tuple keys to source tuple keys. All
        roles cover the same destinations, possibly in different orders.

    Notes
    -----
    The application owns read-only copies of the maps, preserving role
    order, and borrows the callable. It holds no observations or fitted
    state. Construction checks declarations without running the operation.
    The study owns the method, unit conventions and evidence policy.
    """

    operation: Callable
    source: Table
    destination: Table
    arguments: Mapping[str, tuple[str, Mapping[tuple, tuple]]] = field(repr=False)
    _domain: frozenset = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.source, Table) or not isinstance(self.destination, Table):
            raise TypeError("Supply source and destination tables.")
        if not self.destination.values:
            raise ValueError("Declare at least one result attribute.")
        if not isinstance(self.arguments, Mapping) or not self.arguments:
            raise ValueError("Supply named arguments and their key maps.")
        arguments = {}
        domain = None
        for role, pair in self.arguments.items():
            _text("argument name", role)
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"Expected (attribute, key map) for {role!r}.")
            name, keys = pair
            if not isinstance(name, str) or name not in self.source.attributes:
                raise ValueError(f"Unknown source attribute {name!r} for {role!r}.")
            if not isinstance(keys, Mapping):
                raise ValueError(f"Supply a key map for {role!r}.")
            keys = dict(keys)
            for request, key in keys.items():
                _check_address(self.destination, request, f"Destination for {role!r}")
                _check_address(self.source, key, f"Source for {role!r}")
            current = frozenset(map(_address, keys))
            if domain is not None and domain != current:
                raise ValueError(f"Destination keys differ for {role!r}.")
            domain = current
            arguments[role] = (name, MappingProxyType(keys))
        count = self.destination.cardinality
        if count is not None and count != len(domain):
            raise ValueError(f"Expected {count} destination keys, found {len(domain)}.")
        if not callable(self.operation):
            raise TypeError("Supply a callable operation.")
        try:
            parameters = signature(self.operation)
        except (TypeError, ValueError):
            # Some extension functions expose no signature. Check at invocation.
            pass
        else:
            parameters.bind(**arguments)
        object.__setattr__(self, "arguments", MappingProxyType(arguments))
        object.__setattr__(self, "_domain", domain)

    def apply(self, table: BoundTable, keys: list | tuple, *, eligible: Callable) -> tuple:
        """Return ordered (destination key, result mapping) pairs, retaining repeats.

        Parameters
        ----------
        table : BoundTable
            A stable finite snapshot of the source. The reader scans the
            projected columns once, including validation of unselected rows.
        keys : list or tuple
            Destination keys for this block, in occurrence order.
        eligible : callable
            The study's permission for this snapshot and stage. Called as
            eligible(destination_key, role, part, attribute, source_key).
            Only True grants access. All requests must pass before the scan.

        Notes
        -----
        Missing and ambiguous matches fail before the first operation.
        Inputs and outputs can borrow arrays. Treat them as read-only.
        Use a pure callable. No partial result is returned on error and
        JRT cannot undo effects of user code.
        """
        if not isinstance(table, BoundTable) or table.description != self.source:
            raise ValueError("The bound table does not match the application's source.")
        if not isinstance(keys, (list, tuple)) or not callable(eligible):
            raise TypeError("Supply a list or tuple of keys and an eligibility function.")
        requests = tuple(keys)
        if not requests:
            return ()
        needed = {}
        for request in requests:
            _check_address(self.destination, request, "Request")
            if _address(request) not in self._domain:
                raise KeyError(f"Unmapped destination {request!r}.")
            for role, (name, mapping) in self.arguments.items():
                key = mapping[request]
                if eligible(request, role, table.name, name, key) is not True:
                    raise ValueError(f"Ineligible {role!r} for {request!r} at "
                                     f"{table.name}.{name} {key!r}.")
                _, fields = needed.setdefault(_address(key), (key, set()))
                fields.add(name)

        names = tuple(dict.fromkeys(name for name, _ in self.arguments.values()))
        found = _match(table, names, needed)
        results = []
        for request in requests:
            inputs = {role: found[_address(mapping[request])][name]
                      for role, (name, mapping) in self.arguments.items()}
            results.append((request, self._result(request, self.operation(**inputs))))
        return tuple(results)

    def _result(self, request, values):
        names = self.destination.values
        if not isinstance(values, Mapping) or values.keys() != set(names):
            raise ValueError(f"Expected outputs {names!r} at {request!r}.")
        result = {}
        for name in names:
            value = values[name]
            try:
                self.destination.attributes[name].check(value, dimensions=self.destination.dimensions)
            except ValueError as error:
                raise ValueError(f"Output {name!r} at {request!r}: {error}") from error
            result[name] = value
        return result
