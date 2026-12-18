"""Validate configuration fields without modifying the supplied data."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from html import escape
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class Field:
    """Describe the values allowed for one configuration key.

    Parameters
    ----------
    expected_type : type
        Python type checked with ``isinstance``. An integer field rejects
        booleans. Values are never converted to another type.
    required : bool, default=True
        Require the key to be present when validating a mapping.
    nullable : bool, default=False
        Accept an explicit ``None`` and skip the remaining value checks.
    minimum, maximum : int or float, optional
        Inclusive lower and upper bounds.
    greater_than, less_than : int or float, optional
        Exclusive lower and upper bounds.
    choices : sequence, optional
        Permitted values, stored as a tuple. All other constraints still apply.
    validator : callable, optional
        Predicate called only after a non-null value passes the built-in
        checks. It receives the original value, so treat it as read-only.
        Return a bool. Exceptions propagate to the caller.

    Raises
    ------
    TypeError
        If a supplied validator is not callable.

    Notes
    -----
    Representation invariants

    - Field settings are frozen after construction. Supplied choices
      are stored in a tuple, so editing the original list cannot change
      membership. Individual choice objects remain shared.
    - The validator is either ``None`` or callable.

    Examples
    --------
    >>> dropout = Field(float, minimum=0, less_than=1)
    >>> dropout.accepts(0.0)
    True
    >>> dropout.errors_for(1.0)
    ['must be less than 1.']
    """

    expected_type: type
    required: bool = True
    nullable: bool = False
    minimum: int | float | None = None
    maximum: int | float | None = None
    greater_than: int | float | None = None
    less_than: int | float | None = None
    choices: Sequence[object] | None = None
    validator: Callable[[Any], bool] | None = None

    def __post_init__(self):
        if self.validator is not None and not callable(self.validator):
            raise TypeError("Field validator must be callable.")
        # A frozen field must not retain a caller's mutable list of choices.
        if self.choices is not None:
            object.__setattr__(self, "choices", tuple(self.choices))

    def accepts(self, value: object) -> bool:
        """Check one supplied value independently of key presence.

        Parameters
        ----------
        value : object
            Value to test, including an explicit ``None``.

        Returns
        -------
        bool
            True when ``errors_for(value)`` is empty.

        Raises
        ------
        TypeError
            If a custom validator returns a non-boolean result.
        """
        return not self.errors_for(value)

    def errors_for(self, value: object) -> list[str]:
        """Explain why a supplied value fails this rule.

        Parameters
        ----------
        value : object
            Value to check against the declared type and constraints.

        Returns
        -------
        list of str
            Failure messages without a field path, or an empty list on success.
            A type mismatch stops further checks for this value.

        Raises
        ------
        TypeError
            If a custom validator returns a non-boolean result.
        """
        if value is None and self.nullable:
            return []

        # Check types before comparing values. Python treats bool as an int.
        bool_as_int = self.expected_type is int and isinstance(value, bool)
        if value is None or bool_as_int or not isinstance(value, self.expected_type):
            return [f"expects {self.expected_type.__name__}, got {type(value).__name__}."]

        errors = []
        # Test the required relation directly so NaN cannot slip past a bound.
        if self.minimum is not None and not (value >= self.minimum):
            errors.append(f"must be at least {self.minimum}.")
        if self.maximum is not None and not (value <= self.maximum):
            errors.append(f"must be at most {self.maximum}.")
        if self.greater_than is not None and not (value > self.greater_than):
            errors.append(f"must be greater than {self.greater_than}.")
        if self.less_than is not None and not (value < self.less_than):
            errors.append(f"must be less than {self.less_than}.")
        if self.choices is not None and value not in self.choices:
            errors.append(f"must be one of {self.choices}.")

        # The caller's rule can rely on the declared type, bounds and choices.
        if not errors and self.validator is not None:
            accepted = self.validator(value)
            if not isinstance(accepted, bool):
                raise TypeError("Field validator must return a bool.")
            if not accepted:
                name = getattr(self.validator, "__name__", type(self.validator).__name__)
                errors.append(f"failed custom validation ({name}).")
        return errors


class ValidationError(ValueError):
    """Report the problems found in one configuration.

    Parameters
    ----------
    errors : iterable of str
        Messages in reporting order, including paths for nested fields.

    Attributes
    ----------
    errors : tuple of str
        Messages collected during one validation call.

    Notes
    -----
    Representation invariants

    - Construction snapshots the messages in reporting order as a tuple.
      Reusing or clearing the caller's list leaves the report unchanged.
    - The text representation preserves that order with one message per line.
    """

    def __init__(self, errors: Iterable[str]):
        self.errors = tuple(errors)
        super().__init__(self.errors)

    def __str__(self) -> str:
        return "\n".join(self.errors)


class Schema:
    """Check a configuration mapping without inserting defaults or changing values.

    Parameters
    ----------
    rules : mapping of str to type, Field or Schema
        Each key names an allowed field. A bare type creates a required
        field. A nested schema requires a mapping and checks its contents.
        Use ``dict`` to check only that a supplied value is a dictionary.

    Notes
    -----
    Representation invariants

    - The schema owns a read-only rule mapping in declaration order. Each value
      is a ``Field`` or a child ``Schema``. Construction wraps bare types
      and shares explicitly supplied fields and child schemas.
    - Paths and errors belong to one validation call. The schema stores
      no results from previous configurations.

    Create a new schema to change the rules, for example
    ``Schema({**schema.rules, "seed": int})``. The original schema and any
    parent that uses it keep their existing rules.

    Terminal and notebook displays show one level in declaration order.
    Inspect a child through ``schema.rules`` to see its own fields.

    Examples
    --------
    >>> training = Schema({"epochs": Field(int, minimum=1)})
    >>> experiment = Schema({"training": training})
    >>> experiment.validate({"training": {"epochs": 5}})
    >>> experiment({"training": {"epochs": 0}})
    Traceback (most recent call last):
        ...
    jrt.utils.schema.ValidationError: Field 'training.epochs' must be at least 1.
    """

    def __init__(self, rules: Mapping[str, type | Field | Schema]):
        # Keep child schemas intact. Only bare types need a Field wrapper.
        self._rules = MappingProxyType({
            name: rule if isinstance(rule, (Field, Schema)) else Field(rule)
            for name, rule in rules.items()
        })

    @property
    def rules(self) -> Mapping[str, Field | Schema]:
        """Read the normalised rules without replacing or editing the mapping."""
        return self._rules

    def __repr__(self) -> str:
        """List the field names at this level for debugging."""
        return f"Schema(fields={list(self.rules)!r})"

    def __str__(self) -> str:
        """Count each nested section as one required key."""
        total = len(self.rules)
        optional = sum(
            isinstance(rule, Field) and not rule.required for rule in self.rules.values()
        )
        return (
            f"{total} {'field' if total == 1 else 'fields'} "
            f"({total - optional} required, {optional} optional)"
        )

    def _repr_html_(self) -> str:
        """Show field types, key presence and nullability in a notebook."""
        rows = []
        for name, rule in self.rules.items():
            if isinstance(rule, Schema):
                kind, required, nullable = "section", True, False
            else:
                kind = rule.expected_type.__name__
                required, nullable = rule.required, rule.nullable
            rows.append(
                f'<tr><th scope="row">{escape(name)}</th><td>{escape(kind)}</td>'
                f"<td>{'yes' if required else 'no'}</td>"
                f"<td>{'yes' if nullable else 'no'}</td></tr>"
            )
        return (
            f"<table><caption>{escape(str(self))}</caption>"
            "<thead><tr><th>Field</th><th>Type</th>"
            "<th>Required</th><th>Nullable</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )

    def validate(self, data: Mapping[str, object]) -> None:
        """Check every reachable section and report field errors together.

        Parameters
        ----------
        data : mapping of str to object
            Configuration to check. Calling ``schema(data)`` is equivalent.

        Returns
        -------
        None
            On success, continue using the original configuration.

        Raises
        ------
        ValidationError
            For unknown, missing or invalid fields. At each level, unknown
            keys are reported first, followed by fields in declaration order.
        TypeError
            If a custom field validator returns a non-boolean result.

        Notes
        -----
        Validation leaves the supplied mapping intact on success and on
        failure. Custom validators receive the original values and are
        responsible for preserving them.
        """
        errors = self._errors_for(data, path="")
        if errors:
            raise ValidationError(errors)

    def _errors_for(self, data: object, path: str) -> list[str]:
        """Return all errors below this path so the parent can check its siblings."""
        if not isinstance(data, Mapping):
            location = f"Field {path!r}" if path else "Configuration"
            return [f"{location} expects a mapping, got {type(data).__name__}."]

        errors = []
        prefix = f"{path}." if path else ""

        # Report extra keys first, then check declared fields in schema order.
        unknown = data.keys() - self.rules.keys()
        for name in sorted(unknown, key=repr):
            full_name = f"{prefix}{name}" if path else name
            errors.append(f"Unknown field {full_name!r}.")

        for name, rule in self.rules.items():
            full_name = f"{prefix}{name}"
            # Membership distinguishes an omitted key from an explicit None.
            if name not in data:
                if isinstance(rule, Schema) or rule.required:
                    errors.append(f"Missing required field {full_name!r}.")
                continue

            if isinstance(rule, Schema):
                # Recursive step: give the child its section and the path to it.
                child_errors = rule._errors_for(data[name], full_name)
                errors.extend(child_errors)
            else:
                # Base case: a Field checks one value and has no children.
                for problem in rule.errors_for(data[name]):
                    errors.append(f"Field {full_name!r} {problem}")

        return errors

    def __call__(self, data: Mapping[str, object]) -> None:
        """Allow schema(data) as shorthand for schema.validate(data)."""
        return self.validate(data)
