"""Validate the versioned shape before comparing registered components."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from importlib.resources import files
from types import MappingProxyType

from jsonschema import Draft202012Validator

from jrt.problem import Request
from jrt.representation import Representation

from .compatibility import compatibility, roles
from .config import Issue, error, freeze, pointer, redact
from .resolution import Resolver


_SCHEMA = files(__package__).joinpath("experiment.schema.json")
_VALIDATOR = Draft202012Validator(json.loads(_SCHEMA.read_bytes()))


@dataclass(frozen=True)
class Report:
    """Inspect a static validation result independently of future edits.

    Notes
    -----
    The declaration and effective settings are read-only, sanitized snapshots.
    The latter contains all options resolved so far. A structural failure
    leaves the request and representation declarations unavailable.
    Deferred checks name the next stage that can establish each fact.
    """

    declaration: Mapping
    effective: Mapping
    errors: tuple[Issue, ...]
    requests: Mapping[str, Request]
    representation: Representation | None
    _entries: Mapping = field(repr=False, compare=False)
    deferred: tuple[Issue, ...] = ()
    warnings: tuple[Issue, ...] = ()
    recovery: str | None = None

    @property
    def ok(self) -> bool:
        """Return whether static validation succeeded."""
        return not self.errors

    @property
    def models(self):
        """Return named model selectors, using default for the singular form."""
        return self._roles("model")

    @property
    def costs(self):
        """Return named cost selectors, using default for the singular form."""
        return self._roles("cost")

    def _roles(self, kind):
        if self.representation is None:
            return MappingProxyType({})
        return MappingProxyType(roles(self.effective["algorithm"], kind))

    def same_components(self, other: "Report") -> bool:
        """Check that two successful validations selected the same live entries.

        Compare effective options separately. Identity applies only within
        this process and detects replacement even with identical defaults.
        """
        return (self.ok and other.ok and self._entries.keys() == other._entries.keys()
                and all(entry is other._entries[path] for path, entry in self._entries.items()))


def _shape_errors(failure, missing):
    path = ""
    for part in failure.absolute_path:
        path = pointer(path, part)
    rule, expected, value = failure.validator, failure.validator_value, failure.instance
    hint = "Check the versioned experiment schema."
    if rule == "required":
        # The validator emits one failure per absence with the entire required
        # list each time. Identify the fields without parsing display text.
        for key in expected:
            child = pointer(path, key)
            if key not in value and child not in missing:
                missing.add(child)
                # Conditional requirements belong to the containing rule, e.g.
                # named models changing which trainer update form is allowed.
                location = child if key in failure.schema.get("properties", {}) else path
                yield error("CONFIG_SHAPE", location, f"Missing required field {key!r}.",
                            key, None, f"Supply {child}.")
        return
    if rule == "oneOf" and isinstance(value, dict):
        # Report only the chosen procedure's branch. A competing branch can
        # reject every option that is actually valid for this procedure.
        if path == "/algorithm/procedure" and "$ref" in expected[0] and failure.context:
            target = value.get("_target_")
            branch = 0 if target == "trainer" else 1 if target == "least_squares" else 2
            for child in failure.context:
                if child.schema_path[0] == branch:
                    yield from _shape_errors(child, missing)
            return
        if all("required" in choice for choice in expected):
            fields = [choice["required"][0] for choice in expected]
            hint = "Supply exactly one of " + ", ".join(pointer(path, k) for k in fields) + "."
            expected = fields
            value = [k for k in fields if k in value]
    if rule == "additionalProperties":
        allowed = failure.schema.get("properties", {})
        for name in sorted(value.keys() - allowed.keys()):
            yield error("CONFIG_SHAPE", pointer(path, name), "Unknown field.",
                        list(allowed), name, "Remove the field or correct its spelling.")
        return
    yield error("CONFIG_SHAPE", path, f"Failed schema rule {rule}.", expected, value, hint)


def _check_shape(document):
    missing = set()
    return [issue for failure in _VALIDATOR.iter_errors(document)
            for issue in _shape_errors(failure, missing)]


def _procedure_defaults(document, submitted):
    """Check added built-in options against the same schema as explicit ones."""
    algorithm = document["algorithm"]
    procedure = algorithm["procedure"]
    if procedure["_target_"] not in ("trainer", "least_squares"):
        return []
    # None disables omitted optional slots. Explicit nulls already faced the
    # source schema. Keep the full defaults in the effective report.
    active = {key: value for key, value in procedure.items() if value is not None}
    if active.keys() <= submitted.keys():
        return []
    candidate = {**document, "algorithm": {**algorithm, "procedure": active}}
    return [replace(issue, code="REGISTRY_OPTION",
                    message=f"Invalid procedure default. {issue.message}")
            for issue in _check_shape(candidate)]


def validate(document, registries):
    """Check an editable copy. Preserve original paths through canonicalization."""
    declaration = freeze(redact(document))
    errors = _check_shape(document)
    if not errors and "procedure" in registries:
        procedure = document["algorithm"]["procedure"]
        name = procedure["_target_"]
        try:
            canonical = registries["procedure"].entry(name).name
        except KeyError:
            pass  # Resolution reports unknown selectors alongside their siblings.
        else:
            if name != canonical:
                procedure["_target_"] = canonical
                errors.extend(_check_shape(document))
    if errors:
        empty = MappingProxyType({})
        return Report(declaration, declaration, tuple(errors), empty, None, empty)

    submitted = document["algorithm"]["procedure"]
    tol = document.setdefault("tol", _VALIDATOR.schema["properties"]["tol"]["default"])
    resolver = Resolver(registries, errors, tol=tol)
    resolver.resolve(document)
    defaults = _procedure_defaults(document, submitted)
    errors.extend(defaults)
    procedure = document["algorithm"]["procedure"]
    if not defaults and procedure["_target_"] == "trainer":
        resolver.trainer_slots(procedure)
    if not errors:
        metadata = {path: entry.metadata for path, entry in resolver.entries.items()}
        errors.extend(compatibility(document, metadata))
    effective = freeze(redact(document))
    requests = {name: Request(**spec) for name, spec in effective["problem"]["requests"].items()}
    spec = effective["representation"]
    representation = Representation(spec["inputs"], spec.get("targets", MappingProxyType({})))
    deferred = (
        Issue("prepare", "BINDING", "/data", "Check the snapshot, keys, units and split membership.",
              "bound observations", None, "Validate during data binding."),
        Issue("prepare", "BINDING", "/precision", "Check effective numerical precision.",
              document["precision"], None, "Verify on the selected backend before fitting."),
    )
    return Report(declaration, effective, tuple(errors), MappingProxyType(requests),
                  representation, MappingProxyType(resolver.entries), deferred)
