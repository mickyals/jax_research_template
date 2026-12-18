"""Look up experiment components by name, validate their options and build them."""

import inspect
import sys
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from difflib import get_close_matches
from functools import partial
from html import escape
from importlib import import_module
from pkgutil import walk_packages
from types import MappingProxyType


_TARGET = "_target_"
_NAME_RULE = "must be a nonempty string with at least one non-whitespace character."


def _valid_name(value: object) -> bool:
    """Reject blank names without changing the spelling used for lookup."""
    return isinstance(value, str) and bool(value.strip())


def _matches(module: str, pattern: str) -> bool:
    """Match an exact name, or include descendants when the pattern ends in '.*'."""
    if pattern.endswith(".*"):
        root = pattern[:-2]
        return module == root or module.startswith(root + ".")
    return module == pattern


def _spelling_hint(name, choices):
    """Suggest one close spelling without changing the requested name."""
    matches = get_close_matches(name, choices, n=1)
    return f" Did you mean {matches[0]!r}?" if matches else ""


@dataclass(frozen=True)
class Entry:
    """Describe a registered callable and its configuration links.

    Parameters
    ----------
    name : str
        Canonical name in the owning registry.
    target : callable
        Original function, class or callable instance.
    description : str, optional
        Human-readable summary shown by ``Registry.describe()``.
    metadata : mapping of str to object, optional
        Properties used to filter entries.
    components : mapping of str to Registry, optional
        Configurable parameter names paired with their child registries.
    aliases : tuple of str, optional
        Alternative names in the same registry.

    Notes
    -----
    Representation invariants

    - The record is frozen and its aliases are stored as a tuple.
    - Metadata and component mappings are shallow, read-only copies.
      Nested values and child registries remain shared, so later
      registrations in a child are visible through this record.
    """

    name: str
    target: Callable
    description: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict)
    components: Mapping[str, "Registry"] = field(default_factory=dict)
    aliases: tuple[str, ...] = ()

    def __post_init__(self):
        # Copy the names so later edits cannot invalidate the registry's index.
        aliases = (self.aliases,) if isinstance(self.aliases, str) else tuple(self.aliases)
        object.__setattr__(self, "aliases", aliases)
        # Freezing a dataclass alone still allows changes inside a dictionary.
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        object.__setattr__(self, "components", MappingProxyType(dict(self.components)))


class Registry:
    """Choose a callable by name and control when it runs.

    Parameters
    ----------
    name : str
        Registry label used in diagnostics and component descriptions.
    kind : {"factory", "function"}, default="factory"
        A factory runs at build time. A function binds its options at build
        time and waits for the caller to supply its inputs.
    contract : iterable of str, optional
        Parameter names every target must declare. In a function registry
        the leading parameters must accept positional arguments in this
        order. They are runtime inputs and cannot be set in the configuration.
        A factory contract checks names only.
    validator : callable, optional
        Receives the entry's metadata on registration and replacement.
        Return None on success and raise an exception on failure.
        Calling ``register`` or ``replace`` on this registry inside the
        validator raises ``RuntimeError``. Other registries remain independent.
    modules : str or iterable of str, optional
        Modules permitted to register or replace entries. The first lookup
        imports all listed modules. A trailing ``.*`` includes the package
        and its descendants. An empty list permits all callers and imports
        nothing.

    Raises
    ------
    ValueError
        If the registry kind is unknown.
    TypeError
        If the supplied validator is not callable.

    Notes
    -----
    Representation invariants

    - Names and aliases are strings with at least one non-whitespace character.
      Each canonical name is the key of one entry with that same name.
    - Canonical names and aliases are disjoint within this registry.
    - Each alias points to exactly one existing entry. The aliases listed
      by an entry are exactly the aliases that point back to it.
    - Each callable object belongs to at most one entry in this registry.
      Distinct objects may compare equal.

    A function's leading positional parameters match its contract in order.
    The registry blocks nested writes while collecting and checking a candidate,
    including iteration over aliases. A rejected candidate leaves both mappings
    intact. Pending discovery runs before preparing a replacement.
    The validator can inspect already loaded entries. The registry does
    not synchronise writes across threads.

    Terminal and notebook displays show only current registrations. They
    flag pending imports and leave module loading to the first lookup.

    Examples
    --------
    >>> transforms = Registry("transforms", kind="function", contract=("x",))
    >>> def scale(x, *, factor=1):
    ...     return x * factor
    >>> transforms.register("scale", scale, aliases=("multiply",))
    >>> transforms.resolve("multiply")
    {'factor': 1}
    >>> double = transforms.build("scale", factor=2)
    >>> double(3)
    6
    """

    def __init__(
        self, name, *, kind="factory", contract=(), validator=None, modules=()
    ):
        if kind not in ("factory", "function"):
            raise ValueError(
                f"Registry kind must be 'factory' or 'function', got {kind!r}."
            )
        if validator is not None and not callable(validator):
            raise TypeError("Registry validator must be callable.")

        self.name = name
        self.kind = kind
        self.contract = tuple(contract)
        self.validator = validator
        self.modules = (modules,) if isinstance(modules, str) else tuple(modules)
        self._entries: dict[str, Entry] = {}
        self._aliases: dict[str, str] = {}  # Alias -> canonical entry name.
        self._writing = False
        self._loaded = not self.modules
        # During loading, remember which module registered each new name.
        self._loading: dict[str, str] | None = None

    def __repr__(self) -> str:
        """Summarise the registry's current state for debugging."""
        pending = "" if self._loaded else ", loaded=False"
        return (
            f"Registry(name={self.name!r}, kind={self.kind!r}, "
            f"entries={len(self._entries)}, aliases={len(self._aliases)}{pending})"
        )

    def __str__(self) -> str:
        """Count registered entries and their alternative names separately."""
        entries, aliases = len(self._entries), len(self._aliases)
        pending = "" if self._loaded else " (imports pending)"
        return (
            f"{self.name} ({self.kind}) — "
            f"{entries} {'entry' if entries == 1 else 'entries'}, "
            f"{aliases} {'alias' if aliases == 1 else 'aliases'}{pending}"
        )

    def _repr_html_(self) -> str:
        """Show current entries in a notebook without triggering discovery."""
        # Public lookup methods import pending modules. Read the records directly.
        rows = "".join(
            f'<tr><th scope="row">{escape(entry.name)}</th>'
            f"<td>{escape(', '.join(entry.aliases))}</td>"
            f"<td>{escape(str(entry.description or ''))}</td></tr>"
            for entry in self._entries.values()
        )
        return (
            f"<table><caption>{escape(str(self))}</caption>"
            "<thead><tr><th>Name</th><th>Aliases</th><th>Description</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )

    def _load(self):
        """Import registration modules once, on the first lookup."""
        if self._loaded:
            return
        if self._loading is not None:
            raise RuntimeError(
                f"Cannot query registry {self.name!r} while it is loading."
            )

        self._loading = {}
        try:
            for pattern in self.modules:
                root = pattern.removesuffix(".*")
                module = import_module(root)
                if pattern.endswith(".*") and hasattr(module, "__path__"):
                    for child in walk_packages(module.__path__, prefix=root + "."):
                        import_module(child.name)
            self._loaded = True
        finally:
            if not self._loaded:
                # Python drops failed imports from its cache. Undo their entries
                # so a retry can register them again. Cached siblings won't rerun.
                for name, caller in self._loading.items():
                    if caller not in sys.modules:
                        record = self._entries.pop(name)
                        for alias in record.aliases:
                            del self._aliases[alias]
            self._loading = None

    def _is_option(self, param):
        """Only named keyword parameters outside the runtime inputs are options."""
        if self.kind == "function" and param.name in self.contract:
            return False
        return param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )

    def _validate_signature(self, record):
        """Check the target's declared options, runtime inputs and component links."""
        try:
            parameters = inspect.signature(record.target).parameters
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Cannot inspect {record.name!r} in {self.name!r}. "
                "Use a wrapper with explicit parameters."
            ) from exc

        for param in parameters.values():
            if param.name == _TARGET and self._is_option(param):
                raise ValueError(
                    f"Entry {record.name!r} in {self.name!r} declares {_TARGET!r}, "
                    "which is reserved for registry selection."
                )
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                raise TypeError(
                    f"Entry {record.name!r} in {self.name!r} accepts **{param.name}. "
                    "Declare JRT options explicitly and pass backend settings "
                    "in a named mapping such as backend_options."
                )

        missing = [key for key in self.contract if key not in parameters]
        if missing:
            raise TypeError(
                f"Entry {record.name!r} in {self.name!r} must accept {', '.join(missing)}."
            )

        if self.kind == "function" and self.contract:
            # A partial binds options by keyword. An option before a runtime
            # input would also receive the caller's positional argument.
            leading = tuple(parameters.values())[:len(self.contract)]
            positional = (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            if tuple(p.name for p in leading) != self.contract or any(
                p.kind not in positional for p in leading
            ):
                raise TypeError(
                    f"Entry {record.name!r} in {self.name!r} must start with positional "
                    f"inputs in contract order: {', '.join(self.contract)}."
                )

        for key, registry in record.components.items():
            if key not in parameters or not self._is_option(parameters[key]):
                raise ValueError(
                    f"{key!r} is not a configurable option of {record.name!r}."
                )
            if not isinstance(registry, Registry):
                raise TypeError(f"Component {key!r} must reference a Registry.")

    def _check_write(self, name):
        """Reject nested writes before lookup, then check the caller's module."""
        if self._writing:
            raise RuntimeError(
                f"Cannot modify registry {self.name!r} during entry preparation or validation."
            )
        if not self.modules:
            return None

        # Frame 1 is the public method. Frame 2 is the module calling it.
        caller = sys._getframe(2).f_globals.get("__name__")
        if not caller or not any(_matches(caller, pattern) for pattern in self.modules):
            raise ValueError(
                f"Cannot modify {name!r} in {self.name!r}. "
                f"Module {caller!r} is outside the allowlist {self.modules!r}."
            )
        return caller

    @contextmanager
    def _write_guard(self):
        """Cover caller code in iterables and signature checks as well as validators."""
        self._writing = True
        try:
            yield
        finally:
            self._writing = False

    def register(
        self, name, entry, *, aliases=(), description="", metadata=None, components=None
    ):
        """Validate and store a new entry without running its target.

        Parameters
        ----------
        name : str
            Unique canonical name. Names and aliases share one namespace
            and must contain at least one non-whitespace character.
        entry : callable
            Function, class or callable instance with an inspectable signature.
            Declare each option explicitly. The registry reserves ``_target_``
            for selection. A wrapper may accept a named dictionary and
            unpack it when calling a backend.
        aliases : str or iterable of str, optional
            Additional names that resolve to the same entry.
        description : str, optional
            Summary for the catalogue.
        metadata : mapping of str to object, optional
            Properties checked by the registry validator, if supplied.
        components : mapping of str to Registry, optional
            Parameters whose values should be resolved by child registries.

        Raises
        ------
        ValueError
            For a disallowed caller, duplicate target, invalid or conflicting
            name or alias, reserved option or invalid component link.
        TypeError
            For an invalid target, missing or misordered contract inputs, unrestricted
            keyword arguments or a child that is not a registry.
        RuntimeError
            If called while this registry is preparing another write.

        Notes
        -----
        Metadata validation errors propagate before the entry is stored.
        Use ``replace`` to update an existing entry.
        """
        caller = self._check_write(name)
        with self._write_guard():
            if not _valid_name(name):
                raise ValueError(f"Entry name {name!r} {_NAME_RULE}")
            if name in self._entries or name in self._aliases:
                canonical = self._aliases.get(name, name)
                raise ValueError(
                    f"Name {name!r} is already registered in {self.name!r}. "
                    f"Use replace({canonical!r}, ...) to update the existing entry "
                    "or choose a new name to keep both versions."
                )

            record = Entry(
                name=name,
                target=entry,
                aliases=aliases,
                description=description,
                metadata={} if metadata is None else metadata,
                components={} if components is None else components,
            )
            self._store(record)
            if caller and self._loading is not None:
                self._loading[name] = caller

    def replace(
        self,
        name,
        entry,
        *,
        aliases=None,
        description=None,
        metadata=None,
        components=None,
    ):
        """Update an existing entry while keeping its canonical name.

        Parameters
        ----------
        name : str
            Canonical name or alias of the entry to update.
        entry : callable
            Replacement target. Pass the current target to edit only its fields.
        aliases : str or iterable of str, optional
            Complete replacement set of aliases. Use ``()`` to clear.
        description : str, optional
            New summary. Use an empty string to clear.
        metadata, components : mapping, optional
            Complete replacement mappings. Use ``{}`` to clear a mapping.

        Raises
        ------
        KeyError
            If the name is unknown.
        TypeError, ValueError
            If the candidate fails the same checks as a new registration.
        RuntimeError
            If called while this registry is preparing another write.

        Notes
        -----
        Omitted fields and None inherit the current values. A failed check
        leaves the original entry and aliases intact. Previously built
        functions and objects keep their original bindings.
        """
        self._check_write(name)
        # Discovery may legitimately register the entry we are replacing.
        self._load()
        with self._write_guard():
            previous = self._lookup(name)
            record = Entry(
                name=previous.name,
                target=entry,
                aliases=previous.aliases if aliases is None else aliases,
                description=previous.description if description is None else description,
                metadata=previous.metadata if metadata is None else metadata,
                components=previous.components if components is None else components,
            )
            self._store(record, previous=previous)

    def _store(self, record, *, previous=None):
        """Validate the candidate before changing either lookup dictionary."""
        name = record.name
        if not callable(record.target):
            raise TypeError(
                f"Entry {name!r} must be callable, got {type(record.target).__name__}."
            )

        for registered in self._entries.values():
            if registered is not previous and record.target is registered.target:
                raise ValueError(f"Entry is already registered as {registered.name!r}.")

        # Build the index locally until the whole registration has passed.
        new_aliases = {}
        for alias in record.aliases:
            if not _valid_name(alias):
                raise ValueError(f"Alias {alias!r} {_NAME_RULE}")
            if alias == name or alias in new_aliases:
                raise ValueError(f"Duplicate alias {alias!r} for {name!r}.")
            owner = self._aliases.get(alias)
            if alias in self._entries or (owner is not None and owner != name):
                raise ValueError(f"Alias {alias!r} is already registered.")
            new_aliases[alias] = name

        self._validate_signature(record)

        if self.validator is not None:
            result = self.validator(record.metadata)
            if result is not None:
                raise TypeError("Registry validator must return None or raise an exception.")

        if previous is not None:
            for alias in previous.aliases:
                del self._aliases[alias]
        self._entries[name] = record
        self._aliases.update(new_aliases)

    def entry(self, name) -> Entry:
        """Inspect an entry without building its target.

        Parameters
        ----------
        name : str
            Canonical name or alias.

        Returns
        -------
        Entry
            Stored record with its original target and component links.

        Raises
        ------
        KeyError
            If the name is unknown after loading registration modules.
        """
        self._load()
        return self._lookup(name)

    def _lookup(self, name) -> Entry:
        """Look up a canonical name or an alias in an already loaded registry."""
        canonical = self._aliases.get(name, name)
        if canonical in self._entries:
            return self._entries[canonical]

        message = f"{name!r} is not registered in {self.name!r}."
        choices = self._entries.keys() | self._aliases.keys()
        raise KeyError(message + _spelling_hint(name, choices))

    def get(self, name) -> Callable:
        """Retrieve the original callable without binding any options.

        Parameters
        ----------
        name : str
            Canonical name or alias.

        Returns
        -------
        callable
            The target stored in ``entry(name)``.

        Raises
        ------
        KeyError
            If the name is unknown.
        """
        return self.entry(name).target

    def select(self, **metadata) -> list[str]:
        """Find entries matching every metadata filter.

        Parameters
        ----------
        **metadata : object
            Exact key and value matches. A filter set to None requires the
            entry to declare that key explicitly with the value None.

        Returns
        -------
        list of str
            Matching canonical names in alphabetical order. With no filters,
            all entries match.
        """
        self._load()
        return sorted(
            record.name
            for record in self._entries.values()
            if all(
                key in record.metadata and record.metadata[key] == value
                for key, value in metadata.items()
            )
        )

    def describe(self) -> dict[str, dict]:
        """Describe each entry's configuration without calling its target.

        Returns
        -------
        dict
            Canonical names mapped to aliases, description, configurable
            options, required names, metadata, child registry names, module
            and qualified name. Runtime inputs are excluded from options.

        Notes
        -----
        Required options use None as a placeholder in ``options``. Check
        ``required`` to distinguish them from explicit None defaults. The
        report copies the mappings but shares their underlying values.
        """
        descriptions = {}
        for name in self.select():
            record = self.entry(name)
            target = record.target
            options = {}
            required = []
            for param in inspect.signature(target).parameters.values():
                if not self._is_option(param):
                    continue
                if param.default is inspect.Parameter.empty:
                    required.append(param.name)
                    options[param.name] = None
                else:
                    options[param.name] = param.default

            # A component can point back to this registry. Only show its name.
            descriptions[name] = {
                "aliases": list(record.aliases),
                "description": record.description,
                "options": options,
                "required": required,
                "metadata": dict(record.metadata),
                "components": {
                    key: registry.name for key, registry in record.components.items()
                },
                "module": getattr(target, "__module__", type(target).__module__),
                "qualified_name": getattr(target, "__qualname__", type(target).__qualname__),
            }
        return descriptions

    def resolve(self, /, _target_, **options):
        """Resolve a configuration tree without calling any registered target.

        Parameters
        ----------
        _target_ : str
            Canonical name or alias of the root entry, supplied positionally
            or as the ``_target_`` key in an unpacked configuration.
        **options : object
            Configuration values. A declared component takes a mapping with
            the ``_target_`` key and its own options, or None to disable it.

        Returns
        -------
        dict
            Options with defaults filled in. Each child's ``_target_`` uses
            its canonical name. The root selector is omitted. Ordinary
            mappings pass through unchanged. Mutable defaults remain shared
            with the original callable. Treat them as read-only.

        Raises
        ------
        KeyError
            If the root entry is unknown.
        TypeError
            For configuration errors, including unknown child names. Messages
            include paths from the root so multiple problems can be fixed at once.
        """
        if not _valid_name(_target_):
            raise TypeError(f"{_TARGET} {_NAME_RULE}")
        errors = []
        record = self.entry(_target_)
        resolved = self._resolve_tree(record, options, _target_, errors, ())
        if errors:
            raise TypeError("\n".join(errors))
        return resolved

    def _resolve_tree(self, record, options, path, errors, ancestors):
        """Resolve this entry, then ask each child registry to do the same."""
        resolved = self._resolve_options(record, options, path, errors)

        # Base case: a leaf has no components, so the loop runs zero times.
        for key, registry in record.components.items():
            config = resolved.get(key)
            if config is None:
                continue

            child_path = f"{path}.{key}"
            if not isinstance(config, Mapping):
                errors.append(f"{child_path} must be a mapping with {_TARGET!r}.")
                continue

            # A shared config is fine in two branches, but not inside itself.
            if any(config is parent for parent in ancestors):
                errors.append(f"{child_path} contains a configuration cycle.")
                continue

            child_options = dict(config)
            child_name = child_options.pop(_TARGET, None)
            if not _valid_name(child_name):
                errors.append(f"{child_path}.{_TARGET} {_NAME_RULE}")
                continue
            # Only a missing entry is a config error. Let import errors propagate.
            registry._load()
            try:
                child = registry._lookup(child_name)
            except KeyError as exc:
                errors.append(f"{child_path}.{_TARGET} — {exc.args[0]}")
                continue

            # Recursive step: this call finishes the whole child branch.
            values = registry._resolve_tree(
                child, child_options, child_path, errors, ancestors + (config,)
            )
            resolved[key] = {_TARGET: child.name, **values}

        return resolved

    def _resolve_options(self, record, options, path, errors):
        """Check one level and keep valid options so other branches can be checked."""
        signature = inspect.signature(record.target)
        inputs = self.contract if self.kind == "function" else ()
        valid = {}
        problems = []
        for param in signature.parameters.values():
            if param.name in inputs:
                continue
            required = param.default is inspect.Parameter.empty
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                if required:
                    problems.append(
                        f"{path}.{param.name} — Required argument {param.name!r} "
                        "is positional-only."
                    )
                continue

            if self._is_option(param):
                valid[param.name] = param
                if required and param.name not in options:
                    problems.append(
                        f"{path}.{param.name} — Missing required option {param.name!r}."
                    )

        supplied = {}
        for option, value in options.items():
            if option in inputs:
                problems.append(
                    f"{path}.{option} — Input {option!r} must be supplied at call time."
                )
            elif option not in valid:
                hint = _spelling_hint(option, valid) if isinstance(option, str) else ""
                problems.append(f"{path}.{option} — Unknown option {option!r}.{hint}")
            else:
                supplied[option] = value

        if problems:
            header = f"Invalid options for {record.name!r} in {self.name!r}."
            choices = "No options are accepted."
            if valid:
                choices = f"Valid options are {', '.join(valid)}."
            errors.extend([header, *problems, choices])

        # Missing options are already reported. Keep checking the supplied ones.
        option_signature = signature.replace(parameters=valid.values())
        bound = option_signature.bind_partial(**supplied)
        bound.apply_defaults()
        return bound.arguments

    def build(self, /, _target_, **options):
        """Validate the entire configuration before running any factory.

        Parameters
        ----------
        _target_ : str
            Canonical name or alias of the root entry. An option called
            ``name`` is passed to the selected callable.
        **options : object
            Configuration passed to ``resolve``. Child entries build first.

        Returns
        -------
        object or functools.partial
            A factory's result or a function with its options bound.
            A partial allows call-time overrides of bound keyword options.
            Each child registry applies its own build policy.

        Raises
        ------
        KeyError
            If the root entry is unknown.
        TypeError
            If the configuration fails resolution. Exceptions raised by
            factories propagate to the caller.
        """
        resolved = self.resolve(_target_, **options)
        return self._build_tree(self.entry(_target_), resolved)

    def _build_tree(self, record, resolved):
        """Build each child first, then use its result as a parent argument."""
        arguments = dict(resolved)
        for key, registry in record.components.items():
            config = resolved[key]
            if config is None:
                continue

            # Consume only the selector. The child may have its own name option.
            child_options = dict(config)
            child = registry.entry(child_options.pop(_TARGET))
            arguments[key] = registry._build_tree(child, child_options)

        # Leaves arrive here immediately. Parents arrive after all children return.
        if self.kind == "function":
            return partial(record.target, **arguments)
        return record.target(**arguments)
