"""Select and validate a study before opening observations."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .config import ConfigError, Issue, select, thaw
from .resolution import discover
from .validation import Report, validate

__all__ = ["ConfigError", "Experiment", "Issue", "Report"]


@dataclass(frozen=True, init=False)
class Experiment:
    """Describe a study with an owned snapshot of its settings.

    Parameters
    ----------
    config : mapping or path, optional
        A versioned document or YAML file. Alternatively pass the study fields
        by keyword to use schema version 3.0-draft.2.
    name : str, optional
        Required when selecting from multiple documents or using keyword fields.
    registries : mapping, optional
        Trusted component registries keyed by slot. Registries remain
        shared so a new validation sees explicit replacements. Creation
        discovers trusted modules, including children added by other
        registrations. Finish discovery for new links after a registry edit.

    Notes
    -----
    Settings are recursively read-only. A rejected edit leaves the original
    usable. Parsing and validation never bind a dataset or construct a model.
    """

    config: Mapping = field(repr=False)
    _registries: Mapping = field(repr=False, compare=False)

    def __init__(self, config=None, /, *, name=None, registries=None, **settings):
        if config is None:
            config = {"schema_version": "3.0-draft.2", "name": name, **settings}
        elif settings:
            raise TypeError("Supply a mapping or keyword settings.")
        object.__setattr__(self, "config", select(config, name))
        object.__setattr__(self, "_registries", MappingProxyType(discover(registries or {})))

    @classmethod
    def from_config(cls, source, *, name=None, registries=None):
        """Select a document from a YAML path or one parsed mapping.

        Parameters
        ----------
        source : str, path-like or mapping
            UTF-8 configuration file or one versioned document.
        name : str, optional
            Unique document name. Required for a multi-document file.
        registries : mapping, optional
            Trusted registrations, as for Experiment.

        Raises
        ------
        ConfigError
            Malformed source, duplicate keys or names, or ambiguous selection.
        """
        return cls(source, name=name, registries=registries)

    @property
    def name(self):
        """Return the selected document name."""
        return self.config["name"]

    def to_config(self):
        """Return a fresh editable copy of the original settings."""
        return thaw(self.config)

    def replace(self, **changes):
        """Return a new study replacing the supplied top-level fields."""
        return type(self)({**self.config, **changes}, registries=self._registries)

    def validate(self) -> Report:
        """Collect static issues and pending checks without building components.

        Returns
        -------
        Report
            An owned snapshot of the submitted and effective settings with
            common credentials masked. A malformed built-in procedure gives
            CONFIG_SHAPE. A registered default that invalidates an otherwise
            valid procedure gives REGISTRY_OPTION.
        """
        return validate(self.to_config(), self._registries)

    def describe(self) -> Report:
        """Inspect selected components, effective options and unresolved requirements."""
        return self.validate()
