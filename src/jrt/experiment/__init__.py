"""Select and validate a study before opening observations."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType

from jrt.data import availability

from .components import registries as default_registries
from .config import ConfigError, Issue, select, thaw
from .fitted import Fitted, StudyError
from .resolution import discover
from .validation import Report, validate

__all__ = ["ConfigError", "Experiment", "Fitted", "Issue", "Report", "StudyError"]


@dataclass(frozen=True, init=False)
class Experiment:
    """Describe a study with an owned snapshot of its settings.

    Parameters
    ----------
    config : mapping or path, optional
        A versioned document or YAML file. Alternatively pass the study fields
        by keyword to use schema version 3.0-draft.2.
        The optional field ``tol`` is a finite nonnegative comparison tolerance.
        Its default is 0.0 at either precision. Components marked with
        ``comparison_tol=True`` inherit it unless given an explicit ``tol``.
    name : str, optional
        Required when selecting from multiple documents or using keyword fields.
    base_dir : path-like, optional
        Base for relative dataset paths in Python mappings. A YAML file
        supplies its own parent directory.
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
    _base_dir: Path | None = field(repr=False)
    _registries: Mapping = field(repr=False, compare=False)

    def __init__(self, config=None, /, *, name=None, registries=None, base_dir=None, **settings):
        if config is None:
            config = {"schema_version": "3.0-draft.2", "name": name, **settings}
        elif settings:
            raise TypeError("Supply a mapping or keyword settings.")
        object.__setattr__(self, "config", select(config, name))
        if not isinstance(config, Mapping):
            if base_dir is not None:
                raise ValueError("The configuration file already supplies its base directory.")
            base_dir = Path(config).absolute().parent
        object.__setattr__(self, "_base_dir", Path(base_dir).absolute() if base_dir is not None else None)
        slots = default_registries(registries or {})
        object.__setattr__(self, "_registries", MappingProxyType(discover(slots)))

    @classmethod
    def from_config(cls, source, *, name=None, registries=None, base_dir=None):
        """Select a document from a YAML path or one parsed mapping.

        Parameters
        ----------
        source : str, path-like or mapping
            UTF-8 configuration file or one versioned document.
        name : str, optional
            Unique document name. Required for a multi-document file.
        registries : mapping, optional
            Trusted registrations, as for Experiment.
        base_dir : path-like, optional
            Resolve relative dataset paths in a Python mapping against this directory.

        Raises
        ------
        ConfigError
            Malformed source, duplicate keys or names, or ambiguous selection.
        """
        return cls(source, name=name, registries=registries, base_dir=base_dir)

    @property
    def name(self):
        """Return the selected document name."""
        return self.config["name"]

    def to_config(self):
        """Return a fresh editable copy of the original settings."""
        return thaw(self.config)

    def replace(self, **changes):
        """Return a new study replacing the supplied top-level fields."""
        return type(self)({**self.config, **changes}, registries=self._registries,
                          base_dir=self._base_dir)

    def validate(self) -> Report:
        """Collect static issues and pending checks without building components.

        Returns
        -------
        Report
            An owned snapshot of the submitted and effective settings with
            common credentials masked. The effective settings include the
            experiment and component tolerances after resolution.
            A malformed built-in procedure gives
            CONFIG_SHAPE. A registered default that invalidates an otherwise
            valid procedure gives REGISTRY_OPTION.
        """
        report, _ = self._resolve()
        return report

    def _resolve(self):
        document = self.to_config()
        report = validate(document, self._registries)
        if report.ok and report._entries["/data/dataset"].metadata.get("table"):
            path = report.effective["data"]["dataset"].get("path")
            recovery = ("Supply a bound table and preserve its snapshot for replay."
                        if report._entries["/data/dataset"].metadata.get("bound")
                        else availability(None, path))
            report = replace(report, recovery=recovery)
        return report, document

    def describe(self, *, source=None) -> Report:
        """Inspect settings and input recovery limits without consuming source."""
        report = self.validate()
        if source is not None and report.recovery:
            return replace(report, recovery=availability(source, None))
        return report

    def prepare(self, *, source=None):
        """Validate again and bind fresh state for one direct or iterative execution.

        Parameters
        ----------
        source : BoundTable or iterable of mappings, optional
            For the table selector, pass a bound table. The housing example
            also accepts finite rows when the declaration has no CSV path.
            Binding consumes the stream and closes it if it has a close method.

        Raises
        ------
        StudyError
            Invalid settings, unavailable source, partition or numerical backend.
        """
        from .preparation import prepare

        report, document = self._resolve()
        return prepare(report, document, source, self._base_dir)

    def run(self, *, source=None, retain_predictions=True, run_dir=None):
        """Prepare afresh and execute once, retaining keyed predictions by default."""
        if type(retain_predictions) is not bool:
            raise TypeError("retain_predictions must be a boolean.")
        return self.prepare(source=source).run(retain_predictions=retain_predictions, run_dir=run_dir)

    def resume(self, path, *, source=None, run_dir=None, retain_predictions=True):
        """Continue a compatible training checkpoint in a fresh run folder.

        Supply the original replayable rows or reopen the declared CSV.
        A completed budget proceeds directly to selection and evaluation.
        """
        if type(retain_predictions) is not bool or path is None:
            raise TypeError("Supply a checkpoint path and Boolean retention choice.")
        from .preparation import prepare

        report, document = self._resolve()
        prepared = prepare(report, document, source, self._base_dir, resume=path)
        return prepared._execute(retain_predictions, run_dir, "resume", path)

    def restart(self, path, *, source=None, run_dir=None, retain_predictions=True):
        """Start new training from a fitted export with fresh counters and moments."""
        if type(retain_predictions) is not bool:
            raise TypeError("retain_predictions must be a boolean.")
        return self.prepare(source=source)._execute(retain_predictions, run_dir, "restart", path)

    @classmethod
    def rerun(cls, path, *, source=None, run_dir=None, registries=None, base_dir=None):
        """Refit a recorded declaration from scratch with its original inputs.

        Supply trusted registrations again, and base_dir for a relative CSV
        in the recorded mapping. Check the effective computation, environment,
        partition and source before fitting. The original folder is read only.
        """
        from .record import identity, read_record

        record = read_record(path)
        study = cls(record["declaration"], registries=registries, base_dir=base_dir)
        prepared = study.prepare(source=source)
        try:
            current = identity(prepared.describe(), prepared._module is not None)
            if current != record["identity"]:
                raise ValueError("Rerun inputs, environment or resolved computation differ.")
            return prepared._execute(record["retain_predictions"], run_dir, "rerun", path)
        finally:
            prepared.close()
