"""Read-only host observations and the in-memory execution record."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Literal

from jrt.utils.issues import Issue


def _count(value):
    return type(value) is int and value >= 0


def _scalar(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def _snapshot(values, valid, label):
    if not isinstance(values, Mapping):
        raise TypeError(f"Expected a mapping of {label}.")
    copy = dict(values)
    for key, value in copy.items():
        if type(key) is not str or not key or not valid(value):
            raise ValueError(f"Expected named {label}.")
    return MappingProxyType(copy)


def _references(values):
    return _snapshot(values, lambda ref: type(ref) is str, "artifact references")


@dataclass(frozen=True, slots=True)
class StepResult:
    """Report one logical transition using host values.

    Parameters
    ----------
    consumed : int
        Number of observations consumed, including on a skip.
    status : {'completed', 'skipped'}
        A skipped batch requires a reason and cannot report an update.
    updates, draws : mapping of str to int
        Nonnegative counts by update rule and by stream in its named unit.
    statistics, diagnostics : mapping of str to int or float
        Finite scalar summaries supplied by the adapter. The host records
        them verbatim. Reductions and numerical checks belong to the adapter.
    reason : str, optional
        Public explanation for a skip.
    """

    consumed: int
    status: Literal["completed", "skipped"] = "completed"
    updates: Mapping[str, int] = field(default_factory=dict)
    draws: Mapping[str, int] = field(default_factory=dict)
    statistics: Mapping[str, int | float] = field(default_factory=dict)
    diagnostics: Mapping[str, int | float] = field(default_factory=dict)
    reason: str | None = None

    def __post_init__(self):
        if not _count(self.consumed) or self.status not in ("completed", "skipped"):
            raise ValueError("Expected completed or skipped and a nonnegative observation count.")
        for key in ("updates", "draws"):
            object.__setattr__(self, key, _snapshot(getattr(self, key), _count, "counts"))
        for key in ("statistics", "diagnostics"):
            object.__setattr__(self, key, _snapshot(getattr(self, key), _scalar, "finite scalars"))
        if self.status == "skipped":
            if type(self.reason) is not str or not self.reason.strip() or any(self.updates.values()):
                raise ValueError("A skip needs a reason and zero updates.")
        elif self.reason is not None:
            raise ValueError("Only a skip has a reason.")


@dataclass(frozen=True, slots=True, kw_only=True)
class Progress:
    """Read the budget and counters at one host boundary.

    Notes
    -----
    Direct fits have no budget. Iterative fits have one positive limit.
    Epochs count exhausted iterators. Steps count completed transitions.
    Both counter mappings are owned snapshots.
    """

    max_epochs: int | None = None
    max_steps: int | None = None
    epochs: int = 0
    steps: int = 0
    skipped: int = 0
    consumed: int = 0
    updates: Mapping[str, int] = field(default_factory=dict)
    draws: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self):
        for key in ("max_steps", "max_epochs"):
            value = getattr(self, key)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"Expected a positive integer for {key}.")
        if self.max_steps is not None and self.max_epochs is not None:
            raise ValueError("Supply only one budget.")
        if not all(map(_count, (self.epochs, self.steps, self.skipped, self.consumed))):
            raise ValueError("Expected nonnegative progress counters.")
        for key in ("updates", "draws"):
            object.__setattr__(self, key, _snapshot(getattr(self, key), _count, "counts"))


@dataclass(frozen=True, slots=True)
class FitReport:
    """Identify why fitting ended, its final counters and any selection reference."""

    reason: str
    progress: Progress = field(default_factory=Progress)
    selection: str | None = None

    def __post_init__(self):
        if type(self.reason) is not str or not self.reason.strip():
            raise ValueError("Supply a termination reason.")
        if self.selection is not None and type(self.selection) is not str:
            raise TypeError("Expected a selection reference.")


@dataclass(frozen=True, slots=True)
class Event:
    """Observe a host boundary without access to a job, batch or fitted state.

    Step and skip events carry a result. Evaluation events carry a split
    and a snapshot of the returned metrics. Failures carry a diagnostic.
    """

    name: str
    progress: Progress
    result: StepResult | None = None
    split: str | None = None
    metrics: Mapping[str, int | float] = field(default_factory=dict)
    issue: Issue | None = None

    def __post_init__(self):
        object.__setattr__(self, "metrics", _snapshot(self.metrics, _scalar, "finite metrics"))


class Recorder:
    """Keep events in arrival order for inspection, including after a failure."""

    def __init__(self):
        self._events = []

    def on_event(self, event: Event) -> None:
        """Append a read-only observation."""
        self._events.append(event)

    @property
    def events(self) -> tuple[Event, ...]:
        """Return a snapshot of the event sequence so far."""
        return tuple(self._events)


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionRecord:
    """Inspect the outcome after cleanup.

    Notes
    -----
    A failed execution retains its history and any completed fit report.
    Only success publishes the opaque export and artifact references.
    The adapter owns the exported object and must keep it usable after close.
    Warnings identify observers that could not receive the terminal event.
    """

    status: Literal["completed", "failed"]
    events: tuple[Event, ...]
    fit: FitReport | None
    metrics: Mapping[str, int | float] = field(default_factory=dict)
    artifacts: Mapping[str, str] = field(default_factory=dict)
    fitted: object = field(default=None, repr=False)
    issue: Issue | None = None
    warnings: tuple[Issue, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "metrics", _snapshot(self.metrics, _scalar, "finite metrics"))
        object.__setattr__(self, "artifacts", _references(self.artifacts))

    @property
    def progress(self) -> Progress:
        """Return the last observed counters, even when fitting failed."""
        return self.events[-1].progress
