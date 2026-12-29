"""Execute behaviour supplied by an adapter and always release its resources."""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import ClassVar, Literal, Protocol

from jrt.utils.issues import Issue

from .records import Event, ExecutionRecord, FitReport, Progress, Recorder, StepResult, _references
from .trainer import Trainer, _budget, _closing


class _Observer(Protocol):
    def on_event(self, event: Event) -> None: ...


@dataclass(frozen=True, kw_only=True)
class _Job:
    split: Literal["train", "validation", "test"]
    evaluate: Callable[[str], Mapping[str, int | float]]
    export: Callable[[], object]
    close: Callable[[], None]
    callbacks: tuple[_Observer, ...] = ()
    artifacts: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class DirectJob(_Job):
    """Supply a single solve and the operations shared by both fitting routes.

    Parameters
    ----------
    solve : callable
        Fit once and return a FitReport without training counters.
    split : {'train', 'validation', 'test'}
        Permitted final evaluation split.
    evaluate : callable
        Accept a split name and return named finite scalar metrics.
    export : callable
        Return the fitted object for use after cleanup.
    close : callable
        Release resources acquired by the adapter.
    callbacks : iterable, optional
        Observers implementing on_event(event), called in order.
    artifacts : mapping of str to str, optional
        Adapter-owned references copied after export and before close.
    """

    kind: ClassVar[Literal["direct"]] = "direct"
    solve: Callable[[], FitReport]


@dataclass(frozen=True, kw_only=True)
class IterativeJob(_Job):
    """Supply an iterator and a step alongside the shared DirectJob operations.

    Parameters
    ----------
    batches : callable
        Return a fresh iterator for a zero-based epoch index.
    step : callable
        Consume one batch and return a StepResult.
    max_steps, max_epochs : int, optional
        Supply exactly one positive budget.
    validate_every : 'epoch', int or None, optional
        Observe validation at exhaustion or every given number of completed
        steps. None disables intermediate evaluation. Export uses the last fit.
    finite : bool, optional
        True for finite epochs. An unbounded stream needs a step limit and
        must complete every step until a skip policy is available.
    """

    kind: ClassVar[Literal["iterative"]] = "iterative"
    batches: Callable[[int], Iterator]
    step: Callable[[object], StepResult]
    max_steps: int | None = None
    max_epochs: int | None = None
    validate_every: Literal["epoch"] | int | None = None
    finite: bool = True


class ExecutionError(RuntimeError):
    """Inspect a failed execution through record and its original exception through __cause__."""

    def __init__(self, record: ExecutionRecord):
        self.record = record
        self.issue = record.issue
        super().__init__(f"{self.issue.code} {self.issue.path} {self.issue.message}")


def _finish(history, callbacks, event):
    """Publish one outcome. A notification error cannot reverse it."""
    history.on_event(event)
    warnings = []
    for index, observer in enumerate(callbacks):
        try:
            observer.on_event(event)
        except Exception as exc:
            warnings.append(Issue(
                "execute", "CALLBACK_FAILED", f"/callbacks/{index}",
                "Observer failed during terminal notification.", event.name,
                type(exc).__name__, "Check the observer before the next run.",
            ))
    return tuple(warnings)


def execute(job: DirectJob | IterativeJob, *, resume=None) -> ExecutionRecord:
    """Run an already prepared job through fitting, final evaluation, export and cleanup.

    Parameters
    ----------
    job : DirectJob or IterativeJob
        A bundle of callables or an adapter exposing the same attributes.
        The caller supplies fresh state for each execution.
    resume : None
        Checkpoint restoration is unavailable. A supplied reference fails
        before solving or opening an iterator.

    Returns
    -------
    ExecutionRecord
        In-memory evidence and the opaque fitted export.

    Raises
    ------
    ExecutionError
        An operation failed. The record identifies the failure without
        copying potentially sensitive exception text into the history.
    """
    history = Recorder()
    callbacks = ()
    progress = Progress()
    fit = None
    operation = "job"

    def emit(event):
        nonlocal progress, operation
        progress = event.progress
        history.on_event(event)
        previous = operation
        operation = "callback"
        for observer in callbacks:
            observer.on_event(event)
        operation = previous

    try:
        with _closing(job.close):
            if resume is not None:
                operation = "resume"
                raise NotImplementedError("Checkpoint restoration is unavailable.")
            kind = job.kind
            split = job.split
            if split not in ("train", "validation", "test"):
                raise ValueError("Unknown final evaluation split.")
            callbacks = tuple(getattr(job, "callbacks", ()))
            if kind == "direct":
                emit(Event("started", progress))
                operation = "solve"
                solved = job.solve()
                if not isinstance(solved, FitReport) or solved.progress != progress:
                    raise TypeError("solve must return a FitReport without training counters.")
                fit = solved
                emit(Event("solved", progress))
            elif kind == "iterative":
                operation = "budget"
                progress = _budget(job)
                emit(Event("started", progress))
                trainer = Trainer(on_event=emit)
                operation = "fit"
                fit = trainer.fit(job, progress=progress)
            else:
                raise ValueError("Expected a direct or iterative job.")

            operation = "evaluate"
            evaluation = Event("evaluated", progress, split=split, metrics=job.evaluate(split))
            emit(evaluation)
            operation = "export"
            fitted = job.export()
            artifacts = _references(getattr(job, "artifacts", {}))
            emit(Event("exported", progress))
            operation = "close"
    except Exception as exc:
        if operation == "fit":
            operation = trainer.operation
        code = "STEP_FAILED" if operation in ("step", "epoch") else "EXECUTION_FAILED"
        issue = Issue("execute", code, f"/{operation}", f"Failed during {operation}.",
                      "successful completion", type(exc).__name__,
                      "Inspect the chained exception and last recorded progress.")
        warnings = _finish(history, callbacks, Event("failed", progress, issue=issue))
        record = ExecutionRecord(status="failed", events=history.events, fit=fit,
                                 issue=issue, warnings=warnings)
        raise ExecutionError(record) from exc
    warnings = _finish(history, callbacks, Event("completed", progress))
    return ExecutionRecord(status="completed", events=history.events, fit=fit, warnings=warnings,
                           metrics=evaluation.metrics, fitted=fitted, artifacts=artifacts)
