"""Iterate over prepared batches without interpreting their contents."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace

from .records import Event, FitReport, Progress, StepResult


@contextmanager
def _closing(close):
    """Keep the original failure visible if releasing a resource also fails."""
    try:
        yield
    except BaseException as primary:
        try:
            close()
        except BaseException as cleanup:
            raise BaseExceptionGroup("Execution and cleanup failed", [primary, cleanup]) from None
        raise
    else:
        close()


def _budget(job):
    progress = Progress(max_steps=getattr(job, "max_steps", None),
                        max_epochs=getattr(job, "max_epochs", None))
    if progress.max_steps is None and progress.max_epochs is None:
        raise ValueError("Supply one positive step or epoch budget.")
    return progress


def _advance(progress, result):
    if not isinstance(result, StepResult):
        raise TypeError("step must return a StepResult.")
    updates = Counter(progress.updates)
    updates.update(result.updates)
    draws = Counter(progress.draws)
    draws.update(result.draws)
    return replace(progress, steps=progress.steps + (result.status == "completed"),
                   skipped=progress.skipped + (result.status == "skipped"),
                   consumed=progress.consumed + result.consumed, updates=updates, draws=draws)


class Trainer:
    """Drive a finite iterative fit and emit observations to the host.

    Parameters
    ----------
    on_event : callable, optional
        Receives an event at each reporting boundary. Its return value is ignored.
    """

    def __init__(self, on_event=None):
        self._emit = on_event if on_event is not None else lambda event: None
        self.operation = "budget"

    def _validate(self, job, progress):
        self.operation = "validation"
        metrics = job.evaluate("validation")
        event = Event("validated", progress, split="validation", metrics=metrics)
        self._emit(event)
        return event.metrics

    def fit(self, job, *, progress: Progress) -> FitReport:
        """Fit from fresh or checked progress, leaving final evaluation and job cleanup to execute.

        Epoch indices start at zero. Each iterator belongs to this call.
        A step limit stops immediately without probing for exhaustion.
        """
        self.operation = "budget"
        checkpoints = getattr(job, "checkpoints", None)
        if checkpoints is None and progress != _budget(job):
            raise ValueError("Expected fresh progress matching the job budget.")
        every = getattr(job, "validate_every", None)
        if every is not None and every != "epoch" and (type(every) is not int or every <= 0):
            raise ValueError("Validation requires 'epoch' or a positive step interval.")
        finite = getattr(job, "finite", True)
        if type(finite) is not bool:
            raise ValueError("Expected a Boolean finite flag.")
        if not finite and (progress.max_epochs is not None or every == "epoch"):
            raise ValueError("An unbounded stream cannot use an epoch budget or cadence.")

        start = checkpoints.start if checkpoints is not None else 0
        while progress.steps != progress.max_steps and progress.epochs != progress.max_epochs:
            self.operation = "batches"
            batches = job.batches(progress.epochs)
            with _closing(getattr(batches, "close", lambda: None)):
                for batch in batches:
                    self.operation = "step"
                    result = job.step(batch)
                    progress = _advance(progress, result)
                    event = "skipped" if result.status == "skipped" else "step"
                    self._emit(Event(event, progress, result=result))
                    if result.status == "skipped":
                        if not finite:
                            raise NotImplementedError("Unbounded skips need a progress policy.")
                    else:
                        metrics = None
                        if type(every) is int and progress.steps % every == 0:
                            metrics = self._validate(job, progress)
                        final = progress.steps == progress.max_steps
                        if checkpoints is not None:
                            self.operation = "checkpoint"
                            checkpoints.boundary(progress, start, metrics, final=final)
                        if final:
                            self.operation = "iterator_close"
                            return FitReport("max_steps", progress)
                    self.operation = "batches"
                self.operation = "iterator_close"

            self.operation = "epoch"
            progress = replace(progress, epochs=progress.epochs + 1)
            self._emit(Event("epoch", progress))
            if progress.steps == start:
                raise ValueError("Epoch exhausted without a completed step.")
            start = progress.steps
            metrics = self._validate(job, progress) if every == "epoch" else None
            if checkpoints is not None:
                self.operation = "checkpoint"
                checkpoints.boundary(progress, start, metrics, epoch=True,
                                     final=progress.epochs == progress.max_epochs)
        return FitReport("max_epochs" if progress.max_epochs else "max_steps", progress)
