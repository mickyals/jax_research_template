"""Compare independent schedules with the observed calls and host counters."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from jrt.run import ExecutionError, IterativeJob, Progress, Recorder, StepResult, Trainer, execute


def test_two_finite_epochs_preserve_the_tail_and_each_clock():
    """ARC-02. Three items, batch size two. Each epoch has a singleton tail."""
    calls = []
    observer = Recorder()
    parameters = []
    metrics = {}
    artifacts = {}

    def batches(epoch):
        calls.append(("open", epoch))
        items = (1, 2, 3)
        for start in range(0, len(items), 2):
            yield items[start:start + 2]

    def step(batch):
        calls.append(batch)
        parameters.extend(batch)
        return StepResult(len(batch), updates={"a": 2, "b": 1}, draws={"noise": 3},
                          statistics={"sum": sum(batch)}, diagnostics={"size": len(batch)})

    def evaluate(split):
        calls.append(split)
        metrics["seen"] = len(parameters)
        return metrics

    def export():
        calls.append("export")
        artifacts["weights"] = "fit-4"
        return tuple(parameters)

    def close():
        calls.append("close")
        metrics.clear()
        parameters.clear()
        artifacts.clear()

    job = IterativeJob(batches=batches, step=step, max_epochs=2, validate_every="epoch",
                       evaluate=evaluate, split="test", export=export, artifacts=artifacts,
                       callbacks=(observer,), close=close)
    record = execute(job)
    assert calls == [
        ("open", 0), (1, 2), (3,), "validation",
        ("open", 1), (1, 2), (3,), "validation", "test", "export", "close",
    ]
    assert record.fit.reason == "max_epochs" and record.fit.progress == record.progress
    assert record.progress == Progress(max_epochs=2, steps=4, epochs=2, consumed=6,
                                       updates={"a": 8, "b": 4}, draws={"noise": 12})
    assert record.fitted == (1, 2, 3, 1, 2, 3) and record.artifacts == {"weights": "fit-4"}
    assert record.metrics == {"seen": 6}
    assert observer.events == record.events
    assert [(e.name, e.progress.epochs, e.progress.steps) for e in record.events] == [
        ("started", 0, 0), ("step", 0, 1), ("step", 0, 2), ("epoch", 1, 2),
        ("validated", 1, 2), ("step", 1, 3), ("step", 1, 4), ("epoch", 2, 4),
        ("validated", 2, 4), ("evaluated", 2, 4), ("exported", 2, 4), ("completed", 2, 4),
    ]
    assert [e.metrics["seen"] for e in observer.events if e.metrics] == [3, 6, 6]
    assert [e.result.statistics["sum"] for e in observer.events if e.result] == [3, 3, 3, 3]
    assert [e.result.diagnostics["size"] for e in observer.events if e.result] == [2, 1, 2, 1]


def test_step_limit_crosses_epochs_without_consuming_an_extra_batch():
    calls = []

    def stream(epoch):
        try:
            if epoch == 0:
                yield "first"
                yield "masked"
            else:
                yield "last"
                pytest.fail("Read beyond budget")
        finally:
            calls.append(("release", epoch))

    def step(batch):
        calls.append(batch)
        if batch == "masked":
            return StepResult(2, "skipped", reason="empty group", draws={"samples": 2})
        return StepResult(1, updates={"rule": 1})

    # Keep both iterators alive. Garbage collection could otherwise hide
    # an omitted close when the trainer returns in the middle of an epoch.
    streams = [stream(0), stream(1)]
    job = IterativeJob(batches=streams.__getitem__, step=step, max_steps=2, validate_every=2,
                       split="test", evaluate=lambda split: calls.append(split) or {},
                       export=lambda: "fit", close=lambda: calls.append("close"))
    record = execute(job)
    assert calls == [
        "first", "masked", ("release", 0), "last", "validation", ("release", 1), "test", "close",
    ]
    assert record.fit.reason == "max_steps"
    assert record.progress == Progress(max_steps=2, epochs=1, steps=2, skipped=1, consumed=4,
                                       updates={"rule": 2}, draws={"samples": 2})
    skipped, = [e for e in record.events if e.name == "skipped"]
    assert skipped.result.reason == "empty group"
    assert skipped.progress.steps == 1 and skipped.progress.updates == {"rule": 1}


def test_iterative_adapter_can_omit_inactive_options():
    job = SimpleNamespace(kind="iterative", batches=lambda epoch: iter([42]),
                          step=lambda batch: StepResult(1), max_epochs=1, split="test",
                          evaluate=lambda split: {}, export=lambda: "fit", close=lambda: None)
    assert execute(job).progress == Progress(max_epochs=1, epochs=1, steps=1, consumed=1)


def test_observer_cannot_change_the_schedule_or_an_earlier_snapshot():
    counts = {"main": 1}
    held = []

    class Observer:
        def on_event(self, event):
            if event.name == "step":
                with pytest.raises(FrozenInstanceError):
                    event.progress.steps = 20
                with pytest.raises(TypeError):
                    event.progress.updates["main"] = 30
                with pytest.raises(TypeError):
                    event.result.updates["main"] = 40
                held.append(event)
                counts["main"] += 1
            return "stop"

    job = IterativeJob(batches=lambda epoch: iter([1, 2]),
                       step=lambda batch: StepResult(1, updates=counts),
                       max_epochs=1, callbacks=(Observer(),), split="train",
                       evaluate=lambda split: {}, export=lambda: 2, close=lambda: None)
    record = execute(job)
    assert [e.result.updates["main"] for e in held] == [1, 2]
    assert [e.progress.updates["main"] for e in held] == [1, 3]
    assert record.progress.steps == 2


@pytest.mark.parametrize("batches", [(), (1, 2)])
def test_exhaustion_without_a_completed_step_fails_in_the_first_epoch(batches):
    closed = []
    job = IterativeJob(batches=lambda epoch: iter(batches),
                       step=lambda batch: StepResult(1, "skipped", reason="masked"),
                       max_steps=1, split="test", evaluate=pytest.fail, export=pytest.fail,
                       close=lambda: closed.append(True))
    with pytest.raises(ExecutionError) as error:
        execute(job)
    record = error.value.record
    assert record.issue.code == "STEP_FAILED" and record.issue.path == "/epoch"
    assert record.progress == Progress(max_steps=1, epochs=1, skipped=len(batches),
                                       consumed=len(batches))
    assert closed == [True]


@pytest.mark.parametrize("options", [
    {}, {"max_steps": 1, "max_epochs": 1}, {"max_steps": True}, {"max_epochs": 0},
    {"max_steps": 1, "validate_every": 0}, {"max_epochs": 1, "finite": False},
    {"max_epochs": 1, "finite": "false"},
])
def test_bad_budget_fails_before_opening_a_stream(options):
    closed = []
    job = IterativeJob(batches=pytest.fail, step=pytest.fail, evaluate=pytest.fail,
                       split="test", export=pytest.fail, close=lambda: closed.append(True), **options)
    with pytest.raises(ExecutionError) as error:
        execute(job)
    assert error.value.issue.path == "/budget"
    assert isinstance(error.value.__cause__, ValueError)
    assert closed == [True]


@pytest.mark.parametrize("options", [
    {"updates": {"main": -1}}, {"draws": {"noise": True}}, {"statistics": {"loss": float("nan")}},
    {"status": "skipped"}, {"status": "skipped", "reason": "masked", "updates": {"main": 1}},
])
def test_invalid_step_cannot_advance_progress(options):
    job = IterativeJob(batches=lambda epoch: iter([1]), step=lambda batch: StepResult(1, **options),
                       max_steps=1, split="test", evaluate=pytest.fail, export=pytest.fail,
                       close=lambda: None)
    with pytest.raises(ExecutionError) as error:
        execute(job)
    assert error.value.issue.code == "STEP_FAILED"
    assert error.value.record.progress == Progress(max_steps=1)


def test_trainer_fit_returns_before_final_evaluation_export_and_job_cleanup():
    job = IterativeJob(batches=lambda epoch: iter([1]), step=lambda batch: StepResult(1),
                       max_steps=1, split="test", evaluate=pytest.fail, export=pytest.fail,
                       close=pytest.fail)
    fit = Trainer().fit(job, progress=Progress(max_steps=1))
    assert fit.progress == Progress(max_steps=1, steps=1, consumed=1)
    with pytest.raises(ValueError, match="fresh progress"):
        Trainer().fit(job, progress=fit.progress)
