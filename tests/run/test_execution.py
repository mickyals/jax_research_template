"""Exercise the host through ordinary callables. No experiment adapter is needed."""

from types import SimpleNamespace

import pytest

from jrt.run import (
    DirectJob, ExecutionError, FitReport, IterativeJob, Progress, Recorder, StepResult, execute,
)


def test_direct_solves_once_without_training_hooks(monkeypatch):
    """ARC-02. A solver needs neither an iterator nor a trainer."""
    calls = []
    observer = Recorder()

    def forbidden(*args, **kwargs):
        raise AssertionError("Direct solve entered training")

    def solve():
        calls.append("solve")
        return FitReport(reason="solved")

    job = SimpleNamespace(
        kind="direct", solve=solve, batches=forbidden, step=forbidden,
        split="test", evaluate=lambda split: calls.append(split) or {"score": 3},
        export=lambda: calls.append("export") or "fit", close=lambda: calls.append("close"),
        callbacks=(observer,),
    )
    monkeypatch.setattr("jrt.run.execution.Trainer", forbidden)
    record = execute(job)
    assert calls == ["solve", "test", "export", "close"]
    assert record.status == "completed" and record.fit.reason == "solved"
    assert record.fit.progress.steps == record.fit.progress.epochs == 0
    assert record.metrics == {"score": 3} and record.fitted == "fit"
    assert observer.events == record.events
    assert [event.name for event in record.events] == [
        "started", "solved", "evaluated", "exported", "completed",
    ]


@pytest.mark.parametrize("fault", ["solve", "evaluate", "export", "close"])
def test_failure_stops_work_releases_resources_and_withholds_the_export(fault):
    calls = []
    observer = Recorder()
    original = RuntimeError("sensitive detail")

    def operation(name, value=None):
        calls.append(name)
        if name == fault:
            raise original
        return value

    job = DirectJob(solve=lambda: operation("solve", FitReport("solved")),
                    split="test", evaluate=lambda split: operation("evaluate", {"score": 2}),
                    export=lambda: operation("export", "fit"), close=lambda: operation("close"),
                    callbacks=(observer,))
    with pytest.raises(ExecutionError) as error:
        execute(job)
    order = ["solve", "evaluate", "export", "close"]
    assert calls == order[:min(order.index(fault) + 1, 3)] + ["close"]
    record = error.value.record
    assert error.value.__cause__ is original
    assert record.status == "failed" and record.fitted is None
    assert record.issue.stage == "execute" and record.issue.path == f"/{fault}"
    assert "sensitive detail" not in repr(record)
    assert record.events == observer.events
    assert [e.name for e in record.events][-1] == "failed"
    assert not any(e.name == "completed" for e in record.events)


def test_step_failure_closes_stream_before_job_and_preserves_last_complete_boundary():
    calls = []

    def batches(epoch):
        try:
            yield "ok"
            yield "invalid"
            pytest.fail("Read past failed step")
        finally:
            calls.append("release")

    def step(batch):
        calls.append(batch)
        if batch == "invalid":
            raise ValueError("invalid mask")
        return StepResult(2, updates={"main": 3})

    job = IterativeJob(batches=batches, step=step, max_epochs=1, split="test",
                       evaluate=pytest.fail, export=pytest.fail, close=lambda: calls.append("close"))
    with pytest.raises(ExecutionError) as error:
        execute(job)
    assert calls == ["ok", "invalid", "release", "close"]
    record = error.value.record
    assert record.status == "failed" and record.fit is None
    assert record.issue.code == "STEP_FAILED" and record.issue.path == "/step"
    assert record.progress == Progress(max_epochs=1, steps=1, consumed=2, updates={"main": 3})
    assert [event.name for event in record.events] == ["started", "step", "failed"]


def test_cleanup_failure_cannot_hide_the_original_failure():
    def fail():
        raise ArithmeticError

    def close():
        raise OSError

    job = DirectJob(solve=fail, close=close, split="test", evaluate=pytest.fail, export=pytest.fail)
    with pytest.raises(ExecutionError) as error:
        execute(job)
    assert error.value.issue.path == "/solve"
    assert [type(e) for e in error.value.__cause__.exceptions] == [ArithmeticError, OSError]


def test_observer_failure_still_closes_and_notifies_other_observers():
    calls = []
    observer = Recorder()

    def fail(event):
        if event.name in ("solved", "failed"):
            raise ValueError(event.name)

    job = DirectJob(solve=lambda: FitReport("solved"), split="test", evaluate=pytest.fail,
                    export=pytest.fail, close=lambda: calls.append("close"),
                    callbacks=(SimpleNamespace(on_event=fail), observer))
    with pytest.raises(ExecutionError) as error:
        execute(job)
    assert calls == ["close"] and error.value.issue.path == "/callback"
    assert error.value.__cause__.args == ("solved",)
    assert observer.events[-1].name == "failed"


def test_terminal_observer_failure_cannot_turn_success_into_a_second_outcome():
    observer = Recorder()

    def fail(event):
        if event.name == "completed":
            raise ValueError("could not display final status")

    job = DirectJob(solve=lambda: FitReport("solved"), split="test", evaluate=lambda split: {},
                    export=lambda: "fit", close=lambda: None,
                    callbacks=(SimpleNamespace(on_event=fail), observer))
    record = execute(job)
    assert record.fitted == "fit" and record.status == "completed"
    assert [e.name for e in observer.events][-1] == "completed"
    assert observer.events == record.events
    warning, = record.warnings
    assert warning.path == "/callbacks/0" and warning.actual == "ValueError"


def test_invalid_artifacts_fail_at_export_before_publishing_success():
    job = DirectJob(solve=lambda: FitReport("solved"), split="test", evaluate=lambda split: {},
                    export=lambda: "fit", close=lambda: None, artifacts={"fit": []})
    with pytest.raises(ExecutionError) as error:
        execute(job)
    assert error.value.issue.path == "/export"
    assert [e.name for e in error.value.record.events] == ["started", "solved", "evaluated", "failed"]


def test_unsupported_resume_cannot_silently_start_a_new_fit():
    closed = []
    job = DirectJob(solve=pytest.fail, evaluate=pytest.fail, export=pytest.fail,
                    split="test", close=lambda: closed.append(True))
    with pytest.raises(ExecutionError) as error:
        execute(job, resume="checkpoint")
    assert isinstance(error.value.__cause__, NotImplementedError)
    assert closed == [True]


def test_host_guide():
    import doctest
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "docs/guides/run.md"
    result = doctest.testfile(str(path), module_relative=False, encoding="utf-8")
    assert result.attempted and not result.failed
