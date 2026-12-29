# Run prepared callables

Use `jrt.run.execute` when the operations and their resources are ready.
The host needs no array library. An adapter supplies the work, knows how
to evaluate a permitted split and exports a result that survives cleanup.
The [experiment adapter](experiment.md#recover-a-run) assembles these
operations for housing studies. These examples supply Python callables directly.

## Solve once

This job counts items, evaluates the count and returns it. Closing the
job clears the original list. The exported integer remains available.

```pycon
>>> from jrt.run import DirectJob, FitReport, execute
>>> items = [2, 5, 8]
>>> state = {}
>>> def solve():
...     state["count"] = len(items)
...     return FitReport("solved")
...
>>> job = DirectJob(solve=solve, split="test",
...                 evaluate=lambda split: {"count": state["count"]},
...                 export=lambda: state["count"], close=items.clear)
>>> record = execute(job)
>>> record.status, record.fitted, items
('completed', 3, [])
>>> [event.name for event in record.events]
['started', 'solved', 'evaluated', 'exported', 'completed']

```

## Inspect a finite loop

Each epoch supplies two batches. The singleton at the end still counts
as one completed step. Here validation observes the accumulated count
at epoch boundaries. The final evaluation and export use the last state.

```pycon
>>> from jrt.run import IterativeJob, Recorder, StepResult
>>> seen = []
>>> def batches(epoch):
...     yield (2, 5)
...     yield (8,)
...
>>> def step(batch):
...     seen.extend(batch)
...     return StepResult(consumed=len(batch), updates={"main": 1})
...
>>> observer = Recorder()
>>> job = IterativeJob(batches=batches, step=step, max_epochs=2,
...                    validate_every="epoch", split="test",
...                    evaluate=lambda split: {"seen": len(seen)},
...                    export=lambda: tuple(seen), close=seen.clear,
...                    callbacks=(observer,))
>>> record = execute(job)
>>> record.fit.reason, record.progress.steps, record.progress.consumed
('max_epochs', 4, 6)
>>> [(e.split, e.metrics["seen"]) for e in observer.events if e.metrics]
[('validation', 3), ('validation', 6), ('test', 6)]
>>> record.fitted
(2, 5, 8, 2, 5, 8)

```

Supply either `max_epochs` or `max_steps`. The host requests epoch zero
first. An epoch counts only after exhaustion. At a step limit the host
stops without asking for another batch, even to discover exhaustion.
An integer `validate_every` counts completed steps. Omit it to disable
intermediate evaluation. This setting belongs to the prepared job.

A `StepResult` reports host counts and optional finite scalar summaries.
The host keeps update counts by rule and draw counts by stream. It
performs no averaging. If the adapter has a skip policy, report
`status="skipped"`, a public reason and the number consumed. A skip
advances no optimiser or completed step. A finite epoch with no completed
step fails. Declare an unbounded stream with `finite=False`. Only a step
budget with completing transitions is supported for that stream.

## Ownership and failure

Use fresh live resources for each execution. A job bundles callables
and borrows the adapter's state. The host closes each closable iterator
and then calls the job's `close()` once, including on failure. The lower
level `Trainer.fit(job, progress=...)` owns only the iteration phase.
Use the [housing adapter](experiment.md#recover-a-run) for one-use
preparations and a persistent record.

Observers implement `on_event(event)`. They receive read-only snapshots
and their return values have no effect. A callback error during work
fails the execution. Errors delivering the terminal `completed` or
`failed` event appear in `record.warnings`. Keep names, reasons and
artifact references safe for display. The in-memory history grows with
the number of events.

On an ordinary exception, catch `ExecutionError` and inspect `record`
on the exception. The failed record contains the last observed counters
and an `issue` identifying the operation. The original exception is
available through `__cause__`. A simultaneous cleanup error is retained
alongside it in an exception group. Neither exception's text is copied
to the history. An interrupt still unwinds resources and propagates.

## Publish a training boundary

Supply `IterativeJob` with `checkpoints=Checkpoints(directory, manifest=...,
replayable=True)` and a `providers` callable. Give each run its own new
directory. The adapter owns the computation identity in the manifest and
must establish replayability. Return a mapping of stable names to live
owners. The [tied matrix example](../../tests/recovery/test_state.py) has
one model provider. The [housing adapter](../../src/jrt/experiment/preparation.py)
also supplies optimiser and iterator state.

Each provider declares a format `version` and whether to `export` its state.
Its `describe()` reports the layout. Its `capture()` returns detached, finite
JSON data. Check compatibility in `check(payload)` without changing live
state. Raise on failure or return a report with an `ok` flag. Supply
`check_progress(payloads, progress, epoch_start)` to check relationships
between owners and the host. Only after all checks pass can
`restore(payload)` update a fresh preparation. The job must release the
whole preparation if any operation fails.

The host uses the completed step count for interval checks. An epoch
boundary follows exhaustion. A checkpoint after the last batch can
therefore have a pending exhaustion event. Restoring that boundary
finishes the epoch and any due validation exactly once. Supply
`validate_every` when monitoring, and have validation return the declared
`val/<metric>`. The host publishes latest before applying the selected
export state. Resume with `execute(fresh_job, resume=reference)`.
