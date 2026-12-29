"""Prove exact continuation with real housing fits and independent fault controls."""

import json
from dataclasses import replace
from pathlib import Path
import random
import subprocess
import sys

import pytest

if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])

import jrt
from jrt.data.stream import TrainingStream
from jrt.experiment import Experiment, Fitted, StudyError
from jrt.experiment.preparation import Prepared
from jrt.ml.state import ParameterState
from jrt.run import ExecutionError, checkpoint


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "docs/jrt-v3/Specifications/JRT-v3-phase-2-examples.yaml"


def rows():
    return [{"house_id": f"H{i}", "x": i / 10, "price": 3 + i / 5} for i in range(10)]


def study(*, interval=None, monitor=True, epochs=4):
    doc = Experiment(EXAMPLES, name="housing_linear").to_config()
    doc["problem"]["evidence"]["inputs"] = ["x"]
    doc["representation"]["inputs"]["standardize"] = []
    doc["data"].update(batch_size=2, sampler={"_target_": "shuffle"},
                       split={"_target_": "random", "train": .6, "validation": .2, "test": .2})
    procedure = {"_target_": "trainer", "max_epochs": epochs,
                 "module": {"_target_": "supervised"},
                 "optimiser": {"_target_": "adam", "learning_rate": .1}}
    options = {"monitor": "val/mae", "mode": "min"} if monitor else {}
    if interval is not None:
        options["every_steps"] = interval
    if options:
        procedure["checkpoint"] = options
    doc["algorithm"]["procedure"] = procedure
    return Experiment(doc)


def boundaries(folder):
    directory = folder / "checkpoints"
    return [(p, *checkpoint.load(p)) for p in directory.glob("*.json") if p.name != "latest.json"]


def trace(monkeypatch, *, insert=False):
    observations = []
    step = Prepared._step

    def observed(self, batch):
        x, y = self._design(batch.records)
        import numpy as np

        gradient = self._module.gradient(x, y, np.asarray(batch.valid))
        result = step(self, batch)
        if insert and not observations:
            self._evaluate("validation", False)
        observations.append({"keys": list(batch.keys), "draws": dict(result.draws),
                             "gradient": gradient.tolist(), "updates": dict(result.updates),
                             "state": {k: p.capture() for k, p in self._providers().items()}})
        return result

    monkeypatch.setattr(Prepared, "_step", observed)
    return observations


def fresh_resume(folder, ref, output):
    root = Path(jrt.__file__).parents[1]
    result = subprocess.run([sys.executable, "-I", "-B", __file__, str(root),
                             str(folder), str(ref), str(output)],
                            text=True, capture_output=True, timeout=90)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _child(folder, ref, output):
    assert Path(jrt.__file__).parents[1] == Path(sys.argv[1])
    parent = json.loads((folder / "manifest.json").read_text())
    with pytest.MonkeyPatch.context() as patch:
        observations = trace(patch)
        resumed = Experiment(parent["declaration"]).resume(ref, source=rows(), run_dir=output)
    return {"trace": observations, "steps": resumed.history[0].progress.steps,
            "epochs": resumed.history[0].progress.epochs,
            "metrics": {k: v.value for k, v in resumed.metrics.items()},
            "artifacts": dict(resumed.artifacts)}


@pytest.mark.parametrize("interval", [None, 10])
def test_save_01_resume_latest_export_earlier_tie(tmp_path, monkeypatch, interval):
    folder = tmp_path / "original"
    original = Prepared._evaluate
    scores = iter([4, 2, 2, 3])
    splits = []

    def controlled(self, split, retain):
        splits.append(split)
        values = original(self, split, retain)
        if split == "validation":
            values["validation/mae"] = next(scores)
        return values

    monkeypatch.setattr(Prepared, "_evaluate", controlled)
    run = study(interval=interval).run(source=rows(), run_dir=folder)
    assert splits == ["validation"] * 4 + ["test"]
    assert [e.metrics["val/mae"] for e in run.history if e.name == "validated"] == [4, 2, 2, 3]
    latest, last = checkpoint.load(run.artifacts["latest"])
    best, selected = checkpoint.load(run.artifacts["best"])
    assert latest["progress"]["epochs"] == 4 and best["progress"]["epochs"] == 2
    assert latest["score"] == best["score"] == 2 and selected["model"] != last["model"]
    assert sorted(m["progress"]["steps"] for _, m, _ in boundaries(folder)) == (
        [3, 6, 9, 12] if interval is None else [3, 6, 10, 12])
    assert list(run.fitted.coefficients) == selected["model"]["coefficients"]
    # Score from the physical rows independently of the adapter and the controlled stream.
    b, w = selected["model"]["coefficients"]
    errors = [abs(b + w * row["x"] - row["price"]) for row in rows() if row["house_id"] in run.keys]
    expected = sum(errors) / len(errors)
    assert run.metrics["test/mae"].value == pytest.approx(expected, abs=1e-10, rel=0)
    # The latest model would win if the test MAE were allowed into selection.
    a, c = last["model"]["coefficients"]
    competing = [abs(a + c * r["x"] - r["price"]) for r in rows() if r["house_id"] in run.keys]
    assert sum(competing) / len(competing) < best["score"] < expected
    if interval is None:
        before = {p: p.read_bytes() for p in folder.rglob("*.json")}
        resumed = fresh_resume(folder, run.artifacts["latest"], tmp_path / "child")
        assert (resumed["steps"], resumed["epochs"], resumed["trace"]) == (12, 4, [])
        assert resumed["metrics"]["test/mae"] == expected
        artifacts = resumed["artifacts"]
        assert Fitted.load(artifacts["fitted"]) == run.fitted
        assert checkpoint.load(artifacts["best"]) == (best, selected)
        assert checkpoint.load(artifacts["latest"]) == (latest, last)
        assert json.loads(Path(artifacts["manifest"]).read_text())["parent"] == run.artifacts["latest"]
        assert before == {p: p.read_bytes() for p in folder.rglob("*.json")}


def test_save_04_extra_observation_preserves_scheduled_selection_and_next_draw(tmp_path):
    runs = []
    for insert in (False, True):
        with pytest.MonkeyPatch.context() as patch:
            observed = trace(patch, insert=insert)
            run = study().run(source=rows(), run_dir=tmp_path / str(insert))
            runs.append((observed, run.history, run.fitted, checkpoint.load(run.artifacts["best"])))
    assert runs[0] == runs[1]
    keys = sorted(row["house_id"] for row in rows())
    random.Random(42).shuffle(keys)
    expected = []
    for epoch in range(4):
        order = keys[:6]
        random.Random(f"jrt/train/42/{epoch}").shuffle(order)
        expected.extend(order)
    assert [k for step in runs[1][0] for k in step["keys"]] == expected


def test_life_03_binding_releases_source_without_opening_record(tmp_path):
    closed = []

    def missing():
        try:
            yield {"house_id": "A", "price": 3}
        finally:
            closed.append(True)

    doc = study().to_config()
    doc["data"]["bindings"] = {"x": "missing_coordinate"}
    with pytest.raises(StudyError) as error:
        Experiment(doc).run(source=missing(), run_dir=tmp_path / "unopened")
    issue = error.value.issue
    assert (issue.stage, issue.code, issue.path) == ("prepare", "BINDING", "/data/bindings/x")
    assert "missing_coordinate" in issue.message
    assert closed == [True] and not list(tmp_path.iterdir())


def test_life_03_save_06_invalid_mask_then_exact_mid_epoch_recovery(tmp_path, monkeypatch):
    trainer = study(interval=1, epochs=2)
    with pytest.MonkeyPatch.context() as patch:
        expected = trace(patch)
        reference = trainer.run(source=rows(), run_dir=tmp_path / "reference")
    prepared = trainer.prepare(source=rows())
    step = prepared._step
    attempts = []

    def invalidate(batch):
        attempts.append(batch.keys)
        return step(batch if len(attempts) == 1 else replace(batch, valid=(True,)))

    monkeypatch.setattr(prepared, "_step", invalidate)
    failed = tmp_path / "failed"
    with pytest.raises(ExecutionError) as error:
        prepared.run(run_dir=failed)
    issue = error.value.issue
    assert (issue.stage, issue.code, issue.path) == ("execute", "STEP_FAILED", "/step")
    assert "mask" in str(error.value.__cause__)
    assert prepared.state_summary()["state"] == "closed"
    record = json.loads((failed / "manifest.json").read_text())
    assert record["status"] == "failed" and record["progress"]["steps"] == 1
    assert record["issue"]["code"] == "STEP_FAILED" and "fitted" not in record["artifacts"]
    latest = record["artifacts"]["latest"]
    manifest, payload = checkpoint.load(failed / "checkpoints")
    assert checkpoint.load(latest) == (manifest, payload)
    assert payload == expected[0]["state"] and payload["iterator"] == {"epoch": 0, "offset": 2}
    assert list(attempts[1]) == expected[1]["keys"]
    resumed = fresh_resume(failed, latest, tmp_path / "resumed")
    assert resumed["epochs"] == 0 and resumed["steps"] == 1
    assert resumed["trace"] == expected[1:]
    assert Fitted.load(resumed["artifacts"]["fitted"]) == reference.fitted
    for name in ("latest", "best"):
        assert checkpoint.load(resumed["artifacts"][name]) == checkpoint.load(reference.artifacts[name])


def test_one_use_input_can_restart_but_cannot_resume(tmp_path):
    trainer = study(epochs=1)
    run = trainer.run(source=iter(rows()), run_dir=tmp_path / "one-use")
    with pytest.raises(ExecutionError) as error:
        trainer.resume(run.artifacts["latest"], source=rows(), run_dir=tmp_path / "child")
    assert error.value.issue.code == "RESUME_MISMATCH"
    assert error.value.issue.path.endswith("/replayable")
    restart = trainer.restart(run.artifacts["fitted"], source=rows(), run_dir=tmp_path / "restart")
    record = json.loads(Path(restart.artifacts["manifest"]).read_text())
    assert record["kind"] == "restart" and record["parent"] == run.artifacts["fitted"]
    assert restart.history[0].progress.steps == 0 and restart.history[-1].progress.steps == 3
    assert restart.fitted != run.fitted


@pytest.mark.parametrize("fault, suffix", [
    ("data", "/settings/data"), ("version", "/providers/optimiser/version"),
    ("alias", "/providers/model/state/aliases/decoder~1W"),
    ("cursor", "/progress"), ("moments", "/snapshots/optimiser"),
    ("budget", "/progress/max_epochs"), ("precision", "/settings/precision"),
    ("partition", "/settings/partitions/train"), ("digest", "/checkpoint"),
])
def test_save_03_all_checks_precede_restore_and_batches(tmp_path, monkeypatch, fault, suffix):
    trainer = study(interval=1, epochs=1)
    run = trainer.run(source=rows(), run_dir=tmp_path / "original")
    first = next((m, s) for _, m, s in boundaries(tmp_path / "original")
                 if m["progress"]["steps"] == 1)
    manifest, snapshots = first
    identity = manifest["identity"]
    source = rows()
    if fault == "data":
        source[0]["price"] += 1
    elif fault == "version":
        identity["providers"]["optimiser"]["version"] += 1
    elif fault == "alias":
        identity["providers"]["model"]["state"]["aliases"]["decoder/W"] = "coefficients"
    elif fault == "cursor":
        snapshots["iterator"]["offset"] = 4
    elif fault == "moments":
        snapshots["optimiser"]["leaves"][1].pop()
    elif fault == "budget":
        manifest["progress"]["max_epochs"] += 1
    elif fault == "precision":
        identity["settings"]["precision"] = "float32"
    elif fault == "partition":
        identity["settings"]["partitions"]["train"].reverse()
    ref = checkpoint.save(tmp_path, manifest, snapshots)
    if fault == "digest":
        ref.write_text(ref.read_text().replace('"updates": 1', '"updates": 2'))
    from jrt.ml._nnx import Update

    calls = []
    for cls, name in ((ParameterState, "restore"), (Update, "restore"), (TrainingStream, "restore"),
                      (Prepared, "_batches")):
        monkeypatch.setattr(cls, name, lambda *args: calls.append(args))
    with pytest.raises(ExecutionError) as caught:
        trainer.resume(ref, source=source, run_dir=tmp_path / "child")
    issue = caught.value.issue
    assert (issue.stage, issue.code) == ("restore", "RESUME_MISMATCH")
    assert issue.path.endswith(suffix), issue
    assert calls == [] and [e.name for e in caught.value.record.events] == ["failed"]
    assert not (tmp_path / "child/checkpoints/latest.json").exists()
    assert run.status == "completed"


def test_save_03_failed_provider_discards_even_partly_restored_preparation(tmp_path, monkeypatch):
    trainer = study(epochs=1)
    run = trainer.run(source=rows(), run_dir=tmp_path / "parent")
    old = Path(run.artifacts["latest"]).read_bytes()
    closed = []
    close = Prepared.close

    def fail(self, snapshot):
        raise RuntimeError("private text")

    def capture(self):
        closed.append((self, self.state_summary()["training"]["updates"]))
        close(self)

    monkeypatch.setattr(TrainingStream, "restore", fail)
    monkeypatch.setattr(Prepared, "close", capture)
    monkeypatch.setattr(Prepared, "_batches", pytest.fail)
    with pytest.raises(ExecutionError) as error:
        trainer.resume(run.artifacts["latest"], source=rows(), run_dir=tmp_path / "child")
    assert error.value.issue.path == "/snapshots/iterator"
    assert error.value.issue.code == "RESUME_MISMATCH"
    (discarded, updates), = closed
    assert updates == 3 and discarded.state_summary()["state"] == "closed"
    with pytest.raises(RuntimeError, match="already run or closed"):
        discarded.run()
    assert Path(run.artifacts["latest"]).read_bytes() == old
    failed = (tmp_path / "child/manifest.json").read_text()
    assert "private text" not in failed
    assert json.loads(failed)["artifacts"].keys() == {"manifest", "history"}
    assert not list((tmp_path / "child/checkpoints").iterdir())


def test_failed_publication_keeps_both_previous_references(tmp_path, monkeypatch):
    directory = tmp_path / "interrupted"
    index = directory / "checkpoints/latest.json"
    prior = []
    rename = checkpoint.os.replace

    def interrupt(src, dest):
        if dest == index and index.exists():
            prior.append(index.read_bytes())
            raise OSError("interrupted after capture")
        return rename(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint.os, "replace", interrupt)
        with pytest.raises(ExecutionError) as error:
            study().run(source=rows(), run_dir=directory)
    assert error.value.issue.path == "/checkpoint"
    assert prior == [index.read_bytes()]
    pointer = json.loads(prior[0])
    assert pointer["latest"] == pointer["best"]
    assert checkpoint.load(index)[0]["progress"]["epochs"] == 1
    assert sorted(m["progress"]["epochs"] for _, m, _ in boundaries(directory)) == [1, 2]
    recovered = study().resume(index, source=rows(), run_dir=tmp_path / "child")
    reference = study().run(source=rows(), run_dir=tmp_path / "clean")
    record = json.loads(Path(recovered.artifacts["manifest"]).read_text())
    assert Path(record["parent"]).stem == pointer["latest"]
    assert recovered.history[0].progress.epochs == 1
    assert recovered.fitted == reference.fitted
    assert checkpoint.load(recovered.artifacts["best"]) == checkpoint.load(reference.artifacts["best"])


def test_step_validation_max_and_resume_with_exhaustion_pending(tmp_path):
    doc = study(interval=3, epochs=2).to_config()
    procedure = doc["algorithm"]["procedure"]
    procedure["validate_every_steps"] = 2
    procedure["checkpoint"]["mode"] = "max"
    trainer = Experiment(doc)
    prepared = trainer.prepare(source=rows())
    inventory = prepared.state_summary()["providers"]
    with pytest.raises(TypeError):
        inventory["model"]["state"]["entries"]["coefficients"]["shape"] = ()
    assert prepared.state_summary()["providers"] == inventory
    original = prepared.run(run_dir=tmp_path / "parent")
    ref = next(p for p, m, _ in boundaries(tmp_path / "parent") if m["progress"]["steps"] == 3)
    assert checkpoint.load(ref)[1]["iterator"] == {"epoch": 0, "offset": 6}
    resumed = trainer.resume(ref, source=rows(), run_dir=tmp_path / "child")
    validations = [e for e in original.history if e.name == "validated"]
    assert [e.progress.steps for e in validations] == [2, 4, 6]
    assert resumed.history[1].name == "epoch" and resumed.history[1].progress.epochs == 1
    assert [e for e in resumed.history if e.name == "validated"] == validations[1:]
    best = max(validations, key=lambda e: e.metrics["val/mae"])
    assert checkpoint.load(resumed.artifacts["best"])[0]["progress"]["steps"] == best.progress.steps
    assert resumed.fitted == original.fitted


def test_unresolved_monitor_policy_does_not_synthesize_a_final_score(tmp_path):
    doc = study().to_config()
    proc = doc["algorithm"]["procedure"]
    del proc["max_epochs"]
    proc.update(max_steps=2, validate_every_steps=3)
    with pytest.raises(StudyError, match="unresolved") as error:
        Experiment(doc).run(source=rows(), run_dir=tmp_path / "unopened")
    assert error.value.issue.path == "/algorithm/procedure/checkpoint/monitor"
    assert not list(tmp_path.iterdir())


if __name__ == "__main__":
    print(json.dumps(_child(*(Path(value) for value in sys.argv[2:]))))


def test_linear_resume_restores_training_coordinates_without_refitting(tmp_path, monkeypatch):
    from jrt.representation import Standardize

    base = study(epochs=2, monitor=False, interval=1)
    spec = base.to_config()["representation"]
    spec["inputs"]["standardize"] = ["x"]
    run = base.replace(representation=spec)
    control = run.run(source=rows(), run_dir=tmp_path / "control")
    first = min(boundaries(tmp_path / "control"), key=lambda b: b[1]["progress"]["steps"])[0]
    monkeypatch.setattr(Standardize, "fit", lambda *a: pytest.fail("refitted during resume"))
    resumed = run.resume(first, source=rows()[::-1], run_dir=tmp_path / "child")
    assert resumed.fitted == control.fitted and resumed.metrics == control.metrics
    assert checkpoint.load(resumed.artifacts["latest"]) == checkpoint.load(control.artifacts["latest"])


def test_named_cost_requires_compatible_adapter_before_any_read():
    current = study()
    algorithm = current.to_config()["algorithm"]
    algorithm["costs"] = {"default": algorithm.pop("cost")}
    issue, = current.replace(algorithm=algorithm).validate().errors
    assert (issue.code, issue.path) == ("INCOMPATIBLE", "/algorithm/costs")
