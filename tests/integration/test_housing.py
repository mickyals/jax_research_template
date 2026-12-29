"""Exercise the fitted answer after the reader and execution resources close."""

from pathlib import Path

import pytest

from jrt.experiment import Experiment
from jrt.utils.registry import Registry


REFERENCE = Path(__file__).resolve().parents[2] / "docs/jrt-v3"
EXAMPLES = REFERENCE / "Specifications/JRT-v3-phase-2-examples.yaml"
WORKED = REFERENCE / "Worked-example"


def line():
    """Replace only the coordinates and partition for the unscaled LIN-01 fixture."""
    doc = Experiment.from_config(EXAMPLES, name="housing_linear").to_config()
    doc["problem"]["evidence"]["inputs"] = ["x"]
    doc["representation"]["inputs"]["standardize"] = []
    doc["data"].update(split={"_target_": "fixed"}, batch_size=2)
    splits = Registry("split")
    splits.register("fixed", lambda: lambda keys, seed: {
        "train": ("C", "A", "B"), "validation": (), "test": ("D",),
    })
    return Experiment(doc, registries={"split": splits})


def points():
    return [dict(house_id=key, x=x, price=y)
            for key, x, y in (("B", 1, 5), ("D", 4, 11), ("A", 0, 3), ("C", 2, 7))]


def test_lin_01_shuffled_points_predict_after_cleanup():
    closed = []

    def source():
        try:
            yield from points()
        finally:
            closed.append(True)

    run = line().prepare(source=source()).run()
    assert closed == [True]
    answer = run.fitted.predict([{"house_id": "D", "x": 4}])["prediction"]
    assert answer.keys == {"house_id": ("D",)}
    assert answer.values == pytest.approx((11,), abs=1e-10, rel=0)
    assert run.fitted.coefficients == pytest.approx((3, 2), abs=1e-10, rel=0)
    assert run.train_mse == pytest.approx(0, abs=1e-10, rel=0)


def housing():
    return Experiment.from_config(EXAMPLES, name="housing_linear")


def records():
    import csv

    with (WORKED / "houses-a.csv").open(newline="") as stream:
        return [dict(house_id=row["house_id"], area=float(row["area"]),
                     bedrooms=int(row["bedrooms"]), age=int(row["age"]),
                     price=float(row["sale_price_cad"])) for row in csv.DictReader(stream)]


def membership():
    import csv

    with (WORKED / "membership.csv").open(newline="") as stream:
        groups = list(csv.DictReader(stream))
    return {name: tuple(g["house_id"] for g in groups if g["split"] == name)
            for name in ("train", "validation", "test")}


def reference(rows, parts):
    """Independently construct the design and solve it in one dense operation."""
    import numpy as np

    columns = ("area", "bedrooms", "age")
    index = {row["house_id"]: row for row in rows}

    def raw(split):
        return np.asarray([[index[key][f] for f in columns] for key in parts[split]],
                          dtype=np.float64)

    x = raw("train")
    mean, scale = x.mean(axis=0), x.std(axis=0)

    def design(split):
        return np.c_[np.ones(len(parts[split])), (raw(split) - mean) / scale]

    y = np.array([index[k]["price"] for k in parts["train"]])
    coef, _, rank, _ = np.linalg.lstsq(design("train"), y, rcond=None)
    assert rank == 4 and coef.dtype == np.float64
    expected = design("test") @ coef
    errors = expected - [index[k]["price"] for k in parts["test"]]
    return mean, scale, coef, expected, errors


def test_run_01_real_declaration_and_fresh_process_reload(tmp_path):
    import json
    import subprocess
    import sys

    import jrt
    import numpy as np

    study = housing()
    report = study.validate()
    assert report.ok and {entry.name for entry in report._entries.values()} == {
        "housing", "random", "paired", "uniform_items", "vector", "identity", "linear",
        "empirical_risk", "mse", "least_squares", "mae", "rmse",
    }
    rows, parts = records(), membership()
    mean, scale, coef, expected, errors = reference(rows, parts)
    prepared = study.prepare(source=rows)
    info = prepared.describe()
    assert info.partitions == parts and info.precision == "float64"
    assert info.report.same_components(report)
    assert info.report.effective == report.effective
    run = prepared.run()
    assert prepared.state_summary()["state"] == "closed"
    answer = run.predictions["prediction"]
    assert answer.keys == {"house_id": parts["test"]}
    assert answer.valid == (True,) * 64 and answer.layout == ("house_id",)
    assert answer.unit == "CAD" and run.fitted.features == ("area", "bedrooms", "age")
    for actual, wanted in [(info.means, mean), (info.scales, scale),
                           (run.fitted.coefficients, coef), (answer.values, expected)]:
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, wanted, rtol=1e-9, atol=1e-10)

    for name, terms, value in [("mae", abs(errors), abs(errors).mean()),
                               ("rmse", errors**2, np.sqrt((errors**2).mean()))]:
        metric = run.metrics[f"test/{name}"]
        assert metric.count == 64 and metric.excluded == 0 and metric.unit == "CAD"
        assert metric.population == "uniform_items" and metric.split == "test"
        np.testing.assert_allclose([metric.numerator, metric.value], [terms.sum(), value],
                                   rtol=1e-9, atol=1e-10)

    artifact = run.fitted.save(tmp_path / "selected.json")
    inputs = [{k: v for k, v in row.items() if k != "price"}
              for row in reversed(rows) if row["house_id"] in parts["test"]]
    child = subprocess.run([sys.executable, "-I", "-B", "-c", """
import sys, json
sys.path.insert(0, sys.argv[1])
from jrt.experiment import Fitted
fit = Fitted.load(sys.argv[2])
a = fit.predict(json.load(sys.stdin))["prediction"]
print(json.dumps([a.keys["house_id"], a.values, a.valid, a.unit, a.layout]))
""", str(Path(jrt.__file__).parents[1]), str(artifact)], input=json.dumps(inputs),
        text=True, cwd=tmp_path, check=True, capture_output=True, timeout=30)
    keys, values, valid, unit, layout = json.loads(child.stdout)
    assert keys == [row["house_id"] for row in inputs]
    assert unit == "CAD" and layout == ["house_id"] and valid == [True] * 64
    assert dict(zip(keys, values, strict=True)) == dict(zip(parts["test"], answer.values, strict=True))


def test_csv_path_binding_layout_and_base_directory(tmp_path, monkeypatch):
    import shutil

    import yaml

    from jrt.experiment import StudyError

    doc = housing().to_config()
    doc["data"]["bindings"] = {"price": "sale_price_cad"}
    doc["data"]["dataset"]["path"] = "houses-a.csv"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(doc))
    for name in ("houses-a.csv", "houses-b.csv"):
        shutil.copy(WORKED / name, tmp_path)
    monkeypatch.chdir(tmp_path)
    study = Experiment.from_config(path.name)
    monkeypatch.chdir(tmp_path.parent)
    run = study.run()
    doc["data"]["dataset"]["path"] = "houses-b.csv"
    other = study.replace(data=doc["data"]).run()
    python = Experiment(doc, base_dir=tmp_path).run()
    assert run.description.location != other.description.location
    assert other.description.location == python.description.location
    assert run.description.snapshot == other.description.snapshot == python.description.snapshot
    assert run.description.partitions == other.description.partitions == membership()
    assert run.fitted == other.fitted == python.fitted
    assert run.predictions == other.predictions == python.predictions
    assert run.metrics == other.metrics == python.metrics
    with pytest.raises(StudyError, match="base_dir"):
        Experiment(doc).prepare()
    with pytest.raises(StudyError, match="exactly one"):
        study.prepare(source=[])
    with pytest.raises(StudyError, match="exactly one"):
        housing().prepare()


def test_life_02_one_use_after_success_failure_and_early_close():
    from jrt.run import ExecutionError

    study = line()
    first = study.prepare(source=points())
    second = study.prepare(source=points())
    before = second.state_summary()
    assert first.describe() == second.describe()
    assert first.state_summary() == before
    run = first.run()
    assert second.state_summary() == before
    assert second.run().fitted == run.fitted
    broken = study.prepare(source=[{**row, "x": 1} for row in points()])
    with pytest.raises(ExecutionError) as caught:
        broken.run()
    assert caught.value.issue.path == "/solve"
    assert "rank" in str(caught.value.__cause__)
    assert caught.value.record.status == "failed"
    closed = study.prepare(source=points())
    closed.close()
    for used in (first, second, broken, closed):
        assert used.state_summary()["state"] == "closed"
        with pytest.raises(RuntimeError, match="already"):
            used.run()
        used.close()
        used.close()
    assert study.run(source=points()).fitted == run.fitted
    assert run.fitted.predict([{"house_id": "D", "x": 4}])["prediction"].values[0] == pytest.approx(11)


def test_direct_job_has_no_optimiser_training_or_trainer_callbacks(monkeypatch):
    from collections import Counter

    from jrt.experiment import preparation
    from jrt.run import DirectJob, execution

    counts = Counter(optimisers=0, steps=0, callbacks=0, trainers=0)
    original = execution.execute

    def guard(job):
        assert isinstance(job, DirectJob)
        counts["callbacks"] += len(job.callbacks)
        record = original(job)
        counts["steps"] += record.progress.steps
        return record

    def forbidden(*args, **kwargs):
        counts["trainers"] += 1
        pytest.fail("Entered the iterative path")

    monkeypatch.setattr(preparation, "execute", guard)
    monkeypatch.setattr(execution, "Trainer", forbidden)
    study = line()
    optimisers = Registry("optimiser")
    optimisers.register("spy", lambda: counts.update(optimisers=1))
    run = Experiment(study.config, registries={"split": study._registries["split"],
                                               "optimiser": optimisers}).run(source=points())
    assert [e.name for e in run.history] == ["started", "solved", "evaluated", "exported", "completed"]
    assert all(value == 0 for value in counts.values())


def test_retention_recovery_and_reference_independence(tmp_path):
    from dataclasses import replace

    from jrt.experiment import Fitted

    study, rows = housing(), records()
    consumed = []

    def stream():
        for row in rows:
            consumed.append(row["house_id"])
            yield row

    source = stream()
    assert "One-use" in study.describe(source=source).recovery
    assert "Resupply" in study.describe(source=rows).recovery
    assert not consumed
    prepared = study.prepare(source=source)
    assert "One-use" in prepared.describe().recovery
    for _ in range(2):
        prepared.describe()
        prepared.state_summary()
    streamed = prepared.run(retain_predictions=False)
    assert consumed == [row["house_id"] for row in rows]
    with pytest.raises(RuntimeError):
        prepared.run()
    assert len(consumed) == len(rows)
    retained = study.run(source=rows, retain_predictions=True)
    assert retained.absence_reason is None and retained.retain_predictions
    assert streamed.predictions is None and not streamed.retain_predictions
    assert "One-use" in streamed.absence_reason and "by request" in streamed.absence_reason
    assert streamed.keys == retained.keys and streamed.metrics == retained.metrics
    assert retained.fitted == streamed.fitted
    loaded = Fitted.load(streamed.fitted.save(tmp_path / "fit.json"))
    selected = [row for row in reversed(rows) if row["house_id"] in streamed.keys]
    inputs = [{k: v for k, v in row.items() if k != "price"} for row in selected]
    references = [dict(house_id=r["house_id"], price=r["price"]) for r in selected]
    assert streamed.regenerate(inputs, fitted=loaded) == retained.predictions
    assert retained.rescore(references) == streamed.rescore(references, evidence=inputs)
    with pytest.raises(ValueError, match="inputs unavailable"):
        streamed.regenerate(None)
    with pytest.raises(ValueError, match="references unavailable"):
        streamed.rescore(None, evidence=inputs)
    with pytest.raises(ValueError, match="selected fit"):
        streamed.regenerate(inputs, fitted=replace(loaded, coefficients=(0.,) * 4))
    inputs[0]["age"] += 1
    references[0]["price"] += 1
    with pytest.raises(ValueError, match="Inputs differ"):
        streamed.regenerate(inputs)
    with pytest.raises(ValueError, match="References differ"):
        retained.rescore(references)
    assert retained.predictions["prediction"].keys["house_id"] == retained.keys
    assert streamed.metrics == retained.metrics


def test_real_validation_and_preparation_own_requests_inputs_and_partition(monkeypatch):
    import random

    doc = housing().to_config()
    source = records()
    study = Experiment(doc)
    with monkeypatch.context() as guards:
        guards.setattr(Registry, "build", lambda *a, **k: pytest.fail("Built a component"))
        guards.setattr(random, "Random", lambda *a, **k: pytest.fail("Random draw"))
        guards.setattr(Path, "open", lambda *a, **k: pytest.fail("Opened an input"))
        report = study.validate()
        assert report.ok and study.describe() == report
    doc["problem"]["requests"]["prediction"]["key"][0] = "changed"
    doc["representation"]["inputs"]["standardize"].clear()
    prepared = study.prepare(source=source)
    actual = prepared.describe().report
    assert report.requests == actual.requests and report.representation == actual.representation
    assert report.effective == actual.effective and report.same_components(actual)
    source[0]["price"] = 9999999
    source[1]["area"] = -100
    source.clear()
    control = housing().run(source=records())
    run = prepared.run()
    assert run.fitted == control.fitted and run.predictions == control.predictions


def test_split_replacement_is_resolved_again_before_binding():
    study = line()
    old = study.validate()
    calls = []

    def new():
        calls.append("new")
        return lambda keys, seed: {"train": ("A", "B", "C"), "validation": (), "test": ("D",)}

    study._registries["split"].replace("fixed", new)
    assert not study.validate().same_components(old)
    prepared = study.prepare(source=points())
    assert prepared.describe().partitions["train"] == ("A", "B", "C")
    assert prepared.describe().report.same_components(study.validate())
    assert calls == ["new"]
    prepared.close()


@pytest.mark.parametrize("change, path", [
    ({"train": 0.9, "validation": -0.1, "test": 0.2}, "/data/split/validation"),
    ({"validation": False}, "/data/split/validation"),
    ({"test": 0.3}, "/data/split"),
    ({"test": 0, "train": 0.9}, "/data/split/test"),
])
def test_real_split_rejects_invalid_fractions_before_reading(change, path):
    from jrt.experiment import StudyError

    doc = housing().to_config()
    doc["data"]["split"].update(change)
    study = Experiment(doc)

    def forbidden():
        pytest.fail("Opened the source")
        yield

    with pytest.raises(StudyError) as error:
        study.prepare(source=forbidden())
    issue = error.value.issue
    assert issue.stage == "validate" and issue.path == path


@pytest.mark.parametrize("path, value", [
    ("problem/requests/prediction/unit", "USD"),
    ("problem/requests/prediction/key", ["area"]),
    ("problem/evidence/inputs", ["price", "area"]),
    ("representation/inputs/standardize", ["location"]),
    ("algorithm/procedure/solver", "normal_equations"),
    ("data/bindings", {"area": "price"}),
])
def test_unsupported_price_contract_fails_statically(path, value):
    doc = housing().to_config()
    parent = doc
    *prefix, key = path.split("/")
    for part in prefix:
        parent = parent[part]
    parent[key] = value
    report = Experiment(doc).validate()
    assert any(issue.path == "/" + path for issue in report.errors)


def test_binding_closes_failed_stream_and_rejects_unsupported_precision():
    from jrt.experiment import StudyError

    closed = []

    def bad():
        try:
            yield {"house_id": "a", "x": 1}
            pytest.fail("Read past missing price")
        finally:
            closed.append(True)

    with pytest.raises(StudyError, match="price") as caught:
        line().prepare(source=bad())
    assert caught.value.issue.code == "BINDING"
    assert closed == [True]
    with pytest.raises(StudyError, match="/precision"):
        line().replace(precision="float32").prepare(source=points())


def test_fitted_rejects_duplicate_keys_invalid_artifacts_and_unsupported_operations(tmp_path):
    import json

    from jrt.experiment import Fitted, StudyError

    fitted = line().run(source=points()).fitted
    for call in (lambda: fitted.energy([]), lambda: fitted.sample(1, seed=7)):
        with pytest.raises(StudyError) as caught:
            call()
        assert caught.value.issue.code == "CAPABILITY"
        assert caught.value.issue.expected == ("predict",)
    with pytest.raises(ValueError, match="duplicate"):
        fitted.predict(points() * 2)
    path = fitted.save(tmp_path / "fit.json")
    data = json.loads(path.read_text())
    for change in ({"scales": [0.0]}, {"coefficients": [0.]}, {"format": "unknown"}):
        path.write_text(json.dumps({**data, **change}))
        with pytest.raises(ValueError):
            Fitted.load(path)


def test_optional_numerical_import_is_deferred_until_preparation():
    import subprocess
    import sys

    import jrt

    child = subprocess.run([sys.executable, "-I", "-B", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
class Reject:
    def find_spec(self, name, *args):
        if name.partition(".")[0] in ("numpy", "jax", "dask"):
            raise ModuleNotFoundError(name)
sys.meta_path.insert(0, Reject())
from jrt.experiment import Experiment, StudyError
study = Experiment.from_config(sys.argv[2], name="housing_linear")
assert study.validate().ok and study.describe().ok
try:
    study.prepare(source=[])
except StudyError as exc:
    assert exc.issue.code == "BINDING" and exc.issue.path == "/precision"
    assert "numerical" in str(exc)
else:
    raise AssertionError("Missing numerical backend went undetected")
""", str(Path(jrt.__file__).parents[1]), str(EXAMPLES)], timeout=30, capture_output=True, text=True)
    assert child.returncode == 0, child.stderr


def test_mismatched_retention_option_cannot_consume_one_use_stream():
    stream = iter(points())
    with pytest.raises(TypeError, match="boolean"):
        line().run(source=stream, retain_predictions="false")
    assert list(stream) == points()


def test_held_out_reference_is_not_a_feature_or_a_training_statistic():
    rows = records()
    control = housing().run(source=rows)
    for row in rows:
        if row["house_id"] in control.keys:
            row["price"] *= 100
    changed = housing().run(source=rows)
    assert changed.fitted == control.fitted and changed.predictions == control.predictions
    assert changed.description.input_digest == control.description.input_digest
    assert changed.description.reference_digest != control.description.reference_digest
    assert changed.metrics != control.metrics
    assert changed.train_mse == control.train_mse


def test_short_batches_recompute_scores_and_streamed_answers():
    study = housing()
    data = study.to_config()["data"]
    data["batch_size"] = 7
    rows = records()
    run = study.replace(data=data).run(source=rows, retain_predictions=False)
    assert run.status == "completed"
    evidence = [r for r in rows if r["house_id"] in run.keys]
    assert run.rescore(evidence, evidence=evidence) == run.metrics
    assert run.regenerate(evidence)["prediction"].values == pytest.approx(
        study.run(source=rows).predictions["prediction"].values, abs=1e-10, rel=1e-9)


def test_replacement_cannot_inherit_an_incompatible_linear_export():
    from jrt.experiment import StudyError

    study = housing()
    original = study.validate()
    built = []
    study._registries["model"].replace("linear", lambda intercept=True: built.append(intercept))
    replacement = study.validate()
    assert replacement.ok and replacement.effective == original.effective
    assert not original.same_components(replacement)
    source = iter(records())
    with pytest.raises(StudyError, match="/algorithm/model"):
        study.prepare(source=source)
    assert not built and next(source)["house_id"] == "H0001"
