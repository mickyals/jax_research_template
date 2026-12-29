"""Exercise the real housing MLP through selection, recovery and inference."""

import csv
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

import jrt
from jrt.experiment import Experiment, Fitted, StudyError
from jrt.run import checkpoint


ROOT = Path(__file__).resolve().parents[2] / "docs/jrt-v3"
EXAMPLES = ROOT / "Specifications/JRT-v3-phase-2-examples.yaml"
WORKED = ROOT / "Worked-example"


def price_study():
    doc = Experiment(EXAMPLES, name="housing_mlp").to_config()
    doc["data"].update(split={"_target_": "catalogue", "partition": "standard"}, batch_size=2)
    doc["algorithm"]["model"]["hidden_dims"] = [4]
    doc["algorithm"]["procedure"]["max_epochs"] = 1
    return Experiment(doc)


def small():
    return [dict(house_id=k, area=x, bedrooms=2, location=c, age=x / 5, price=y, standard=s)
            for k, x, c, y, s in [("A", 100, "West", 350000, "train"),
                                  ("B", 120, "East", 450000, "train"),
                                  ("C", 140, "West", 400000, "validation"),
                                  ("D", 150, "East", 450000, "test")]]


def test_reg_01_training_population_and_single_cad_decode(tmp_path, monkeypatch):
    import numpy as np

    from jrt.ml import MLP

    study = price_study()
    report = study.validate()
    assert report.ok, report.errors
    prepared = study.prepare(source=small()[::-1])
    info = prepared.describe()
    assert info.partitions["train"] == ("A", "B")
    assert (info.target.mean, info.target.scale) == (400000, 50000)
    x, y = prepared._design(next(prepared._batches(0)).records)
    assert x.dtype == y.dtype == np.float32
    assert y.tolist() == [-1., 1.]
    assert x.tolist() == [[-1, 2, 0, 1, -1], [1, 2, 1, 0, 1]]

    monkeypatch.setattr(MLP, "predict", lambda self, x, weights: np.full(len(x), .5, np.float32))
    run = prepared.run(run_dir=tmp_path / "price")
    answer = run.predictions["prediction"]
    assert answer.keys == {"house_id": ("D",)} and answer.unit == "CAD"
    assert answer.values == pytest.approx([425000], abs=.01, rel=0)
    assert run.metrics["test/mae"].value == pytest.approx(25000, abs=.01, rel=0)
    assert run.train_mse == run.train_objective == 1.25


def workflow():
    original = Experiment.from_config(EXAMPLES, name="housing_mlp")
    assert original.validate().ok
    options = original.to_config()["algorithm"]
    options["procedure"]["max_epochs"] = 2
    return original.replace(algorithm=options)


def fixture():
    with (WORKED / "houses-a.csv").open(newline="") as stream:
        rows = {r["house_id"]: dict(house_id=r["house_id"], area=float(r["area"]),
                                    bedrooms=int(r["bedrooms"]), location=r["location"],
                                    age=int(r["age"]), price=float(r["sale_price_cad"]))
                for r in csv.DictReader(stream)}
    with (WORKED / "membership.csv").open(newline="") as stream:
        groups = list(csv.DictReader(stream))
    parts = {s: tuple(r["house_id"] for r in groups if r["split"] == s)
             for s in ("train", "validation", "test")}
    return rows, parts


def reference(rows, parts, weights, split):
    """Rebuild all columns, apply the two GELUs and score in CAD using NumPy."""
    import numpy as np

    def column(group, name):
        return np.array([rows[k][name] for k in parts[group]])

    def scaled(name):
        train = column("train", name)
        return (column(split, name) - train.mean()) / train.std()

    cities = column(split, "location")
    h = np.column_stack((scaled("area"), column(split, "bedrooms"),
                         cities == "East", cities == "North", cities == "West", scaled("age")))
    for i in range(3):
        h = h @ weights[f"layers/{i}/kernel"] + weights[f"layers/{i}/bias"]
        if i < 2:
            h = h * .5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (h + .044715 * h**3)))
    train = column("train", "price")
    cad = train.mean() + train.std() * h[:, 0]
    residual = cad - column(split, "price")
    return cad, np.sqrt((residual**2).mean()), abs(residual).mean()


def reload_prices(artifact, inputs, directory):
    process = subprocess.run([sys.executable, "-I", "-B", "-c", """
import sys, json
sys.path.insert(0, sys.argv[1])
from jrt.experiment import Fitted
fit = Fitted.load(sys.argv[2])
answer = fit.predict(json.load(sys.stdin))["prediction"]
print(json.dumps([answer.keys["house_id"], answer.values, answer.valid, answer.unit, fit.layout_id]))
""", str(Path(jrt.__file__).parents[1]), str(artifact)], cwd=directory, text=True,
        input=json.dumps(inputs), capture_output=True, timeout=90)
    assert process.returncode == 0, process.stderr
    return json.loads(process.stdout)


def test_run_02_validation_and_reg_03_fresh_process_raw_prices(tmp_path):
    import numpy as np

    study = workflow()
    report = study.describe()
    assert report.ok and {e.name for e in report._entries.values()} == {
        "housing", "random", "paired", "uniform_items", "vector", "standardize",
        "mlp", "gelu", "empirical_risk", "mse", "trainer", "supervised", "adam", "rmse", "mae",
    }
    rows, parts = fixture()
    prepared = study.prepare(source=list(rows.values()))
    d = prepared.describe()
    assert d.partitions == parts and d.precision == "float32"
    assert report.same_components(d.report)
    assert d.inputs.columns == (("area",), ("bedrooms",), ("location", "East"),
                                ("location", "North"), ("location", "West"), ("age",))
    train = np.array([[rows[k][n] for n in ("area", "age", "price")] for k in parts["train"]])
    np.testing.assert_allclose([d.means[0], d.means[3], d.target.mean],
                               train.mean(axis=0), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose([d.scales[0], d.scales[3], d.target.scale],
                               train.std(axis=0), rtol=1e-9, atol=1e-10)
    assert d.means[1:3] == (0., 0.) and d.scales[1:3] == (1., 1.)
    run = prepared.run(run_dir=tmp_path / "workflow")
    assert prepared.state_summary()["state"] == "closed"
    assert run.history[-1].progress.updates == {"default": 16}
    assert run.history[-1].progress.consumed == 1024
    events = [e for e in run.history if e.name in ("validated", "evaluated")]
    assert [e.split for e in events] == ["validation", "validation", "test"]
    saved = {}
    for path in (tmp_path / "workflow/checkpoints").glob("*.json"):
        if path.name != "latest.json":
            manifest, payload = checkpoint.load(path)
            saved[manifest["progress"]["epochs"]] = payload["model"]
            mapping = manifest["identity"]["settings"]["transforms"]
            assert mapping["layout_id"] == run.fitted.layout_id
            assert mapping["target"] == {"mean": d.target.mean, "scale": d.target.scale}
            assert manifest["identity"]["settings"]["environment"]["device"]["x64_during_update"] is False
    assert saved.keys() == {1, 2} and saved[1] != saved[2]
    scores = []
    for epoch, event in enumerate(events[:2], 1):
        _, rmse, mae = reference(rows, parts, saved[epoch], "validation")
        scores.append(rmse)
        np.testing.assert_allclose([event.metrics["val/rmse"], event.metrics["val/mae"]],
                                   [rmse, mae], atol=1e-5, rtol=1e-5)
    best = int(np.argmin(scores)) + 1
    assert best == 1 and events[1].metrics["val/mae"] < events[0].metrics["val/mae"]
    assert checkpoint.load(run.artifacts["best"])[0]["progress"]["epochs"] == best
    assert checkpoint.load(run.artifacts["latest"])[0]["progress"]["epochs"] == 2
    artifact = json.loads(Path(run.artifacts["fitted"]).read_text())
    assert artifact["parameters"] == saved[best]
    assert artifact.keys() == {"format", "model", "parameters", "inputs", "target", "layout_id"}
    answer = run.predictions["prediction"]
    assert answer.keys == {"house_id": parts["test"]} and answer.valid == (True,) * 64
    assert answer.unit == "CAD" and np.isfinite(answer.values).all()
    expected, rmse, mae = reference(rows, parts, saved[best], "test")
    np.testing.assert_allclose(answer.values, expected, atol=1e-5, rtol=1e-5)
    for name, value in [("rmse", rmse), ("mae", mae)]:
        score = run.metrics["test/" + name]
        assert score.count == 64 and score.excluded == 0 and score.unit == "CAD"
        assert np.isfinite(score.value)
        np.testing.assert_allclose(score.value, value, atol=1e-5, rtol=1e-5)

    inputs = [{n: v for n, v in rows[k].items() if n != "price"} for k in reversed(run.keys)]
    loaded = Fitted.load(run.artifacts["fitted"])
    assert run.regenerate(inputs, fitted=loaded) == run.predictions
    assert run.rescore([rows[key] for key in run.keys]) == run.metrics
    keys, values, valid, unit, layout = reload_prices(run.artifacts["fitted"], inputs, tmp_path)
    assert layout == run.fitted.layout_id and keys == list(reversed(run.keys))
    assert valid == [True] * 64 and unit == "CAD"
    assert values == list(reversed(answer.values))


def test_reg_03_encoded_batch_checks_fitted_identity_before_model(tmp_path, monkeypatch):
    from jrt.ml import MLP
    from jrt.representation import FittedVector, Scale

    study = price_study()
    run = study.run(source=small(), run_dir=tmp_path / "original")
    loaded = Fitted.load(run.artifacts["fitted"])
    shifted = small()
    for row in shifted[:2]:
        row["area"] += 1
    other = study.prepare(source=shifted)
    inputs = other.describe().inputs
    other.close()
    assert inputs.columns == loaded.inputs.columns and inputs.scales == loaded.inputs.scales
    assert inputs.means[0] == loaded.inputs.means[0] + 1
    raw = [small()[-1]]
    foreign = replace(loaded, inputs=inputs).encode(raw)
    assert foreign.layout_id != loaded.layout_id
    with pytest.raises(StudyError, match="identical model and transforms"):
        study.restart(run.artifacts["fitted"], source=shifted, run_dir=tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()

    calls = []
    for cls, method in ((FittedVector, "encode"), (MLP, "predict"), (Scale, "decode")):
        original = getattr(cls, method)

        def counted(*args, fn=original, label=method):
            calls.append(label)
            return fn(*args)

        monkeypatch.setattr(cls, method, counted)
    batch = loaded.encode(raw)
    assert loaded.predict(batch) == run.predictions
    assert calls == ["encode", "predict", "decode"]
    calls.clear()
    assert loaded.predict(raw) == run.predictions
    assert calls == ["encode", "predict", "decode"]
    calls.clear()
    for wrong in (foreign, replace(batch, layout_id="other")):
        with pytest.raises(ValueError, match="layout"):
            loaded.predict(wrong)
    with pytest.raises(ValueError, match="encoded keys"):
        loaded.predict(replace(batch, keys=("D", "D")))
    with pytest.raises(ValueError, match="encoded values"):
        loaded.predict(replace(batch, values=batch.values.astype(float)))
    assert calls == []
    with pytest.raises(ValueError, match="Unknown category.*location"):
        loaded.predict([dict(raw[0], location="South")])
    assert calls == ["encode"]
    with pytest.raises(ValueError, match="selected fit"):
        run.regenerate(raw, fitted=replace(loaded, target=Scale(400001., 50000.)))


def test_reject_changed_export_layout_and_invalid_dense_parameters(tmp_path):
    run = price_study().run(source=small(), run_dir=tmp_path / "original")
    path = Path(run.artifacts["fitted"])
    corrupt = tmp_path / "changed.json"
    for change, reason in [("city", "layout"), ("price", "layout"), ("shape", "parameter"),
                           ("overflow", "parameter")]:
        data = json.loads(path.read_text())
        if change == "city":
            data["inputs"]["vocabulary"]["location"].reverse()
        if change == "price":
            data["target"]["mean"] += 1
        if change == "shape":
            data["parameters"]["layers/0/kernel"].pop()
        if change == "overflow":
            data["parameters"]["layers/0/kernel"][0][0] = 1e100
        corrupt.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=reason):
            Fitted.load(corrupt)


def test_layout_and_width_controls(tmp_path):
    runs = []
    for name in ("a", "b", "width"):
        study = Experiment(WORKED / f"{name}.yaml")
        algorithm = study.to_config()["algorithm"]
        algorithm["procedure"]["max_epochs"] = 2
        runs.append(study.replace(algorithm=algorithm).run(run_dir=tmp_path / name))
    base, reordered, narrower = runs
    assert base.fitted == reordered.fitted and base.predictions == reordered.predictions
    assert base.metrics == reordered.metrics
    for run in (reordered, narrower):
        assert run.description.snapshot == base.description.snapshot
        assert run.description.input_digest == base.description.input_digest
        assert run.description.partitions == base.description.partitions
        assert run.fitted.inputs == base.fitted.inputs and run.fitted.target == base.fitted.target
        assert run.fitted.layout_id == base.fitted.layout_id
        assert run.keys == base.keys
    assert base.fitted.model.hidden_dims == (128, 128)
    assert narrower.fitted.model.hidden_dims == (64, 64)
    assert narrower.predictions["prediction"].keys == base.predictions["prediction"].keys
    assert narrower.predictions["prediction"].unit == "CAD"


def test_selected_mlp_and_unread_tail_survive_resume(tmp_path, monkeypatch):
    from jrt.experiment.preparation import Prepared
    from jrt.ml.state import ParameterState
    from jrt.representation import Standardize
    from jrt.run import ExecutionError

    doc = price_study().to_config()
    doc["algorithm"]["model"]["activation"] = {"_target_": "tanh"}
    procedure = doc["algorithm"]["procedure"]
    procedure["max_epochs"] = 4
    procedure["checkpoint"]["every_steps"] = 1
    study = Experiment(doc)
    rows = small() + [dict(small()[0], house_id="E", area=130, price=420000)]
    observed = []
    step = Prepared._step
    evaluate = Prepared._evaluate

    def transition(self, batch):
        result = step(self, batch)
        observed.append((batch.keys, batch.valid, result, self.state_summary()["training"]))
        return result

    def validation(self, split, retain):
        result = evaluate(self, split, retain)
        if split == "validation":
            epoch = self._module.state_summary()["updates"] // 2
            result["validation/rmse"] = [4, 2, 2, 3][epoch - 1]
        return result

    monkeypatch.setattr(Prepared, "_step", transition)
    monkeypatch.setattr(Prepared, "_evaluate", validation)
    run = study.run(source=rows, run_dir=tmp_path / "parent")
    checkpoints = tmp_path / "parent/checkpoints"
    first = next(p for p in checkpoints.glob("*.json") if p.name != "latest.json"
                 and checkpoint.load(p)[0]["progress"]["steps"] == 1)
    assert [e.metrics["val/rmse"] for e in run.history if e.name == "validated"] == [4, 2, 2, 3]
    reference = observed[1:]
    assert reference[0][:2] == (("E",), (True, False))
    observed.clear()
    monkeypatch.setattr(Standardize, "fit", lambda *a: pytest.fail("Refit a saved transform"))
    resumed = study.resume(first, source=rows, run_dir=tmp_path / "child", retain_predictions=False)
    assert observed == reference
    assert resumed.fitted == run.fitted and resumed.metrics == run.metrics
    assert resumed.predictions is None and resumed.regenerate([rows[3]]) == run.predictions
    assert resumed.rescore([rows[3]], evidence=[rows[3]]) == run.metrics
    assert checkpoint.load(run.artifacts["best"])[0]["progress"]["epochs"] == 2
    assert checkpoint.load(run.artifacts["latest"])[0]["progress"]["epochs"] == 4
    for kind in ("best", "latest"):
        assert checkpoint.load(run.artifacts[kind]) == checkpoint.load(resumed.artifacts[kind])
    latest = study.resume(run.artifacts["latest"], source=rows, run_dir=tmp_path / "complete")
    assert latest.fitted == run.fitted and latest.history[0].progress.steps == 8
    assert observed == reference
    manifest, snapshots = checkpoint.load(first)
    manifest["identity"]["settings"]["transforms"]["inputs"]["means"][0] += 1.
    wrong = checkpoint.save(tmp_path, manifest, snapshots)
    monkeypatch.setattr(ParameterState, "restore", lambda *a: pytest.fail("Applied mismatched state"))
    with pytest.raises(ExecutionError) as caught:
        study.resume(wrong, source=rows, run_dir=tmp_path / "bad")
    issue = caught.value.issue
    assert issue.stage == "restore" and issue.code == "RESUME_MISMATCH"
    assert "/transforms/" in issue.path
    assert observed == reference and not (tmp_path / "bad/checkpoints/latest.json").exists()


@pytest.mark.parametrize("path, change, code", [
    ("algorithm/model/activation", None, "REGISTRY_OPTION"),
    ("algorithm/model/hidden_dims", [4, True], "REGISTRY_OPTION"),
    ("representation/inputs/unknown_category", "ignore", "REGISTRY_OPTION"),
    ("representation/inputs/one_hot", ["area"], "INCOMPATIBLE"),
    ("representation/targets/prediction", {"_target_": "identity"}, "INCOMPATIBLE"),
    ("data/split/partition", "price", "INCOMPATIBLE"),
])
def test_mlp_invalid_declarations_precede_binding(path, change, code):
    doc = price_study().to_config()
    spec = doc
    *parents, leaf = path.split("/")
    for key in parents:
        spec = spec[key]
    spec[leaf] = change
    rows = iter(small())
    with pytest.raises(StudyError) as caught:
        Experiment(doc).prepare(source=rows)
    issue = caught.value.issue
    assert (issue.stage, issue.code, issue.path) == ("validate", code, "/" + path)
    assert next(rows)["house_id"] == "A"


def test_mlp_unknown_held_out_city_and_price_never_change_training(tmp_path):
    from jrt.run import ExecutionError

    study = price_study()
    baseline = study.prepare(source=small())
    rows = small()
    for name, value in (("area", 9000), ("age", 999), ("price", 9000000)):
        changed = study.prepare(source=[*rows[:-1], {**rows[-1], name: value}])
        assert changed.describe().inputs == baseline.describe().inputs
        assert changed.describe().target == baseline.describe().target
        changed.close()
    rows[-1]["location"] = "South"
    other = study.prepare(source=rows)
    assert other.describe().inputs == baseline.describe().inputs
    assert other.describe().target == baseline.describe().target
    assert other.state_summary() == baseline.state_summary()
    original = baseline.run(run_dir=tmp_path / "original")
    with pytest.raises(ExecutionError) as caught:
        other.run(run_dir=tmp_path / "unseen")
    assert "Unknown category" in str(caught.value.__cause__)
    issue = caught.value.issue
    assert (issue.stage, issue.code, issue.path) == ("execute", "EXECUTION_FAILED", "/evaluate")
    assert other.state_summary()["state"] == "closed"
    assert not (tmp_path / "unseen/fitted.json").exists()
    _, last = checkpoint.load(tmp_path / "unseen/checkpoints")
    assert last == checkpoint.load(original.artifacts["latest"])[1]
    rows = small()
    rows[0]["price"] = rows[1]["price"]
    with pytest.raises(StudyError, match="training scale") as rejected:
        study.run(source=rows, run_dir=tmp_path / "constant")
    assert rejected.value.issue.path == "/representation/targets/prediction"
    assert not (tmp_path / "constant").exists()


def test_bound_mlp_units_survive_export_and_guard_restart_and_resume(tmp_path):
    from jrt.datamodel import Attribute, Dataset, Table, rows
    from jrt.run import ExecutionError

    doc = price_study().to_config()
    doc["data"]["dataset"] = {"_target_": "table"}
    doc["problem"]["requests"]["prediction"].update(quantity="temperature",
                                                     key=["sample"], unit="K")
    doc["problem"]["evidence"].update(inputs=["height"], reference="temperature")
    doc["representation"]["inputs"] = {"_target_": "vector", "standardize": ["height"]}
    study = Experiment(doc)
    assert study.validate().ok

    def source(unit):
        table = Table("Reading", {
            "sample": Attribute("categorical", meaning="Sample"),
            "height": Attribute("quantitative", meaning="Height", unit=unit),
            "temperature": Attribute("quantitative", meaning="Temperature", unit="K"),
            "standard": Attribute("categorical", meaning="Membership"),
        }, key=("sample",))
        measurements = [dict(sample=i, height=i, temperature=282+i, standard=part)
                        for i, part in enumerate(("train", "train", "validation", "test"))]
        return Dataset("static", {"obs": table}).bind(obs=rows(measurements))["obs"]

    run = study.run(source=source("m"), run_dir=tmp_path / "fit")
    output = run.artifacts["fitted"]
    loaded = Fitted.load(output)
    answer = loaded.predict(source("m"))["prediction"]
    assert answer.keys == {"sample": (0, 1, 2, 3)} and answer.unit == "K"
    assert run.predictions["prediction"].values == pytest.approx(answer.values[-1:])
    with pytest.raises(ValueError, match="unit"):
        loaded.predict(source("km"))
    with pytest.raises(StudyError, match="same scalar request"):
        study.restart(output, source=source("km"), run_dir=tmp_path / "restart")
    with pytest.raises(ExecutionError) as mismatch:
        study.resume(run.artifacts["latest"], source=source("km"), run_dir=tmp_path / "bad")
    assert mismatch.value.issue.code == "RESUME_MISMATCH"
    same = study.resume(run.artifacts["latest"], source=source("m"), run_dir=tmp_path / "ok")
    assert same.fitted == loaded and same.metrics == run.metrics
