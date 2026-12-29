"""Exercise the digit reader and class selectors without a CNN."""

from math import log
from pathlib import Path

import pytest

from jrt.datamodel import Attribute, Dataset, Grid, Table, rows
from jrt.experiment import ConfigError, Experiment, StudyError
from jrt.representation import ClassIndex
from jrt.utils.registry import Registry


EXAMPLES = (Path(__file__).resolve().parents[2] / "docs/jrt-v3/Specifications"
            / "JRT-v3-phase-2-examples.yaml")
DIGIT = Attribute("categorical", meaning="Digit", levels=list(range(10)))


def digits(width, attribute=DIGIT):
    def dataset():
        pytest.fail("Constructed a reader")

    def cnn(channels, output):
        pytest.fail("Constructed a model")

    slots = {name: Registry(name) for name in ("dataset", "model")}
    slots["dataset"].register("digits", dataset, metadata={"attributes": {"digit": attribute}})
    slots["model"].register("cnn", cnn, metadata={"output_width": width})
    return Experiment.from_config(EXAMPLES, name="digit_probabilities", registries=slots)


def test_cls_02_known_output_width_fails_before_any_construction():
    report = digits(10).validate()
    assert report.ok, report.errors
    study = digits(9)
    with pytest.raises(StudyError) as exc:
        study.prepare()
    issue = exc.value.issue
    assert (issue.stage, issue.code, issue.path) == ("validate", "INCOMPATIBLE", "/algorithm/model")
    assert (issue.expected, issue.actual) == (10, 9)
    missing = digits(10, Attribute("categorical", meaning="Digit")).validate()
    assert [(e.code, e.path) for e in missing.errors] == [("INCOMPATIBLE", "/data/dataset")]


def test_only_cnn_remains_unregistered_and_real_selectors_compose():
    import jax.numpy as jnp

    study = Experiment.from_config(EXAMPLES, name="digit_probabilities")
    report = study.validate()
    assert [(e.code, e.path, e.actual) for e in report.errors] == [
        ("REGISTRY_OPTION", "/algorithm/model/_target_", "cnn")]
    slots = study._registries
    settings = report.effective["data"]
    table = Table("One image", {
        "digit_id": Attribute("categorical", meaning="Image"),
        "standard": Attribute("categorical", meaning="Partition"),
        "digit": DIGIT, "pixel": Attribute("quantitative", meaning="Intensity"),
    }, key=report.requests["prediction"].key)
    source = Dataset("static", {"images": table}).bind(images=rows([
        dict(digit_id="A", digit=7, standard="train", pixel=255),
        dict(digit_id="B", digit=3, standard="test", pixel=0),
    ]))["images"]
    grid = Grid.uniform(axes=(("row", 1), ("column", 1)), origin=(1, 1),
                        step=(1, 1), frame="image", unit="pixel")
    view = slots["inputs"].build(**report.representation.inputs)(
        table, grid, {"intensity": {(0, 0): "pixel"}})
    target = slots["target"].build(**report.representation.target_for("prediction"))
    index = target(DIGIT, labels=tuple(reversed(DIGIT.levels)))
    reader = slots["dataset"].build(**settings["dataset"])(
        view.bind(source), view.channels, index, slots["split"].build(**settings["split"]),
        reference=report.effective["problem"]["evidence"]["reference"],
        evaluation=report.effective["evaluation"]["split"],
        key=report.requests["prediction"].key)
    batch, = reader.stream("train", settings["batch_size"]).batches(0)
    images, targets, valid = reader.arrays(batch)
    assert images.shape == (128, 1, 1) and images[0, 0, 0] == 255
    assert batch.keys == ("A",) and valid.sum() == 1 and targets[valid].tolist() == [2]
    logits = jnp.zeros((1, 10)).at[0, 2].set(log(9))
    loss = slots["loss"].build("cross_entropy_logits")
    value = loss(jnp.asarray(targets[valid]), logits)
    assert abs(float(value[0]) - log(2)) <= 1e-5 + 1e-5 * log(2)
    answer = index.distribution(logits[0].tolist())
    assert slots["metric"].build("accuracy")(7, answer) == 1
    nll = slots["metric"].build("negative_log_likelihood")(7, answer)
    assert abs(nll - log(2)) <= 1e-5 + 1e-5 * log(2)


def test_paired_digit_request_cannot_use_the_label_as_its_key():
    model = digits(10)._registries["model"]
    study = Experiment.from_config(EXAMPLES, name="digit_probabilities", registries={"model": model})
    assert study.validate().ok
    problem = study.to_config()["problem"]
    problem["requests"]["prediction"]["key"] = ["digit"]
    issue, = study.replace(problem=problem).validate().errors
    assert (issue.code, issue.path) == ("INCOMPATIBLE", "/problem/requests/prediction/key")


def test_grid_selector_requires_correspondence_and_matches_the_declared_evidence():
    study = digits(10)
    report = study.validate()
    assert report.ok
    resolve = study._registries["inputs"].build(**report.representation.inputs)
    table = Table("Image", {"pixel": Attribute("quantitative", meaning="Intensity")})
    grid = Grid.uniform(axes=(("row", 1), ("column", 1)), origin=(1, 1), step=(1, 1),
                        frame="image", unit="pixel")
    positions = {(0, 0): "pixel"}
    with pytest.raises(ValueError, match="position map"):
        resolve(table, grid)
    with pytest.raises(ValueError, match="intensity"):
        resolve(table, grid, {"other": positions})
    assert resolve(table, grid, {"intensity": positions}).channels == ("intensity",)

    spec = study.to_config()["representation"]
    spec["inputs"]["axes"].reverse()
    reversed_axes = study.replace(representation=spec).validate()
    resolve = study._registries["inputs"].build(**reversed_axes.representation.inputs)
    with pytest.raises(ValueError, match="axes"):
        resolve(table, grid, {"intensity": positions})
    spec["inputs"]["channels"] = ["digit"]
    issues = study.replace(representation=spec).validate().errors
    assert [(e.code, e.path) for e in issues] == [
        ("INCOMPATIBLE", "/representation/inputs/channels")]
    spec["inputs"].update(axes=["row", "row"], channels=[])
    issues = study.replace(representation=spec).validate().errors
    assert {(e.code, e.path) for e in issues} == {
        ("REGISTRY_OPTION", "/representation/inputs/axes"),
        ("REGISTRY_OPTION", "/representation/inputs/channels")}


def test_direct_grid_factory_keeps_configured_channel_order_without_collapsing_duplicates():
    registry = digits(10)._registries["inputs"]
    axes = ["row", "column"]
    for invalid in (["x", "x"], "x"):
        with pytest.raises((TypeError, ValueError), match="channels"):
            registry.build("grid", axes=axes, channels=invalid)
    channels = ["y", "x"]
    resolve = registry.build("grid", axes=axes, channels=channels)
    channels.reverse()
    table = Table("Image", dict.fromkeys("ab", Attribute("quantitative", meaning="Intensity")))
    grid = Grid.uniform(axes=(("row", 1), ("column", 1)), origin=(1, 1), step=(1, 1),
                        frame="image", unit="pixel")
    view = resolve(table, grid, {"x": {(0, 0): "a"}, "y": {(0, 0): "b"}})
    assert view.channels == view.destination.values == ("y", "x")


def test_metric_settings_and_logit_contract_are_checked_offline():
    study = digits(10)
    settings = study.to_config()
    metric = settings["evaluation"]["metrics"]["accuracy"]["metric"]
    metric.update(policy="first_declared", tol=0.01)
    assert study.replace(evaluation=settings["evaluation"]).validate().ok
    metric.update(policy="random", tol=-1)
    errors = study.replace(evaluation=settings["evaluation"]).validate().errors
    assert {e.path for e in errors} == {
        "/evaluation/metrics/accuracy/metric/policy", "/evaluation/metrics/accuracy/metric/tol"}
    settings["algorithm"]["model"]["output"] = "probabilities"
    report = study.replace(algorithm=settings["algorithm"]).validate()
    assert [(e.code, e.path) for e in report.errors] == [("INCOMPATIBLE", "/algorithm/model/output")]


def test_accuracy_inherits_experiment_tolerance_unless_explicitly_overridden():
    study = digits(10)
    evaluation = study.to_config()["evaluation"]
    evaluation["metrics"]["exact"] = {
        "answer": "prediction", "metric": {"_target_": "accuracy", "tol": 0},
    }
    original = study.replace(evaluation=evaluation)
    assert original.validate().ok
    variant = original.replace(tol=0.1)
    report = variant.validate()
    assert report.ok, report.errors
    metrics = report.effective["evaluation"]["metrics"]
    assert report.effective["tol"] == metrics["accuracy"]["metric"]["tol"] == 0.1
    assert metrics["exact"]["metric"]["tol"] == 0
    assert "tol" not in metrics["negative_log_likelihood"]["metric"]
    assert "tol" not in report.declaration["evaluation"]["metrics"]["accuracy"]["metric"]
    assert "tol" not in original.config

    # Probabilities are 4/15, 3/15 and eight times 1/15.
    answer = ClassIndex(DIGIT).distribution([log(4), log(3)] + [0.] * 8)
    scores = {name: variant._registries["metric"].build(**spec["metric"])(1, answer)
              for name, spec in metrics.items()}
    assert scores["accuracy"] == 0.5
    assert scores["exact"] == 0
    assert answer.winners() == (0,)
    assert abs(scores["negative_log_likelihood"] - log(5)) <= 1e-10 + 1e-9 * log(5)


def test_tolerance_defaults_and_overrides_are_independent_of_precision():
    study = digits(10)
    evaluation = study.to_config()["evaluation"]
    evaluation["metrics"]["accuracy"]["metric"]["tol"] = 0.01
    for precision in ("float32", "float64"):
        original = study.replace(precision=precision)
        default = original.describe()
        assert default.ok and "tol" not in default.declaration
        assert default.effective["tol"] == 0.0
        assert default.effective["evaluation"]["metrics"]["accuracy"]["metric"]["tol"] == 0.0
        variant = original.replace(tol=0.125, evaluation=evaluation)
        report = variant.validate()
        assert report.ok and report.effective["tol"] == 0.125
        assert report.effective["evaluation"]["metrics"]["accuracy"]["metric"]["tol"] == 0.01
        assert original.validate() == default


def test_invalid_tolerances_fail_at_the_source_shape_or_option_boundary():
    study = digits(10)
    evaluation = study.to_config()["evaluation"]
    option = "/evaluation/metrics/accuracy/metric/tol"
    for value in (-0.001, True, None, "0"):
        issue, = study.replace(tol=value).validate().errors
        assert (issue.stage, issue.code, issue.path) == ("validate", "CONFIG_SHAPE", "/tol")
        evaluation["metrics"]["accuracy"]["metric"]["tol"] = value
        issue, = study.replace(tol=1, evaluation=evaluation).validate().errors
        assert (issue.stage, issue.code, issue.path) == ("validate", "REGISTRY_OPTION", option)
    for value in (float("inf"), float("nan")):
        with pytest.raises(ConfigError) as error:
            study.replace(tol=value)
        assert error.value.issue.path == "/tol"
        evaluation["metrics"]["accuracy"]["metric"]["tol"] = value
        with pytest.raises(ConfigError) as error:
            study.replace(evaluation=evaluation)
        assert error.value.issue.path == option
    assert study.validate().ok


def test_logit_loss_cannot_replace_the_housing_objective():
    study = Experiment.from_config(EXAMPLES, name="housing_linear")
    algorithm = study.to_config()["algorithm"]
    algorithm["cost"]["loss"] = {"_target_": "cross_entropy_logits"}
    report = study.replace(algorithm=algorithm).validate()
    assert [(e.code, e.path) for e in report.errors] == [("INCOMPATIBLE", "/algorithm/cost/loss")]


def test_unused_input_cannot_hide_the_reference_or_partition():
    study = digits(10)
    assert study.validate().ok
    problem = study.to_config()["problem"]
    problem["evidence"]["inputs"].append("digit")
    issue, = study.replace(problem=problem).validate().errors
    assert (issue.code, issue.path) == ("INCOMPATIBLE", "/problem/evidence/inputs")
    data = study.to_config()["data"]
    data["split"]["partition"] = "digit"
    issue, = study.replace(data=data).validate().errors
    assert (issue.code, issue.path) == ("INCOMPATIBLE", "/data/split/partition")
