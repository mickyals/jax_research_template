"""A valid housing declaration cannot supply Boston's missing study decisions."""

import pytest

from jrt.experiment import Experiment, StudyError

from . import CSV, DATA, ROOT


@pytest.mark.parametrize("procedure", ["qr", "sgd", "mlp"])
def test_boston_requires_explicit_study_binding(procedure):
    examples = ROOT / "docs/jrt-v3/Specifications/JRT-v3-phase-2-examples.yaml"
    name = "housing_mlp" if procedure == "mlp" else "housing_linear"
    config = Experiment(examples, name=name).to_config()
    config["data"]["dataset"]["path"] = str(DATA / CSV["housing"][0])
    if procedure == "sgd":
        config["algorithm"]["procedure"] = {
            "_target_": "trainer", "module": {"_target_": "supervised"},
            "optimiser": {"_target_": "sgd", "learning_rate": 0.1}, "max_steps": 100,
        }
    study = Experiment(config)
    first, second = study.validate(), study.validate()
    assert first.ok and second.ok and first.same_components(second)
    with pytest.raises(StudyError, match="lacks 'house_id'") as error:
        study.prepare()
    assert (error.value.issue.code, error.value.issue.path) == ("BINDING", "/data/dataset")
