"""Resolve real registry entries without preparing or executing a study."""

import logging
import random
from pathlib import Path

import pytest

from jrt.experiment import Experiment
from jrt.utils.registry import Registry


CASES = {
    "housing_linear": {"prediction": ("house_id",)},
    "housing_mlp": {"prediction": ("house_id",)},
    "digit_probabilities": {"prediction": ("digit_id",)},
    "station_forecast": {"prediction": ("station_id", "issue_time", "valid_time")},
    "forward_heat": {"field": ("system_id", "x", "t")},
    "inverse_heat": {"field": ("system_id", "x", "t"), "coefficient": ("system_id",)},
    "digit_generation": {"draw": ("draw_id",)},
    "point_generation": {"draw": ("draw_id",)},
}


@pytest.mark.parametrize("name", CASES)
def test_all_studies_resolve_without_execution(name, study, slots, effects, monkeypatch):
    """CFG-01 and CFG-06 compare independent keys and look for validation effects."""
    experiment = study(name)
    settings = experiment.to_config()
    settings.pop("schema_version")
    direct = Experiment(**settings, registries=slots)

    def count(event):
        def unexpected(*args, **kwargs):
            effects[event] += 1
            raise AssertionError(event)
        return unexpected

    with monkeypatch.context() as guard:
        guard.setattr(Registry, "build", count("builds"))
        guard.setattr(Path, "open", count("opens"))
        guard.setattr("builtins.open", count("opens"))
        guard.setattr(random, "Random", count("draws"))
        guard.setattr(random, "random", count("draws"))
        guard.setattr(logging, "getLogger", count("loggers"))
        report = experiment.validate()
        assert report == experiment.validate() == experiment.describe() == direct.validate()
    assert report.ok, report.errors
    assert report.deferred and all(item.stage == "prepare" for item in report.deferred)
    assert {k: req.key for k, req in report.requests.items()} == CASES[name]
    assert all(report.requests[spec["answer"]] for spec in settings["evaluation"]["metrics"].values())
    assert effects == {"builds": 0, "opens": 0, "draws": 0, "loggers": 0}


def test_resolution_keeps_roles_mappings_defaults_and_explicit_omissions(study):
    report = study("housing_linear").validate()
    assert report.requests["prediction"].unit == "CAD"
    assert report.representation.target_for("prediction")["_target_"] == "identity"
    assert report.effective["algorithm"]["cost"]["_target_"] == "empirical_risk"
    inverse = study("inverse_heat").validate()
    assert inverse.representation.target_for("coefficient") is None
    assert inverse.representation.inputs["order"] == ("x", "t")
    model = inverse.effective["algorithm"]["model"]
    assert model["field"]["activation"]["_target_"] == "tanh"
    gan = study("digit_generation").validate().effective["algorithm"]
    assert set(gan["models"]) == set(gan["costs"]) == {"generator", "discriminator"}


def invalid(report, code, path):
    assert not report.ok and all(e.code == code for e in report.errors), report.errors
    assert all(e.stage == "validate" and e.hint for e in report.errors)
    assert path in {e.path for e in report.errors}, report.errors


def test_typo_reaches_registered_adam_and_other_branches_still_report(study):
    """CFG-04 includes valid alternatives and the path to the supplied option."""
    base = study("housing_mlp")
    assert base.validate().ok
    algo = base.to_config()["algorithm"]
    optimiser = algo["procedure"]["optimiser"]
    optimiser["learning_rae"] = optimiser.pop("learning_rate")
    algo["model"]["activation"]["aproximate"] = True
    report = base.replace(algorithm=algo).validate()
    invalid(report, "REGISTRY_OPTION", "/algorithm/procedure/optimiser/learning_rae")
    assert "learning_rate" in next(e.hint for e in report.errors if e.path.endswith("learning_rae"))
    assert any(e.path == "/algorithm/model/activation/aproximate" for e in report.errors)


def test_incompatible_pairs_fail_after_successful_resolution(study, effects):
    """CFG-05 keeps valid registrations on both sides of each mismatch."""
    linear = study("housing_linear")
    mlp = study("housing_mlp")
    energy = study("point_generation")
    assert all(item.validate().ok for item in (linear, mlp, energy))
    algo = linear.to_config()["algorithm"]
    algo["model"] = mlp.config["algorithm"]["model"]
    invalid(linear.replace(algorithm=algo).validate(), "INCOMPATIBLE", "/algorithm/model")
    evaluation = linear.to_config()["evaluation"]
    evaluation["metrics"]["rmse"]["answer"] = "missing"
    invalid(linear.replace(evaluation=evaluation).validate(),
            "INCOMPATIBLE", "/evaluation/metrics/rmse/answer")
    algo = energy.to_config()["algorithm"]
    algo["cost"] = linear.config["algorithm"]["cost"]
    invalid(energy.replace(algorithm=algo).validate(), "INCOMPATIBLE", "/algorithm/cost")
    assert effects.total() == 0


def test_aliases_resolve_recursively_but_cannot_relax_the_schema(study):
    experiment = study("housing_mlp")
    algorithm = experiment.to_config()["algorithm"]
    algorithm["procedure"]["_target_"] = "train"
    algorithm["procedure"]["optimiser"]["_target_"] = "adaptive"
    algorithm["model"]["activation"]["_target_"] = "gaussian"
    alias = experiment.replace(algorithm=algorithm).validate()
    assert alias.ok and alias.effective == experiment.validate().effective
    assert alias.effective["algorithm"]["model"]["activation"]["approximate"] is True
    algorithm["procedure"]["max_steps"] = 2
    report = experiment.replace(algorithm=algorithm).validate()
    invalid(report, "CONFIG_SHAPE", "/algorithm/procedure")
    assert "max_steps" in report.errors[0].hint and "max_epochs" in report.errors[0].hint


def test_role_match_and_canonical_multi_model_update_form(study):
    experiment = study("digit_generation")
    algorithm = experiment.to_config()["algorithm"]
    procedure = algorithm["procedure"]
    procedure["updates"][1]["parameters"]["model"] = "missing"
    invalid(experiment.replace(algorithm=algorithm).validate(), "INCOMPATIBLE",
            "/algorithm/procedure/updates/1/parameters/model")
    procedure["_target_"] = "train"
    procedure["optimiser"] = procedure.pop("updates")[0]["optimiser"]
    invalid(experiment.replace(algorithm=algorithm).validate(), "CONFIG_SHAPE", "/algorithm/procedure")


def test_observation_counts_are_separate_from_domain_draws(study):
    experiment = study("inverse_heat")
    data = experiment.to_config()["data"]
    data["sampler"]["per_batch"]["initial"] -= 1
    invalid(experiment.replace(data=data).validate(), "INCOMPATIBLE", "/data/sampler/per_batch")


def test_validation_monitor_needs_a_metric_and_a_validation_split(study):
    experiment = study("housing_mlp")
    settings = experiment.to_config()
    procedure = settings["algorithm"]["procedure"]
    for monitor in ("val/missing", "test/rmse"):
        procedure["early_stopping"] = {"_target_": "stop", "monitor": monitor}
        invalid(experiment.replace(algorithm=settings["algorithm"]).validate(),
                "INCOMPATIBLE", "/algorithm/procedure/early_stopping/monitor")
    split = settings["data"]["split"]
    split.update(validation=0, train=0.9)
    invalid(experiment.replace(data=settings["data"]).validate(),
            "INCOMPATIBLE", "/algorithm/procedure/checkpoint/monitor")


def test_no_production_stand_ins_or_unknown_target_imports(study):
    settings = study("point_generation").to_config()
    settings["algorithm"]["model"]["_target_"] = "os.system"
    report = Experiment.from_config(settings).validate()
    invalid(report, "REGISTRY_OPTION", "/algorithm/model/_target_")
    assert all(e.path != "/problem/evidence/_target_" for e in report.errors)


def test_edits_and_replacement_cannot_change_an_existing_report(study, slots, monkeypatch):
    original = study("housing_mlp")
    report = original.describe()
    algorithm = original.to_config()["algorithm"]
    algorithm["model"]["hidden_dims"] = [-1]
    invalid(original.replace(algorithm=algorithm).validate(),
            "REGISTRY_OPTION", "/algorithm/model/hidden_dims")
    algorithm["model"]["hidden_dims"] = [64, 64]
    with monkeypatch.context() as guard:
        guard.setattr(Registry, "register", lambda *a, **kw: pytest.fail("Registered during edit"))
        guard.setattr(Registry, "replace", lambda *a, **kw: pytest.fail("Replaced during edit"))
        narrower = original.replace(algorithm=algorithm)
        assert narrower.validate().ok
    expected = original.to_config()
    expected["algorithm"]["model"]["hidden_dims"] = [64, 64]
    assert narrower.to_config() == expected
    assert original.validate() == report
    slots["activation"].replace("gelu", lambda approximate=False: None)
    assert original.validate().effective["algorithm"]["model"]["activation"]["approximate"] is False
    assert report.effective["algorithm"]["model"]["activation"]["approximate"] is True
    assert report.effective["algorithm"]["model"]["hidden_dims"] == (128, 128)


def test_redaction_and_ordinary_mapping_with_selector_like_data(study):
    logger = {"_target_": "log", "backend_options": {"token": "hidden-value", "_target_": "opaque"}}
    experiment = study("housing_linear").replace(monitor={"loggers": [logger]})
    report = experiment.describe()
    assert report.ok and "hidden-value" not in repr(report)
    assert report.effective["monitor"]["loggers"][0]["backend_options"]["_target_"] == "opaque"
    assert experiment.to_config()["monitor"]["loggers"][0]["backend_options"]["token"] == "hidden-value"


def test_observed_inputs_are_checked_before_build(study):
    base = study("digit_generation")
    problem = base.to_config()["problem"]
    problem["evidence"]["inputs"] = ["", "intensity"]
    invalid(base.replace(problem=problem).validate(), "REGISTRY_OPTION", "/problem/evidence/inputs")


def test_default_model_and_cost_roles_match_a_named_update(study):
    base = study("housing_mlp")
    algo = base.to_config()["algorithm"]
    procedure = algo["procedure"]
    procedure["updates"] = [{"parameters": {"model": "default"},
                             "optimiser": procedure.pop("optimiser")}]
    report = base.replace(algorithm=algo).validate()
    assert report.ok
    assert report.models["default"]["_target_"] == "mlp"
    assert report.costs["default"]["_target_"] == "empirical_risk"


def test_disallow_test_selection_through_a_per_update_schedule(study, slots):
    slots["schedule"] = Registry("schedules")
    slots["schedule"].register("plateau", lambda monitor: None)
    base = study("digit_generation")
    algo = base.to_config()["algorithm"]
    algo["procedure"]["updates"][1]["schedule"] = {"_target_": "plateau", "monitor": "test/loss"}
    invalid(base.replace(algorithm=algo).validate(),
            "INCOMPATIBLE", "/algorithm/procedure/updates/1/schedule/monitor")


def test_request_names_are_not_credential_options(study):
    base = study("point_generation")
    problem = base.to_config()["problem"]
    problem["requests"]["token_count"] = problem["requests"].pop("draw")
    evaluation = base.to_config()["evaluation"]
    for metric in evaluation["metrics"].values():
        metric["answer"] = "token_count"
    report = base.replace(problem=problem, evaluation=evaluation).describe()
    assert report.ok and report.requests["token_count"].key == ("draw_id",)


def test_declared_cost_can_reject_malformed_penalties_without_execution(study):
    base = study("station_forecast")
    algorithm = base.to_config()["algorithm"]
    algorithm["cost"]["penalties"] = 3
    invalid(base.replace(algorithm=algorithm).validate(), "REGISTRY_OPTION", "/algorithm/cost/penalties")


def test_replacing_a_child_is_detectable_even_with_identical_settings(study, slots):
    experiment = study("housing_mlp")
    before = experiment.validate()
    assert before.same_components(experiment.validate())
    slots["activation"].replace("gelu", lambda approximate=True: None)
    after = experiment.validate()
    assert before.effective == after.effective
    assert not before.same_components(after)


def test_schedule_is_checked_even_without_a_registry_child_link(study):
    base = study("housing_mlp")
    algo = base.to_config()["algorithm"]
    algo["procedure"]["schedule"] = {"_target_": "unregistered"}
    invalid(base.replace(algorithm=algo).validate(), "REGISTRY_OPTION",
            "/algorithm/procedure/schedule/_target_")


def test_unknown_target_mapping_and_wrong_loss_output_are_independent(study):
    base = study("digit_probabilities")
    settings = base.to_config()
    settings["representation"]["targets"]["typo"] = {"_target_": "identity"}
    settings["algorithm"]["model"]["output"] = "probabilities"
    report = base.replace(representation=settings["representation"],
                          algorithm=settings["algorithm"]).validate()
    invalid(report, "INCOMPATIBLE", "/representation/targets/typo")
    invalid(report, "INCOMPATIBLE", "/algorithm/model/output")
