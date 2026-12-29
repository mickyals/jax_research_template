"""Verify the shipped schema and each independent structural mutation."""

import csv
import json
from importlib.resources import files
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from jrt.experiment import Experiment


SPEC = Path(__file__).resolve().parents[2] / "docs/jrt-v3/Specifications"
EXAMPLES = SPEC / "JRT-v3-phase-2-examples.yaml"
with (SPEC / "configuration-variants.csv").open(encoding="utf-8", newline="") as stream:
    VARIANTS = list(csv.DictReader(stream))


def test_wheel_schema_matches_the_phase_2_contract():
    resource = files("jrt.experiment").joinpath("experiment.schema.json")
    assert resource.read_bytes() == (SPEC / "JRT-v3-phase-2.schema.json").read_bytes()
    Draft202012Validator.check_schema(json.loads(resource.read_bytes()))
    assert [edit["variant_id"] for edit in VARIANTS] == [f"NEG-{i:02d}" for i in range(1, 16)]


@pytest.mark.parametrize("edit", VARIANTS, ids=lambda edit: edit["variant_id"])
def test_independent_structural_mutation(edit):
    """CFG-02 applies each edit to a fresh copy, once and at the specified path."""
    original = Experiment.from_config(EXAMPLES, name=edit["document"])
    settings = original.to_config()
    *parents, leaf = edit["path"].strip("/").split("/")
    obj = settings
    for key in parents:
        obj = obj[key]
    obj[leaf] = json.loads(edit["value_json"])
    errors = Experiment.from_config(settings).validate().errors
    assert errors and all(e.stage == "validate" and e.code == "CONFIG_SHAPE" for e in errors)
    assert any(e.path and (e.path == edit["path"] or edit["path"].startswith(e.path + "/")
                           or e.path.startswith(edit["path"] + "/")) for e in errors)
    assert not any(e.code == "CONFIG_SHAPE" for e in original.validate().errors)


def test_missing_fields_are_identified_individually():
    settings = Experiment.from_config(EXAMPLES, name="housing_linear").to_config()
    del settings["seed"], settings["tier"]
    errors = Experiment.from_config(settings).validate().errors
    assert sorted(e.path for e in errors) == ["/seed", "/tier"]
    assert all(e.code == "CONFIG_SHAPE" and e.path[1:] in e.message for e in errors)


def test_experiment_guide(monkeypatch):
    """Run the walkthrough only in the experiment layer."""
    import doctest

    root = SPEC.parents[2]
    monkeypatch.chdir(root)
    result = doctest.testfile(str(root / "docs/guides/experiment.md"),
                              module_relative=False, encoding="utf-8")
    assert result.attempted and not result.failed
