"""Select one data-only declaration before any component can be built."""

from pathlib import Path

import pytest

from jrt.experiment import ConfigError, Experiment
from jrt.utils.registry import Registry


EXAMPLES = (Path(__file__).resolve().parents[2] / "docs/jrt-v3/Specifications"
            / "JRT-v3-phase-2-examples.yaml")


def test_select_housing_and_reject_duplicate_document_name_before_construction(tmp_path):
    builds = []
    datasets = Registry("datasets")
    datasets.register("housing", lambda: builds.append("housing"))
    study = Experiment.from_config(EXAMPLES, name="housing_linear", registries={"dataset": datasets})
    assert study.name == "housing_linear"
    assert study.config["algorithm"]["procedure"] == {"_target_": "least_squares", "solver": "qr"}

    source = tmp_path / "studies.yaml"
    source.write_text(EXAMPLES.read_text() + "\n---\nname: housing_linear\n")
    with pytest.raises(ConfigError, match="Duplicate document") as caught:
        Experiment.from_config(source, name=study.name, registries={"dataset": datasets})
    assert caught.value.issue.code == "CONFIG_SOURCE"
    assert caught.value.issue.path == "/name"
    assert caught.value.issue.stage == "parse"
    assert "studies.yaml:" in str(caught.value)
    assert builds == []


def test_multi_document_selection_requires_an_existing_name():
    """CFG-03 rejects ambiguity and unknown documents before validation."""
    for name in (None, "unknown"):
        with pytest.raises(ConfigError) as caught:
            Experiment.from_config(EXAMPLES, name=name)
        assert caught.value.issue.code == "CONFIG_SOURCE"
        assert caught.value.issue.path == "/name"


@pytest.mark.parametrize("text, reason", [
    ("name: a\ndata: {split: first, split: second}", "Duplicate key"),
    ("name: a\ndata: {1: one}", "string"),
    ("name: a\ndata: !!python/name:os.getcwd", "YAML"),
    ("name: a\ndata: &a [*a]", "cycle"),
    ("name: a\ndata: [", "YAML"),
])
def test_bad_yaml_is_a_source_error_with_location(tmp_path, text, reason):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match=reason) as caught:
        Experiment.from_config(path)
    assert caught.value.issue.code == "CONFIG_SOURCE"
    assert "bad.yaml:" in str(caught.value)


def test_mapping_and_file_settings_are_owned_and_replaceable():
    original = Experiment.from_config(EXAMPLES, name="housing_mlp")
    supplied = original.to_config()
    copy = Experiment.from_config(supplied)
    widths = supplied["algorithm"]["model"]["hidden_dims"]
    widths[0] = 64
    variant = original.replace(algorithm=supplied["algorithm"])
    widths.clear()
    assert copy.config == original.config
    assert original.config["algorithm"]["model"]["hidden_dims"] == (128, 128)
    assert variant.config["algorithm"]["model"]["hidden_dims"] == (64, 128)
    with pytest.raises(TypeError):
        original.config["algorithm"]["model"]["hidden_dims"][0] = 100
    with pytest.raises(ConfigError):
        original.replace(data={1: "non-string"})
    with pytest.raises(ConfigError):
        Experiment.from_config(supplied, name="different")
    assert copy.config == original.config


def test_nested_duplicate_has_the_original_path_and_a_safe_location(tmp_path):
    source = tmp_path / "nested.yaml"
    source.write_text("name: a\nmonitor:\n  loggers:\n    - token: not-for-display\n      token: other")
    with pytest.raises(ConfigError) as caught:
        Experiment.from_config(source)
    assert caught.value.issue.path == "/monitor/loggers/0/token"
    assert "nested.yaml:5:7" in str(caught.value)
    assert "not-for-display" not in str(caught.value)


def test_malformed_scalar_cannot_escape_as_a_constructor_error(tmp_path):
    source = tmp_path / "invalid.yaml"
    source.write_text("name: study\nseed: !!int wrong")
    with pytest.raises(ConfigError, match="invalid.yaml:2:7") as caught:
        Experiment.from_config(source)
    assert caught.value.issue.path == "/seed"
    assert caught.value.issue.code == "CONFIG_SOURCE"


def test_unsupported_timestamp_fails_before_scalar_construction(tmp_path):
    source = tmp_path / "timestamp.yaml"
    source.write_text("name: study\nseed: !!timestamp wrong")
    with pytest.raises(ConfigError, match="timestamp.yaml:2:7") as caught:
        Experiment.from_config(source)
    assert caught.value.issue.path == "/seed"
    assert caught.value.issue.code == "CONFIG_SOURCE"
