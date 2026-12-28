"""ARC-01 checks explicit imports without executing the fixture modules."""

import pytest

from tests.architecture import (
    INDEPENDENT_LEAVES,
    boundary_violations,
    check_repository,
    dependency_depths,
    read_graph,
)


@pytest.fixture
def library(tmp_path):
    """Give the repository check a minimal, independent source tree."""
    jrt = tmp_path / "jrt"
    jrt.mkdir()
    (jrt / "__init__.py").touch()
    for package in ("utils", "datamodel", "run", "ml"):
        (jrt / package).mkdir()
        (jrt / package / "__init__.py").touch()
    for leaf in INDEPENDENT_LEAVES:
        tmp_path.joinpath(*leaf.split(".")).with_suffix(".py").touch()
    return jrt


def test_host_import_is_forbidden_even_without_a_cycle(library):
    host = library / "run/host.py"
    host.write_text("def execute():\n    from jrt import utils\n")
    assert check_repository(read_graph(library.parent))["jrt.run.host"] == 1

    host.write_text("def execute():\n    from jrt import ml\n")
    graph = read_graph(library.parent)
    assert dependency_depths(graph)["jrt.run.host"] == 1
    with pytest.raises(ValueError) as error:
        check_repository(graph)
    assert str(error.value).splitlines() == [
        "JRT import violations:",
        "jrt/run/host.py:2: jrt.run.host -> jrt.ml (forbidden import)",
    ]


def test_cycle_fails_with_only_permitted_edges(library):
    (library / "run/events.py").write_text("from . import host\n")
    (library / "run/host.py").write_text("from . import events\n")
    graph = read_graph(library.parent)
    assert boundary_violations(graph) == []
    with pytest.raises(ValueError) as error:
        check_repository(graph)
    assert str(error.value) == "Import cycle: jrt.run.events -> jrt.run.host -> jrt.run.events"
