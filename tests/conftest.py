"""Select a JRT layer before pytest imports test modules."""

from pathlib import Path

import pytest

from .architecture import LAYER_PACKAGES


TEST_ROOT = Path(__file__).resolve().parent

# Activate a layer when its first package gets tests. Keep the standalone
# checks with the layer that owns them, even before a package directory exists.
STANDALONE = {0: ("test_layers.py", "test_documentation.py")}
LAYER_PATHS = {}
for level, packages in LAYER_PACKAGES.items():
    paths = packages + STANDALONE.get(level, ())
    if any((TEST_ROOT / path).exists() for path in paths):
        LAYER_PATHS[str(level)] = paths


def pytest_addoption(parser):
    parser.addoption(
        "--layer",
        choices=tuple(LAYER_PATHS),
        help="Collect only the specified JRT layer. Omit to run all layers.",
    )


def _outside_layer(path, layer):
    if path == TEST_ROOT or path in TEST_ROOT.parents:
        return False
    if TEST_ROOT not in path.parents:
        return True
    return path.relative_to(TEST_ROOT).parts[0] not in LAYER_PATHS[layer]


def pytest_configure(config):
    """Pytest bypasses ignore hooks for test files named on the command line."""
    layer = config.getoption("--layer")
    if layer is None:
        return
    for arg in config.args:
        path = (config.invocation_params.dir / arg.split("::", 1)[0]).resolve()
        if _outside_layer(path, layer):
            raise pytest.UsageError(f"{arg} is outside JRT Layer {layer}.")


def pytest_ignore_collect(collection_path, config):
    """Skip other layers before importing their tests or optional dependencies."""
    layer = config.getoption("--layer")
    if layer is not None and _outside_layer(collection_path, layer):
        return True
    return None
