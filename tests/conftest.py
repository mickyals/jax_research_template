"""Select a JRT layer before pytest imports test modules."""

from pathlib import Path

import pytest

from .architecture import LAYER_PACKAGES


TEST_ROOT = Path(__file__).resolve().parent

# Run the full dataset scans only when explicitly requested with pytest tests/real_data.
collect_ignore = ["real_data"]

# Activate a layer when its first package gets tests. Keep the standalone
# checks with the layer that owns them, even before a package directory exists.
STANDALONE = {
    0: ("test_layers.py", "test_documentation.py", "acceptance/test_arc_01.py",
        "real_data/test_mnist.py"),
    1: ("real_data/test_mnist_view.py",),
    2: ("real_data/test_image_batches.py",),
    3: ("recovery/test_state.py", "real_data/test_records.py", "real_data/test_recovery.py"),
    4: ("integration/test_housing.py", "integration/test_housing_mlp.py",
        "recovery/test_continuation.py", "recovery/test_ridge.py", "real_data/test_binding.py"),
}
LAYER_PATHS = {}
for level, packages in LAYER_PACKAGES.items():
    paths = [TEST_ROOT / path for path in packages + STANDALONE.get(level, ())]
    if any(path.exists() for path in paths):
        LAYER_PATHS[str(level)] = paths


def pytest_addoption(parser):
    parser.addoption(
        "--layer",
        choices=tuple(LAYER_PATHS),
        help="Collect only the specified JRT layer. Omit to run all layers.",
    )


def _outside_layer(path, layer):
    # Traverse the parents of a selected file without collecting its siblings.
    return not any(
        path.is_relative_to(entry) or entry.is_relative_to(path)
        for entry in LAYER_PATHS[layer]
    )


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
