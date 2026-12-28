"""Check registration permissions, lazy discovery, inspection and lookup."""

import math
import sys
from importlib import import_module

import pytest

from jrt.utils.registry import Registry, _matches


# ---------------------------------------------------------------------------
# Module allowlist matching
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "module, pattern, expected",
    [
        # Exact patterns cover only the named module.
        ("jrt.ml.models", "jrt.ml.models", True),
        ("jrt.ml.models.mlp", "jrt.ml.models", False),
        # A wildcard includes the package and descendants at any depth.
        ("jrt.ml.models", "jrt.ml.models.*", True),
        ("jrt.ml.models.mlp", "jrt.ml.models.*", True),
        ("jrt.ml.models.layers.siren", "jrt.ml.models.*", True),
        # A shared text prefix alone does not make a module a descendant.
        ("jrt.ml.models_other", "jrt.ml.models.*", False),
        ("jrt.ml", "jrt.ml.models.*", False),
    ],
)
def test_module_matches_allowlist_pattern(module, pattern, expected):
    assert _matches(module, pattern) is expected


# ---------------------------------------------------------------------------
# Enforcing the allowlist during registration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("modules", [__name__, ("sys", __name__)])
def test_allowlist_checks_the_caller_of_register(modules):
    """This test module can register a function defined in another module."""
    registry = Registry("functions", modules=modules)
    registry.register("sqrt", math.sqrt)

    assert registry.get("sqrt") is math.sqrt


def test_allowlist_rejects_before_validation_and_keeps_the_name_free(monkeypatch):
    """Allowing the target's module gives no permission to an unrelated caller."""
    validations = []
    registry = Registry(
        "functions",
        modules=("math", __name__),
        validator=validations.append,
    )

    # Temporarily simulate a caller outside the allowlist.
    with monkeypatch.context() as patch:
        patch.setitem(globals(), "__name__", "experiments.models_other")
        with pytest.raises(ValueError, match="allowlist") as exc_info:
            registry.register("sqrt", math.sqrt)

    assert "experiments.models_other" in str(exc_info.value)
    assert "sqrt" in str(exc_info.value)
    assert validations == []
    assert registry.select() == []

    registry.register("sqrt", math.sqrt)
    assert registry.get("sqrt") is math.sqrt
    assert len(validations) == 1


def test_allowlist_copies_the_supplied_patterns():
    """Editing the original list cannot change who can register entries."""
    modules = ["experiments.*"]
    registry = Registry("functions", modules=modules)
    modules.clear()

    with pytest.raises(ValueError, match="allowlist"):
        registry.register("sqrt", math.sqrt)


def test_empty_allowlist_leaves_registration_unrestricted():
    """Local registries can be used in tests and notebooks without setup."""
    registry = Registry("functions", modules=())
    registry.register("sqrt", math.sqrt)
    assert registry.get("sqrt") is math.sqrt


def test_replace_enforces_the_same_allowlist_as_register(monkeypatch):
    """Only an approved caller can change fields, even with the same callable."""
    registry = Registry("functions", modules=(__name__,))
    registry.register("sqrt", math.sqrt)
    with monkeypatch.context() as patch:
        patch.setitem(globals(), "__name__", "unapproved")
        with pytest.raises(ValueError, match="allowlist"):
            registry.replace("sqrt", math.sin)
    assert registry.get("sqrt") is math.sqrt

    registry.replace("sqrt", math.sqrt, description="Square root")
    assert registry.entry("sqrt").description == "Square root"


# ---------------------------------------------------------------------------
# Terminal and notebook inspection
# ---------------------------------------------------------------------------

def test_registry_display_leaves_registration_modules_pending():
    """Even a partially populated registry must be safe to inspect."""
    models = Registry("models", modules=(__name__, "missing_catalogue"))
    models.register("mlp", lambda: None, description=None)

    assert "loaded=False" in repr(models)
    assert "1 entry, 0 aliases (imports pending)" in str(models)
    table = models._repr_html_()
    assert "imports pending" in table
    assert "mlp" in table


def test_registry_table_escapes_labels_and_descriptions():
    """Treat researcher-supplied text as data in a notebook."""
    models = Registry("A&B")
    models.register("a<b", lambda: None, aliases=("a>b",), description="<script>")

    table = models._repr_html_()
    assert "A&amp;B" in table
    assert "a&lt;b" in table
    assert "a&gt;b" in table
    assert "&lt;script&gt;" in table
    assert "<script>" not in table


# ---------------------------------------------------------------------------
# Lazy loading of registration modules
# ---------------------------------------------------------------------------

@pytest.fixture
def model_package(tmp_path, monkeypatch):
    """Give each test a real package and remove its cached modules afterwards."""
    folder = tmp_path / "_jrt_test_models"
    folder.mkdir()
    (folder / "__init__.py").touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    package = import_module(folder.name)
    yield folder, package

    for name in list(sys.modules):
        if name == folder.name or name.startswith(folder.name + "."):
            del sys.modules[name]


def test_lazy_lookup_imports_an_explicit_catalogue(model_package):
    """A single allowlisted module can register selected implementations."""
    folder, package = model_package
    (folder / "mlp.py").write_text("def mlp(width=128):\n    return width\n")
    (folder / "catalogue.py").write_text(
        "from . import models\n"
        "from .mlp import mlp\n"
        "models.register('mlp', mlp)\n"
    )
    (folder / "unrelated.py").write_text("raise AssertionError('Unexpected import')\n")

    package.models = Registry("models", modules="_jrt_test_models.catalogue")
    assert "_jrt_test_models.catalogue" not in sys.modules
    assert "_jrt_test_models.mlp" not in sys.modules

    mlp = package.models.get("mlp")
    assert mlp is package.mlp.mlp
    assert package.models.build("mlp", width=256) == 256
    with pytest.raises(KeyError):
        package.models.get("_jrt_test_models.unrelated")
    assert "_jrt_test_models.unrelated" not in sys.modules


def test_lazy_discovery_walks_a_package_only_once(model_package):
    """A wildcard discovers nested modules on the first catalogue request."""
    folder, package = model_package
    layers = folder / "layers"
    layers.mkdir()
    (layers / "__init__.py").touch()
    (layers / "siren.py").write_text(
        "from .. import models\n"
        "models.register('siren', lambda omega=30: omega)\n"
    )
    package.models = Registry("models", modules=("_jrt_test_models.*",))
    assert package.models.describe()["siren"]["options"] == {"omega": 30}

    # A second scan would find this file even though Python cached siren.py.
    (folder / "late.py").write_text("raise AssertionError('Scanned twice')\n")
    assert package.models.select() == ["siren"]
    assert package.models.get("siren")() == 30


def test_lazy_loading_retries_a_failed_import(model_package):
    """Retry the failed module without losing entries from cached siblings."""
    folder, package = model_package
    (folder / "first.py").write_text(
        "from . import models\n"
        "models.register('first', lambda: 1)\n"
    )
    (folder / "second.py").write_text(
        "from . import models, ready\n"
        "models.register('second', lambda: 2, aliases='two' if ready else 'temporary')\n"
        "if not ready:\n"
        "    raise ImportError('Dependency unavailable')\n"
    )
    package.models = Registry(
        "models", modules=("_jrt_test_models.first", "_jrt_test_models.second")
    )
    package.ready = False
    with pytest.raises(ImportError, match="Dependency unavailable"):
        package.models.select()

    package.ready = True
    assert package.models.select() == ["first", "second"]
    assert package.models.get("two") is package.models.get("second")
    # Retrying with the same alias could hide a stale index from the first attempt.
    with pytest.raises(KeyError, match="temporary"):
        package.models.entry("temporary")


def test_lazy_loading_reports_recursive_lookup(model_package):
    """An importing module cannot query the registry it is still populating."""
    folder, package = model_package
    (folder / "recursive.py").write_text("from . import models\nmodels.select()\n")
    package.models = Registry("models", modules="_jrt_test_models.recursive")

    with pytest.raises(RuntimeError, match="models.*loading"):
        package.models.select()


def test_lazy_import_error_in_a_child_registry_keeps_its_cause(model_package):
    """A KeyError inside an import must not be mistaken for a missing layer."""
    folder, package = model_package
    (folder / "layers.py").write_text("raise KeyError('missing setting')\n")
    layers = Registry("layers", modules="_jrt_test_models.layers")
    package.models = Registry("models")
    package.models.register("mlp", lambda layer: layer, components={"layer": layers})

    with pytest.raises(KeyError, match="missing setting"):
        package.models.resolve("mlp", layer={"_target_": "siren"})


# ---------------------------------------------------------------------------
# Registry discovery and metadata filters
# ---------------------------------------------------------------------------

def test_describe_lists_options_and_component_registries_without_building():
    """A required parameter and an explicit None default must stay distinguishable."""
    models = Registry("models")
    layers = Registry("layers")

    def mlp(layer, width=128, *, input_encoding=None):
        raise AssertionError("Discovery must not build a model")

    models.register(
        "mlp",
        mlp,
        description="Multilayer perceptron",
        metadata={"linear": False},
        components={"layer": layers},
    )
    info = models.describe()["mlp"]

    assert info["description"] == "Multilayer perceptron"
    assert info["options"] == {"layer": None, "width": 128, "input_encoding": None}
    assert info["required"] == ["layer"]
    assert info["metadata"] == {"linear": False}
    assert info["components"] == {"layer": "layers"}
    assert info["module"] == mlp.__module__
    assert info["qualified_name"] == mlp.__qualname__


def test_describe_excludes_runtime_inputs_and_preserves_the_original_entry():
    """Only configurable options appear, and editing the report leaves them intact."""
    metrics = Registry("metrics", kind="function", contract=("y_true", "y_pred"))

    def error(y_true, y_pred, *, weight=1.0):
        raise AssertionError("Discovery must not evaluate a metric")

    metrics.register("error", error, metadata={"better": "lower"})
    info = metrics.describe()["error"]
    assert info["options"] == metrics.resolve("error") == {"weight": 1.0}
    assert info["required"] == []

    info["options"]["weight"] = 0.5
    info["metadata"]["better"] = "higher"
    assert metrics.resolve("error") == {"weight": 1.0}
    assert metrics.entry("error").metadata["better"] == "lower"


def test_describe_stops_at_a_link_to_the_same_registry():
    """A wrapper can take another layer without expanding all layers again."""
    layers = Registry("layers")

    class Wrapper:
        def __call__(self, layer):
            raise AssertionError("Discovery must not call the wrapper")

    layers.register("wrapper", Wrapper(), components={"layer": layers})
    info = layers.describe()["wrapper"]

    assert info["components"] == {"layer": "layers"}
    assert info["qualified_name"] == Wrapper.__qualname__


def test_select_matches_every_filter_and_sorts_names():
    """Register out of alphabetical order so ordering is visible to the test."""
    metrics = Registry("metrics", kind="function", contract=("y_true", "y_pred"))
    metrics.register(
        "squared_error",
        lambda y_true, y_pred: (y_true - y_pred) ** 2,
        metadata={"better": "lower", "differentiable": True},
    )
    metrics.register(
        "accuracy",
        lambda y_true, y_pred: y_true == y_pred,
        metadata={"better": "higher", "differentiable": False},
    )
    metrics.register(
        "error_rate",
        lambda y_true, y_pred: y_true != y_pred,
        metadata={"better": "lower", "differentiable": False},
    )

    assert metrics.select() == ["accuracy", "error_rate", "squared_error"]
    assert list(metrics.describe()) == metrics.select()
    assert metrics.select(better="lower") == ["error_rate", "squared_error"]
    assert metrics.select(better="lower", differentiable=True) == ["squared_error"]
    assert metrics.select(better="higher", differentiable=True) == []


def test_select_distinguishes_missing_metadata_from_explicit_none():
    """Only entries that declare the requested key can match a filter."""
    models = Registry("models")
    models.register("linear", lambda: 1, metadata={"activation": None})
    models.register("unspecified", lambda: 2)

    assert models.select(activation=None) == ["linear"]
    assert models.select(unknown=None) == []


def test_empty_registry_has_no_descriptions_or_matches():
    registry = Registry("models")
    assert registry.describe() == {}
    assert registry.select() == []


# ---------------------------------------------------------------------------
# Lookup errors and spelling suggestions
# ---------------------------------------------------------------------------

def test_get_suggests_closest_name():
    """A typo raises KeyError and suggests the closest registered name."""
    registry = Registry("functions")
    registry.register("square", lambda x: x**2)
    registry.register("cube", lambda x: x**3)

    # The transposed letters are intentional. The caller must correct the name.
    with pytest.raises(KeyError) as exc_info:
        registry.get("sqaure")

    message = str(exc_info.value)
    assert "sqaure" in message
    assert "functions" in message
    assert "Did you mean 'square'?" in message


@pytest.mark.parametrize(
    "registered_names",
    [(), ("square",)],
    ids=["empty", "unrelated"],
)
def test_get_raises_without_a_close_match(registered_names):
    """Empty registries and unrelated entries give no spelling suggestion."""
    registry = Registry("functions")

    for name in registered_names:
        registry.register(name, lambda x: x**2)

    with pytest.raises(KeyError) as exc_info:
        registry.get("temperature")

    message = str(exc_info.value)
    assert "temperature" in message
    assert "functions" in message
    assert "Did you mean" not in message
