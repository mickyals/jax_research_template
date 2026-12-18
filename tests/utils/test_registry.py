"""Test registry entries, discovery, lookup, configuration, and construction."""

import math
import sys
from dataclasses import FrozenInstanceError, dataclass
from importlib import import_module

import pytest

from jrt.utils.registry import Entry, Registry, _matches
from jrt.utils.schema import Field, Schema, ValidationError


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
# Explicit replacement during notebook development
# ---------------------------------------------------------------------------

def test_register_suggests_replacement_or_a_new_name_on_cell_rerun():
    """Rerunning a definition can create a new function with the same qualified name."""
    losses = Registry("losses")

    def make_loss(power):
        def loss(error):
            return abs(error) ** power

        return loss

    original = make_loss(1)
    losses.register("custom", original)
    for candidate in (original, make_loss(2)):
        with pytest.raises(ValueError) as exc_info:
            losses.register("custom", candidate)
        assert "replace('custom'," in str(exc_info.value)
        assert "new name" in str(exc_info.value)
        assert losses.get("custom") is original


def test_replace_inherits_fields_and_preserves_previously_built_functions():
    """A replacement changes future builds while earlier bindings keep their target."""
    losses = Registry("losses", kind="function", contract=("error",))
    losses.register(
        "custom",
        lambda error: abs(error),
        description="Custom penalty",
        metadata={"better": "lower"},
        aliases=("penalty",),
    )
    original = losses.entry("custom")
    bound = losses.build("penalty")

    def squared(error):
        return error**2

    losses.replace("custom", squared)

    current = losses.entry("penalty")
    assert current is losses.entry("custom")
    assert current.target is squared
    assert current.description == original.description
    assert current.metadata == original.metadata
    assert current.aliases == original.aliases
    assert original.target(-3) == bound(-3) == 3
    assert losses.build("custom")(-3) == 9


def test_replace_updates_fields_and_releases_old_aliases():
    """An explicit field value replaces the entire field, including empty values."""
    models = Registry("models")
    layers = Registry("layers")
    layers.register("dense", lambda: 32)
    models.register(
        "model",
        lambda layer: layer,
        aliases=("old", "shared"),
        description="Old model",
        metadata={"version": 1},
        components={"layer": layers},
    )
    models.replace(
        "old",
        lambda layer: layer * 2,
        aliases=("shared", "new"),
        description="Updated model",
        metadata={"width": 64},
    )

    assert models.select() == ["model"]
    assert models.build("new", layer={"_target_": "dense"}) == 64
    assert models.entry("shared").metadata == {"width": 64}
    assert models.entry("model").description == "Updated model"
    models.register("old", lambda: 1)

    # A target without a layer parameter must explicitly drop the inherited link.
    with pytest.raises(ValueError, match="layer"):
        models.replace("model", lambda: 128)
    assert models.entry("new").components["layer"] is layers

    models.replace(
        "model", lambda: 128, aliases=(), description="", metadata={}, components={}
    )
    assert models.build("model") == 128
    assert models.entry("model").description == ""
    assert models.entry("model").metadata == {}
    assert models.entry("model").components == {}
    with pytest.raises(KeyError):
        models.get("shared")


def test_failed_replacements_keep_the_original_entry_and_index():
    """The name, aliases, contract and metadata must all pass before a swap."""
    losses = Registry(
        "losses", kind="function", contract=("x",), validator=Schema({"version": int})
    )
    losses.register("custom", lambda x: x, aliases=("old",), metadata={"version": 1})
    losses.register("other", lambda x: -x, aliases=("taken",), metadata={"version": 2})
    original = losses.entry("custom")
    other = losses.entry("other")

    with pytest.raises(KeyError, match="missing"):
        losses.replace("missing", lambda x: x)
    with pytest.raises(ValueError, match="other"):
        losses.replace("custom", other.target)
    with pytest.raises(ValueError, match="taken"):
        losses.replace("custom", lambda x: x, aliases=("free", "taken"))
    with pytest.raises(TypeError, match="must accept x"):
        losses.replace("custom", lambda y: y)
    with pytest.raises(ValidationError):
        losses.replace("custom", lambda x: x, aliases=("free",), metadata={})

    assert losses.entry("custom") is losses.entry("old") is original
    assert losses.entry("taken") is other
    assert losses.select() == ["custom", "other"]
    with pytest.raises(KeyError):
        losses.entry("free")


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
# Aliases and canonical names
# ---------------------------------------------------------------------------

def test_aliases_share_one_entry_and_one_catalogue_listing():
    """The entry owns a snapshot of its aliases, even if the input list changes."""
    metrics = Registry("metrics")
    aliases = ["mae", "l1_error"]

    def mean_absolute_error():
        pass

    metrics.register("mean_absolute_error", mean_absolute_error, aliases=aliases)
    aliases.clear()

    record = metrics.entry("mean_absolute_error")
    assert record.aliases == ("mae", "l1_error")
    assert metrics.entry("mae") is record
    assert metrics.get("l1_error") is mean_absolute_error
    assert metrics.select() == ["mean_absolute_error"]
    catalogue = metrics.describe()
    assert list(catalogue) == ["mean_absolute_error"]
    assert catalogue["mean_absolute_error"]["aliases"] == ["mae", "l1_error"]


@pytest.mark.parametrize(
    "name, aliases, conflict",
    [
        # Collisions with a previously registered name or alias.
        ("mae", (), "mae"),
        ("other", ("free", "mean_absolute_error"), "mean_absolute_error"),
        ("other", ("free", "mae"), "mae"),
        # Repeated names within a single registration.
        ("other", ("free", "other"), "other"),
        ("other", ("free", "free"), "free"),
    ],
)
def test_alias_collisions_leave_the_registry_unchanged(name, aliases, conflict):
    """Reject the entire registration, including any earlier valid aliases."""
    metrics = Registry("metrics")
    metrics.register("mean_absolute_error", lambda: 1, aliases=("mae",))

    with pytest.raises(ValueError, match=conflict):
        metrics.register(name, lambda: 2, aliases=aliases)

    assert metrics.entry("mae") is metrics.entry("mean_absolute_error")
    assert metrics.select() == ["mean_absolute_error"]
    metrics.register("other", lambda: 3, aliases=("free",))
    assert metrics.build("free") == 3


@pytest.mark.parametrize("alias", ["", " \t", None, 42])
def test_alias_must_be_a_nonempty_string(alias):
    metrics = Registry("metrics")
    with pytest.raises(ValueError, match="nonempty string"):
        metrics.register("mean_absolute_error", lambda: 1, aliases=(alias,))
    assert metrics.select() == []


def test_aliases_work_at_each_level_of_a_configuration():
    """Resolve aliases to canonical names without rewriting the input mapping."""
    layers = Registry("layers")
    models = Registry("models")
    layers.register("dense", lambda width=128: width, aliases=("fc",))
    models.register(
        "multilayer_perceptron",
        lambda layer: layer,
        aliases=("mlp",),
        components={"layer": layers},
    )

    config = {"_target_": "fc"}
    assert models.resolve("mlp", layer=config) == {
        "layer": {"_target_": "dense", "width": 128}
    }
    assert models.build("mlp", layer=config) == 128
    assert config == {"_target_": "fc"}


def test_alias_spelling_hint_uses_the_whole_alias():
    """A single string is one alias, and typos can suggest it."""
    metrics = Registry("metrics")
    metrics.register("mean_absolute_error", lambda: 1, aliases="mae")
    assert metrics.entry("mae").aliases == ("mae",)
    with pytest.raises(KeyError, match="Did you mean 'mae'"):
        metrics.get("maee")


# ---------------------------------------------------------------------------
# Entry records and component relationships
# ---------------------------------------------------------------------------

def test_entry_describes_a_model_without_constructing_it():
    """Inspect an MLP and its layer registry without constructing the model."""
    models = Registry("models")
    layers = Registry("layers")

    class MLP:
        def __init__(self, width, layer):
            raise AssertionError("Inspecting an entry must not build the model")

    models.register(
        "mlp",
        MLP,
        description="Multilayer perceptron",
        metadata={"task": "regression"},
        components={"layer": layers},
    )

    record = models.entry("mlp")
    assert isinstance(record, Entry)
    assert record.name == "mlp"
    assert record.target is models.get("mlp") is MLP
    assert record.description == "Multilayer perceptron"
    assert record.metadata == {"task": "regression"}
    assert record.components["layer"] is layers


def test_entry_defaults_for_simple_registration():
    """Existing registrations need no extra arguments."""
    registry = Registry("functions")
    registry.register("square", lambda x: x**2)

    record = registry.entry("square")
    assert record.aliases == ()
    assert record.description == ""
    assert record.metadata == {}
    assert record.components == {}


def test_entry_protects_its_mappings_and_keeps_child_registries_live():
    """Copy the mappings so the caller cannot replace a registered link."""
    models = Registry("models")
    layers = Registry("layers")
    metadata = {"task": "regression"}
    components = {"layer": layers}
    models.register(
        "mlp", lambda layer: layer, metadata=metadata, components=components
    )

    metadata.clear()
    components.clear()
    record = models.entry("mlp")
    assert record.metadata["task"] == "regression"

    # A layer registered later is visible through the original link.
    def siren(omega_0=30):
        return omega_0

    layers.register("siren", siren)
    assert record.components["layer"].get("siren") is siren

    with pytest.raises(FrozenInstanceError):
        record.name = "other"
    with pytest.raises(TypeError):
        record.metadata["task"] = "classification"
    with pytest.raises(TypeError):
        record.components["layer"] = Registry("other")


def test_component_links_require_a_configurable_option_and_a_registry():
    """Catch incorrect component declarations before storing the entry."""
    models = Registry("models")
    layers = Registry("layers")

    def mlp(layer):
        return layer

    with pytest.raises(ValueError, match="layre"):
        models.register("mlp", mlp, components={"layre": layers})
    with pytest.raises(TypeError, match="layer"):
        models.register("mlp", mlp, components={"layer": "layers"})

    models.register("mlp", mlp, components={"layer": layers})
    assert models.entry("mlp").components["layer"] is layers


def test_runtime_input_cannot_be_a_configurable_component():
    """A function's call-time inputs cannot be supplied by child registries."""
    activations = Registry("activations", kind="function", contract=("x",))

    with pytest.raises(ValueError, match="'x' is not a configurable option"):
        activations.register(
            "relu", lambda x: max(0, x), components={"x": Registry("inputs")}
        )


# ---------------------------------------------------------------------------
# Metadata validation through dependency injection
# ---------------------------------------------------------------------------

def test_metric_schema_checks_metadata_before_registration():
    """A failed schema check leaves the name and alias available for a retry."""
    metric_schema = Schema({
        "better": Field(str, choices=("higher", "lower")),
        "differentiable": bool,
    })
    metrics = Registry(
        "metrics",
        kind="function",
        contract=("y_true", "y_pred"),
        validator=metric_schema,
    )

    def squared_error(y_true, y_pred):
        return (y_true - y_pred) ** 2

    with pytest.raises(ValidationError) as exc_info:
        metrics.register(
            "squared_error",
            squared_error,
            aliases=("se",),
            metadata={"better": "sideways"},
        )

    # Preserve the schema's complete error report.
    assert exc_info.value.errors == (
        "Field 'better' must be one of ('higher', 'lower').",
        "Missing required field 'differentiable'.",
    )
    with pytest.raises(KeyError):
        metrics.get("squared_error")

    metadata = {"better": "lower", "differentiable": True}
    metrics.register("squared_error", squared_error, aliases=("se",), metadata=metadata)
    assert metrics.entry("squared_error").metadata == metadata
    assert metrics.build("squared_error")(5, 3) == 4
    assert metrics.build("se")(5, 3) == 4


def test_omitting_metadata_still_checks_required_fields():
    """A registry without a validator remains independent of the metric rules."""
    metrics = Registry("metrics", validator=Schema({"better": str}))
    models = Registry("models")

    with pytest.raises(ValidationError, match="Missing required field 'better'"):
        metrics.register("score", lambda: 1)

    models.register("linear", lambda: 1)
    assert models.entry("linear").metadata == {}


def test_plain_function_can_validate_metadata():
    """The registry calls the supplied validator once, on the stored snapshot."""
    calls = []

    def check_metadata(metadata):
        calls.append(metadata)

    models = Registry("models", validator=check_metadata)
    models.register("linear", lambda: 1, metadata={"linear": True})
    models.build("linear")

    assert len(calls) == 1
    assert calls[0] is models.entry("linear").metadata


@pytest.mark.parametrize("outer", ["register", "replace"])
@pytest.mark.parametrize("inner", ["register", "replace"])
def test_validator_cannot_write_to_its_own_registry(outer, inner):
    """A nested write must never claim an alias before the outer write commits."""
    def validate(metadata):
        if metadata.get("nested"):
            if inner == "register":
                models.register("nested", lambda: 3, aliases="shared")
            else:
                models.replace("other", lambda: 3, aliases="shared")

    models = Registry("models", validator=validate)
    models.register("original", lambda: 1, aliases="old")
    models.register("other", lambda: 2, aliases="second")
    original = models.entry("original")
    other = models.entry("other")

    with pytest.raises(RuntimeError, match="models.*validat"):
        if outer == "register":
            models.register("new", lambda: 4, aliases="shared", metadata={"nested": True})
        else:
            models.replace("old", lambda: 4, aliases="shared", metadata={"nested": True})

    assert models.select() == ["original", "other"]
    assert models.entry("original") is models.entry("old") is original
    assert models.entry("other") is models.entry("second") is other
    # A failed validation must release both the guard and the proposed names.
    models.register("new", lambda: 5, aliases="shared")
    assert models.build("shared") == 5


def test_iterating_aliases_cannot_replace_an_entry_behind_the_index():
    """Collect caller-owned iterables under the same guard as validation."""
    models = Registry("models")

    def aliases():
        models.register("p", lambda: 1, aliases="old")
        yield "new"

    with pytest.raises(RuntimeError, match="models"):
        models.register("p", lambda: 2, aliases=aliases())

    assert models.select() == []
    models.register("p", lambda: 3, aliases=("old", "new"))
    with pytest.raises(RuntimeError, match="models"):
        models.replace("p", lambda: 4, aliases=aliases())
    assert models.entry("old") is models.entry("new")
    assert models.build("p") == 3


def test_validator_can_read_entries_and_write_to_another_registry():
    """Only writes to the registry under validation are blocked."""
    reports = Registry("reports")

    def validate(metadata):
        if "source" in metadata:
            reports.register("report", models.get(metadata["source"]))

    models = Registry("models", validator=validate)
    models.register("base", lambda: 1)
    models.register("variant", lambda: 2, metadata={"source": "base"})

    assert reports.get("report") is models.get("base")
    assert models.build("variant") == 2


def test_registry_rejects_a_non_callable_validator():
    """Catch an invalid dependency when the registry is created."""
    with pytest.raises(TypeError, match="validator must be callable"):
        Registry("metrics", validator={"better": str})


def test_registry_does_not_silently_accept_a_boolean_validator_result():
    """A schema must raise on failure. A field predicate has a different contract."""
    metrics = Registry("metrics", validator=lambda metadata: False)

    with pytest.raises(TypeError, match="return None"):
        metrics.register("score", lambda: 1)
    with pytest.raises(KeyError):
        metrics.get("score")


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
# Registration errors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["", " \t", None, 42, []])
def test_register_rejects_invalid_names_before_validation(name):
    """An alias cannot rescue a missing canonical name."""
    calls = []
    models = Registry("models", validator=calls.append)
    with pytest.raises(ValueError, match="nonempty string"):
        models.register(name, lambda: 1, aliases="alias")

    assert calls == []
    assert models.select() == []
    models.register("model", lambda: 2, aliases="alias")
    assert models.build("alias") == 2


def test_register_rejects_duplicate_name():
    """A second function cannot replace an entry under an existing name."""
    # Arrange
    registry = Registry("functions")

    def square(x):
        return x**2

    def cube(x):
        return x**3

    registry.register("square", square)

    # Act and assert
    with pytest.raises(ValueError):
        registry.register("square", cube)

    assert registry.get("square") is square


def test_register_rejects_duplicate_function():
    """A rejected second name stays available for a different function."""
    # Arrange
    registry = Registry("functions")

    def square(x):
        return x**2

    def cube(x):
        return x**3

    registry.register("square", square)

    # Use a fresh name so only the duplicate-function guard can trigger.
    with pytest.raises(ValueError):
        registry.register("power", square)

    # The rejected registration must leave the new name available.
    registry.register("power", cube)
    assert registry.get("square") is square
    assert registry.get("power") is cube


def test_equal_but_distinct_callable_instances_can_have_separate_entries():
    """The registry checks object identity even when targets compare equal."""
    @dataclass
    class Scale:
        factor: int

        def __call__(self, x):
            return self.factor * x

    first, second = Scale(2), Scale(2)
    assert first == second and first is not second
    transforms = Registry("transforms", kind="function", contract=("x",))
    transforms.register("first", first)
    transforms.register("second", second)

    assert transforms.get("first") is first
    assert transforms.get("second") is second


def test_register_rejects_non_callable():
    """A string naming a function must fail before signature inspection."""
    registry = Registry("functions")

    # Signature inspection also raises TypeError, but gives the wrong advice here.
    with pytest.raises(TypeError, match="must be callable"):
        registry.register("square", "square")


# ---------------------------------------------------------------------------
# Explicit JRT options and backend-specific dictionaries
# ---------------------------------------------------------------------------

def test_register_rejects_kwargs_before_storing_the_name_or_alias():
    """Even a factory without a contract must declare its options."""
    stores = Registry("stores")

    def open_dataset(path, **kwargs):
        raise AssertionError("Registration must not open a dataset")

    with pytest.raises(TypeError) as exc_info:
        stores.register("netcdf", open_dataset, aliases=("nc",))

    message = str(exc_info.value)
    assert "netcdf" in message
    assert "**kwargs" in message
    assert "backend_options" in message
    assert stores.select() == []

    # A corrected wrapper can reuse both names.
    stores.register(
        "netcdf", lambda path, backend_options=None: path, aliases=("nc",)
    )
    assert stores.entry("nc").name == "netcdf"


def test_register_rejects_variadic_keywords_on_classes_and_functions():
    """The parameter kind matters even when the author names it something else."""
    class Model:
        def __init__(self, width=128, **extras):
            pass

    def line(x, y, **style):
        pass

    models = Registry("models")
    plots = Registry("plots", kind="function", contract=("x", "y"))
    with pytest.raises(TypeError, match=r"\*\*extras"):
        models.register("mlp", Model)
    with pytest.raises(TypeError, match=r"\*\*style"):
        plots.register("line", line)


def test_uninspectable_target_needs_an_explicit_wrapper():
    """Fail at registration if the registry cannot check a callable's signature."""
    class OpaqueBackend:
        @property
        def __signature__(self):
            raise ValueError("Signature unavailable")

        def __call__(self, path):
            return path

    stores = Registry("stores")
    backend = OpaqueBackend()
    with pytest.raises(TypeError, match="wrapper with explicit parameters"):
        stores.register("netcdf", backend)

    stores.register("netcdf", lambda path: backend(path))
    assert stores.build("netcdf", path="era5.nc") == "era5.nc"


def test_backend_options_survive_resolution_and_are_forwarded_by_the_wrapper():
    """The registry checks the outer keys and leaves nested keys to the backend."""
    stores = Registry("stores")
    calls = []

    def backend(path, *, chunks, decode_times):
        calls.append((path, chunks, decode_times))

    def open_dataset(path, *, backend_options):
        return backend(path, **backend_options)

    stores.register("netcdf", open_dataset)
    options = {"chunks": {"time": 24}, "decode_times": False}
    config = {"path": "era5.nc", "backend_options": options}
    assert stores.resolve("netcdf", **config) == config

    # The registry never moves misspelled or misplaced keys into the dictionary.
    with pytest.raises(TypeError, match="Did you mean 'backend_options'"):
        stores.build("netcdf", path="era5.nc", backend_optinos=options)
    with pytest.raises(TypeError, match="Unknown option 'chunks'"):
        stores.build("netcdf", **config, chunks={})
    assert calls == []

    stores.build("netcdf", **config)
    assert calls == [("era5.nc", {"time": 24}, False)]

    # Only the backend knows whether a nested keyword is valid.
    invalid = {"path": "era5.nc", "backend_options": {"chunsk": {"time": 24}}}
    assert stores.resolve("netcdf", **invalid) == invalid
    with pytest.raises(TypeError, match="chunsk"):
        stores.build("netcdf", **invalid)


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


# ---------------------------------------------------------------------------
# Independent registry namespaces
# ---------------------------------------------------------------------------

def test_registry_instances_are_independent():
    """Two registries can use the same name for different functions."""
    # Arrange
    losses = Registry("losses")
    diagnostics = Registry("diagnostics")

    def mean_squared_error():
        pass

    def moist_static_energy():
        pass

    # Each registry gives the abbreviation "mse" its own meaning.
    losses.register("mse", mean_squared_error)
    diagnostics.register("mse", moist_static_energy)

    # Assert
    assert losses.get("mse") is mean_squared_error
    assert diagnostics.get("mse") is moist_static_energy


def test_aliases_are_local_to_each_registry():
    """The same abbreviation can mean something different in meteorology."""
    losses = Registry("losses")
    diagnostics = Registry("diagnostics")
    losses.register("mean_squared_error", lambda: 1, aliases=("mse",))
    diagnostics.register("moist_static_energy", lambda: 2, aliases=("mse",))

    assert losses.entry("mse").name == "mean_squared_error"
    assert diagnostics.entry("mse").name == "moist_static_energy"


# ---------------------------------------------------------------------------
# Configuration resolution
# ---------------------------------------------------------------------------

def test_target_selects_a_class_and_name_reaches_its_constructor():
    """Positional lookup and an unpacked configuration select the same dataset."""
    datasets = Registry("datasets")

    class Dataset:
        def __init__(self, name, path):
            self.name = name
            self.path = path

    datasets.register("netcdf", Dataset)
    config = {"_target_": "netcdf", "name": "ERA5", "path": "data/era5.nc"}
    options = datasets.resolve(**config)
    assert options == {"name": "ERA5", "path": "data/era5.nc"}
    assert datasets.build("netcdf", **options).name == "ERA5"
    assert datasets.build(**config).path == "data/era5.nc"
    assert datasets.describe()["netcdf"]["required"] == ["name", "path"]


def test_self_is_an_ordinary_option_of_a_registered_function():
    factories = Registry("factories")
    factories.register("identity", lambda *, self: self)
    assert factories.build("identity", self=42) == 42


def test_target_is_reserved_for_registry_selection():
    """Reject the same collision under the new selector before storing an entry."""
    datasets = Registry("datasets")
    with pytest.raises(ValueError, match="_target_"):
        datasets.register("netcdf", lambda _target_="trial": _target_)
    assert datasets.select() == []


@pytest.mark.parametrize("target", ["", " \t", None, 123])
def test_root_target_must_be_a_nonempty_string(target):
    with pytest.raises(TypeError, match="_target_"):
        Registry("models").resolve(_target_=target)


def test_resolve_preserves_explicit_none():
    # Arrange
    class MLP:
        def __init__(self, in_features, activation="gelu"):
            raise AssertionError("resolve() must not construct the model")

    models = Registry("models")
    models.register("mlp", MLP)

    # Act
    default = models.resolve("mlp", in_features=4)
    explicit = models.resolve("mlp", in_features=4, activation=None)

    # Assert
    assert default["activation"] == "gelu"
    assert explicit["activation"] is None


def test_resolve_reports_all_option_errors():
    """Report every unknown and missing option before the factory runs."""
    def make_model(in_features, *, out_features, weight=1.0):
        raise AssertionError("resolve() must not construct the model")

    models = Registry("models")
    models.register("mlp", make_model)

    with pytest.raises(TypeError) as exc_info:
        models.resolve("mlp", wieght=0.5, xyz=3)

    message = str(exc_info.value)
    assert "models" in message
    assert "mlp" in message
    assert "Unknown option 'wieght'. Did you mean 'weight'?" in message
    assert "Unknown option 'xyz'." in message
    assert message.count("Did you mean") == 1
    assert "Missing required option 'in_features'." in message
    assert "Missing required option 'out_features'." in message
    assert "Valid options are in_features, out_features, weight." in message


def test_resolve_rejects_typo_even_when_all_options_have_defaults():
    """A misspelled option must never silently select a default."""
    def make_loss(weight=1.0):
        raise AssertionError("resolve() must not call the factory")

    losses = Registry("losses")
    losses.register("weighted", make_loss)

    with pytest.raises(TypeError, match="Did you mean 'weight'"):
        losses.resolve("weighted", wieght=0.5)

    assert losses.resolve("weighted") == {"weight": 1.0}
    assert losses.resolve("weighted", weight=0.5) == {"weight": 0.5}


# ---------------------------------------------------------------------------
# Recursive configuration resolution
# ---------------------------------------------------------------------------

def test_child_default_name_cannot_overwrite_its_target():
    """Only the selector is canonicalised. The child's own name is an option."""
    datasets = Registry("datasets")
    datasets.register("netcdf", lambda name="trial": name, aliases=("nc",))
    runs = Registry("runs")
    runs.register("run", lambda dataset: dataset, components={"dataset": datasets})

    config = {"_target_": "run", "dataset": {"_target_": "nc"}}
    resolved = runs.resolve(**config)
    assert resolved["dataset"] == {"_target_": "netcdf", "name": "trial"}
    assert runs.build(**config) == "trial"
    assert config["dataset"] == {"_target_": "nc"}
    assert runs.build("run", dataset={"_target_": "nc", "name": "ERA5"}) == "ERA5"


def test_name_alone_does_not_select_a_component(model_registry):
    """A missing selector reports its path even when a name is supplied."""
    with pytest.raises(TypeError, match=r"mlp\.layer\._target_"):
        model_registry.resolve("mlp", layer={"name": "dense"})


@pytest.fixture
def model_registry():
    """A model with two branches. Only the layer branch has a child of its own."""
    models = Registry("models")
    layers = Registry("layers")
    activations = Registry("activations", kind="function", contract=("x",))
    encodings = Registry("encodings")

    def mlp(layer, width=128, input_encoding=None, metadata=None):
        raise AssertionError("Resolution built the model")

    def dense(activation=None, use_bias=True):
        raise AssertionError("Resolution built a layer")

    def gelu(x, approximate=True):
        raise AssertionError("Resolution called the activation")

    def fourier(frequencies=16):
        raise AssertionError("Resolution built an encoder")

    activations.register("gelu", gelu)
    encodings.register("fourier", fourier)
    layers.register("dense", dense, components={"activation": activations})
    models.register(
        "mlp", mlp, components={"layer": layers, "input_encoding": encodings}
    )
    return models


def test_resolve_fills_defaults_at_every_level(model_registry):
    """Follow MLP -> dense -> GELU and return each child's resolved options."""
    layer = {"_target_": "dense", "activation": {"_target_": "gelu"}}
    resolved = model_registry.resolve("mlp", layer=layer)

    assert resolved["width"] == 128
    assert resolved["layer"] == {
        "_target_": "dense",
        "use_bias": True,
        "activation": {"_target_": "gelu", "approximate": True},
    }
    assert layer == {"_target_": "dense", "activation": {"_target_": "gelu"}}


def test_resolve_only_follows_declared_components(model_registry):
    """A disabled activation and an ordinary dictionary stay as supplied."""
    resolved = model_registry.resolve(
        "mlp",
        layer={"_target_": "dense", "activation": None, "use_bias": False},
        input_encoding={"_target_": "fourier"},
        metadata={"name": "trial"},
    )

    assert resolved["layer"]["activation"] is None
    assert resolved["layer"]["use_bias"] is False
    assert resolved["input_encoding"] == {"_target_": "fourier", "frequencies": 16}
    assert resolved["metadata"] == {"name": "trial"}


def test_resolve_reports_errors_across_branches_before_build(model_registry):
    """A typo at the root must not hide a deeper error or a sibling's error."""
    with pytest.raises(TypeError) as exc_info:
        model_registry.build(
            "mlp",
            widht=64,
            layer={
                "_target_": "dense",
                "activation": {"_target_": "gelu", "aproximate": False},
            },
            input_encoding={"_target_": "fourer"},
        )

    message = str(exc_info.value)
    assert "mlp.widht" in message
    assert "mlp.layer.activation.aproximate" in message
    assert "Did you mean 'approximate'?" in message
    assert "mlp.input_encoding._target_" in message
    assert "Did you mean 'fourier'?" in message


@pytest.mark.parametrize(
    "layer", [{}, {"_target_": 123}, {"_target_": ""}, {"_target_": " "}, ["dense"]]
)
def test_resolve_reports_malformed_components(model_registry, layer):
    with pytest.raises(TypeError, match=r"mlp\.layer") as exc_info:
        model_registry.resolve("mlp", layer=layer)
    if isinstance(layer, dict):
        assert "mlp.layer._target_ must be a nonempty string" in str(exc_info.value)


def test_resolve_stops_on_cyclic_input_but_allows_finite_nesting():
    """A registry may refer to itself. Only a cycle in the input is an error."""
    blocks = Registry("blocks")
    blocks.register("block", lambda child=None: child, components={"child": blocks})
    child = {"_target_": "block"}
    assert blocks.resolve("block", child=child)["child"] == {
        "_target_": "block", "child": None
    }

    child["child"] = child
    with pytest.raises(TypeError, match=r"block\.child\.child"):
        blocks.resolve("block", child=child)


# ---------------------------------------------------------------------------
# Building models and configuring functions
# ---------------------------------------------------------------------------

def test_build_constructs_a_fresh_model_with_resolved_options():
    """Each build calls the constructor once and respects explicit overrides."""
    calls = []

    class MLP:
        def __init__(self, in_features, activation="gelu"):
            calls.append((in_features, activation))

    models = Registry("models")
    models.register("mlp", MLP)

    first = models.build("mlp", in_features=4)
    second = models.build("mlp", in_features=8, activation=None)

    assert isinstance(first, MLP)
    assert isinstance(second, MLP)
    assert first is not second
    assert calls == [(4, "gelu"), (8, None)]
    assert models.get("mlp") is MLP


def test_build_validates_options_before_calling_a_factory():
    """A typo must reach the caller before any initialization takes place."""

    def make_model(width=32):
        raise AssertionError("An invalid configuration reached the factory")

    models = Registry("models")
    models.register("mlp", make_model)

    with pytest.raises(TypeError, match="Did you mean 'width'"):
        models.build("mlp", widht=64)


def test_registry_kind_controls_when_a_function_runs():
    """The same callable can produce a value now or accept an input later."""

    def scale(x, factor=1):
        return x * factor

    factories = Registry("values", kind="factory")
    functions = Registry("transforms", kind="function", contract=("x",))
    factories.register("scale", scale)
    functions.register("scale", scale)

    assert factories.build("scale", x=3, factor=2) == 6
    double = functions.build("scale", factor=2)
    assert double(3) == 6
    assert double(5) == 10


def test_build_binds_loss_options_and_leaves_data_for_the_caller():
    """Different builds can share one loss function with independent weights."""
    calls = []

    def squared_error(y, score, *, weight=1.0):
        calls.append((y, score))
        return weight * (y - score) ** 2

    losses = Registry("losses", kind="function", contract=("y", "score"))
    losses.register("squared_error", squared_error)

    assert losses.resolve("squared_error") == {"weight": 1.0}
    weighted = losses.build("squared_error", weight=0.5)
    default = losses.build("squared_error")
    assert calls == []

    assert weighted(5, 3) == 2.0
    assert default(y=5, score=3) == 4.0
    assert calls == [(5, 3), (5, 3)]
    assert losses.get("squared_error") is squared_error


def test_function_inputs_cannot_be_set_by_configuration():
    """The activation receives its input when the caller evaluates it."""
    activations = Registry("activations", kind="function", contract=("x",))
    activations.register("relu", lambda x: max(0, x))

    with pytest.raises(TypeError, match=".*'x'.*call time"):
        activations.build("relu", x=3)

    relu = activations.build("relu")
    assert relu(-1) == 0


def test_contract_is_checked_before_storing_the_entry():
    """A missing input must leave the name available for a corrected entry."""
    losses = Registry("losses", kind="function", contract=("y", "score"))

    with pytest.raises(TypeError, match="score"):
        losses.register("error", lambda y: y)

    losses.register("error", lambda y, score: y - score)
    assert losses.build("error")(5, 3) == 2


@pytest.mark.parametrize(
    "candidate",
    [
        lambda y_pred, y_true: y_pred - y_true,        # Reversed meaning.
        lambda weight, y_true, y_pred: 0,             # An option occupies input 1.
        lambda y_true, *, y_pred: 0,                  # Positional call would fail.
        lambda y_true, *y_pred: 0,                    # Receives a tuple.
    ],
)
def test_function_contract_requires_leading_positional_inputs(candidate):
    errors = Registry("errors", kind="function", contract=("y_true", "y_pred"))
    with pytest.raises(TypeError, match="positional.*y_true.*y_pred"):
        errors.register("signed", candidate)
    assert errors.select() == []


def test_replacing_a_signed_error_cannot_reverse_its_calling_convention():
    errors = Registry("errors", kind="function", contract=("y_true", "y_pred"))
    errors.register("signed", lambda y_true, y_pred, /: y_pred - y_true)
    with pytest.raises(TypeError, match="positional"):
        errors.replace("signed", lambda y_pred, y_true: y_pred - y_true)
    assert errors.build("signed")(10, 12) == 2


def test_unknown_registry_kind_is_rejected():
    """A misspelled kind must never cause a function to run as a factory."""
    with pytest.raises(ValueError, match="kind"):
        Registry("losses", kind="functon")


# ---------------------------------------------------------------------------
# Recursive construction
# ---------------------------------------------------------------------------

def test_build_prepares_children_before_the_parent_and_defers_activation():
    """Build the layer before the model. Only a forward pass calls the activation."""
    calls = []
    models = Registry("models")
    layers = Registry("layers")
    activations = Registry("activations", kind="function", contract=("x",))

    def scale(x, factor=1):
        calls.append("scale")
        return x * factor

    class Dense:
        def __init__(self, activation, bias=1):
            calls.append("dense")
            self.activation = activation
            self.bias = bias

        def __call__(self, x):
            return self.activation(x + self.bias)

    class MLP:
        def __init__(self, layer):
            calls.append("mlp")
            self.layer = layer

    activations.register("scale", scale)
    layers.register("dense", Dense, components={"activation": activations})
    models.register("mlp", MLP, components={"layer": layers})
    config = {"_target_": "dense", "activation": {"_target_": "scale", "factor": 3}}

    model = models.build("mlp", layer=config)

    assert calls == ["dense", "mlp"]
    assert isinstance(model.layer, Dense)
    assert model.layer(2) == 9
    assert calls == ["dense", "mlp", "scale"]
    assert config == {
        "_target_": "dense",
        "activation": {"_target_": "scale", "factor": 3},
    }


def test_build_checks_all_branches_before_running_any_factory(model_registry):
    """The first branch is valid, but a typo in the second must prevent all builds."""
    # Every factory in this fixture raises AssertionError if it runs.
    with pytest.raises(TypeError, match=r"mlp\.input_encoding\.frequencis"):
        model_registry.build(
            "mlp",
            layer={"_target_": "dense"},
            input_encoding={"_target_": "fourier", "frequencis": 8},
        )


def test_build_keeps_disabled_components_and_ordinary_mappings():
    """Only a declared component interprets _target_ as a registry selector."""
    models = Registry("models")
    encoders = Registry("encoders")

    def mlp(metadata, encoder=None):
        return metadata, encoder

    models.register("mlp", mlp, components={"encoder": encoders})
    metadata = {"name": "trial", "_target_": "ordinary data"}
    assert models.build("mlp", metadata=metadata, encoder=None) == (metadata, None)


def test_build_creates_distinct_objects_for_a_shared_configuration():
    """Sharing configuration between siblings must not share their model state."""
    models = Registry("models")
    layers = Registry("layers")

    class Layer:
        pass

    layers.register("dense", Layer)
    models.register(
        "pair", lambda left, right: (left, right),
        components={"left": layers, "right": layers},
    )
    config = {"_target_": "dense"}
    left, right = models.build("pair", left=config, right=config)

    assert isinstance(left, Layer)
    assert isinstance(right, Layer)
    assert left is not right


def test_build_can_pass_a_layer_constructor_to_a_repeated_block():
    """The parent supplies each layer's input width when it calls the constructor."""
    models = Registry("models")
    layers = Registry("layers", kind="function", contract=("in_features",))

    class Dense:
        def __init__(self, in_features, width=128):
            self.in_features = in_features
            self.width = width

    def mlp(layer, in_features):
        first = layer(in_features)
        second = layer(first.width)
        return first, second

    layers.register("dense", Dense)
    models.register("mlp", mlp, components={"layer": layers})
    first, second = models.build(
        "mlp", in_features=4, layer={"_target_": "dense", "width": 32}
    )

    assert (first.in_features, first.width) == (4, 32)
    assert (second.in_features, second.width) == (32, 32)
    assert first is not second
