"""Check registry entries, aliases, replacement and registration contracts."""

from dataclasses import FrozenInstanceError, dataclass

import pytest

from jrt.utils.registry import Entry, Registry
from jrt.utils.schema import Field, Schema, ValidationError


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
# Function contracts and registry kinds
# ---------------------------------------------------------------------------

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
