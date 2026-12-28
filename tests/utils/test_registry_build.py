"""Check configuration resolution and construction of registered components."""

import pytest

from jrt.utils.registry import Registry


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
