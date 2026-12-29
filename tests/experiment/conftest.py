"""Trusted test registrations for selectors whose implementations are due later."""

from collections import Counter
from functools import wraps
from pathlib import Path

import pytest
import yaml

from jrt.experiment import Experiment
from jrt.problem import evidence_registry
from jrt.utils.registry import Registry
from jrt.utils.schema import Field


EXAMPLES = (Path(__file__).resolve().parents[2] / "docs/jrt-v3/Specifications"
            / "JRT-v3-phase-2-examples.yaml")


@pytest.fixture(scope="module")
def example_documents():
    """Read the fixed Phase 2 inputs independently of Experiment's loader."""
    with EXAMPLES.open(encoding="utf-8") as stream:
        return {doc["name"]: doc for doc in yaml.safe_load_all(stream)}


@pytest.fixture
def effects():
    return Counter(builds=0, opens=0, draws=0, loggers=0)


@pytest.fixture
def slots(effects):
    """Use real option signatures, runtime contracts, child links and aliases."""
    registries = {
        "evidence": evidence_registry(),
        "model": Registry("model", kind="function", contract=("input_spec", "output_spec", "rngs")),
    }

    def register(slot, name, signature, *, children=None, aliases=(), **metadata):
        @wraps(signature)
        def build(*args, **kwargs):
            effects["builds"] += 1
            raise AssertionError(f"Validation constructed {name}")

        components = {key: registries[child] for key, child in (children or {}).items()}
        reg = registries.setdefault(slot, Registry(slot))
        reg.register(name, build, aliases=aliases, components=components, metadata=metadata)

    for name in ("housing", "digits", "weather_archive", "bounded_points"):
        register("dataset", name, lambda: None)
    register("dataset", "unit_heat", lambda observations: None)
    register("split", "random", lambda train, validation, test: None)
    register("split", "catalogue", lambda partition: None)
    register("split", "chronological", lambda by, partition: None)
    register("sampler", "stratified", lambda per_batch: None)
    register("sampler", "langevin",
             lambda step_size, boundary, initialise=None, transitions=None: None)
    register("sampler", "uniform_interior", lambda count, refresh: None)
    register("evidence", "paired", lambda inputs, reference: None)
    register("evidence", "heat_observations", lambda coordinates: None)
    register("evidence", "forecast_history",
             lambda inputs, history, horizon, available_by, publication,
             incomplete_history, reference: None)
    register("constraint", "heat_1d", lambda diffusivity: None)
    register("constraint", "bounded_domain", lambda lower, upper, base_measure: None)
    register("measure", "uniform_items", lambda: None)
    register("measure", "uniform_station", lambda key, empty: None)

    register("edges", "nearest_neighbours",
             lambda count, coordinates, distance, tie_break, directed: None)
    register("inputs", "station_graph", lambda node_key, edges: None, children={"edges": "edges"})
    register("inputs", "vector",
             lambda standardize=None, one_hot=None, unknown_category=None, order=None, scale=None: None)
    register("inputs", "grid", lambda axes, channels: None)
    register("inputs", "coordinates", lambda order: None)
    for name in ("identity", "standardize", "class_index"):
        register("target", name, lambda: None)
    register("target", "node_scalar", lambda key: None)

    register("activation", "gelu", lambda approximate=True: None, aliases="gaussian")
    register("activation", "tanh", lambda: None)
    register("model", "linear", lambda input_spec, output_spec, rngs, intercept=True: None,
             linear=True, aliases="line")
    widths = Field(list, validator=lambda dims: bool(dims) and all(
        type(d) is int and d > 0 for d in dims))
    for name in ("mlp", "energy_mlp"):
        register("model", name, lambda input_spec, output_spec, rngs, hidden_dims, activation: None,
                 children={"activation": "activation"}, linear=False, options={"hidden_dims": widths})
    register("model", "cnn", lambda input_spec, output_spec, rngs, channels, output: None,
             linear=False)
    register("model", "temporal_gnn", lambda input_spec, output_spec, rngs, hidden_dim, layers: None)
    register("model", "positive_scalar", lambda input_spec, output_spec, rngs, initial_value: None)
    register("model", "heat_model", lambda input_spec, output_spec, rngs, field, coefficient: None,
             children={"field": "model", "coefficient": "model"})
    register("model", "mlp_generator", lambda input_spec, output_spec, rngs, latent_dim, output: None)
    register("model", "mlp_discriminator", lambda input_spec, output_spec, rngs, output: None)

    register("loss", "mse", lambda: None)
    register("loss", "cross_entropy_logits", lambda: None, output="logits")
    register("cost", "empirical_risk", lambda loss, penalties=None, weighting=None: None,
             children={"loss": "loss"})
    register("cost", "constrained_residual", lambda terms: None)
    register("cost", "non_saturating_generator", lambda: None)
    register("cost", "logistic_discriminator", lambda: None)
    register("cost", "energy_likelihood", lambda inverse_temperature: None)
    register("optimiser", "adam", lambda learning_rate: None,
             options={"learning_rate": Field(float, greater_than=0)}, aliases="adaptive")
    register("estimator", "persistent_negative_phase",
             lambda sampler, chains, initialise, transitions_per_update: None,
             children={"sampler": "sampler"}, costs=("energy_likelihood",))
    register("estimator", "residual_mean", lambda sampler: None,
             children={"sampler": "sampler"}, costs=("constrained_residual",))
    register("module", "supervised", lambda: None)
    register("module", "gradient", lambda: None)
    register("noise", "standard_normal", lambda: None)
    register("module", "adversarial",
             lambda noise, discriminator_steps, generator_steps, real_batch: None,
             children={"noise": "noise"}, roles=("generator", "discriminator"))
    register("early_stopping", "stop", lambda monitor: None)
    register("procedure", "trainer",
             lambda module, max_steps=None, max_epochs=None, optimiser=None, updates=None,
             estimator=None, schedule=None, checkpoint=None, early_stopping=None,
             validate_every_steps=None: None, aliases="train",
             children={"module": "module", "optimiser": "optimiser", "estimator": "estimator",
                       "early_stopping": "early_stopping"})
    register("procedure", "least_squares", lambda solver="qr": None, aliases="ols")
    for name, estimand in [
        ("rmse", "mean"), ("mae", "mean"), ("accuracy", "probabilities"),
        ("negative_log_likelihood", "probabilities"), ("field_rmse", "field_value"),
        ("coefficient_error", "parameter"), ("mean_pixel_discrepancy", "sample"),
        ("mean_vector_error", "sample"), ("covariance_error", "sample"),
    ]:
        register("metric", name, lambda: None, estimands=(estimand,))
    register("logger", "log", lambda backend_options=None: None)
    return registries


@pytest.fixture
def study(slots):
    def load(name):
        return Experiment.from_config(EXAMPLES, name=name, registries=slots)
    return load
