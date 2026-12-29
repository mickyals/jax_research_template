"""Assemble the trusted registries for the housing study."""

from numbers import Real

from jrt.data import CatalogueSplit, Housing, RandomSplit, shuffle
from jrt.evaluation import mae, rmse
from jrt.ml import MLP, EmpiricalRisk, Linear, Ridge, gelu, least_squares, mse, tanh
from jrt.ml.training import EmpiricalMean, Gradient, Supervised, TrainerSpec, adam, sgd
from jrt.problem import Paired, evidence_registry, uniform_items
from jrt.representation import Standardize, Vector, identity
from jrt.utils.registry import Registry
from jrt.utils.schema import Field


def _fields(names):
    return (all(isinstance(n, str) and n.strip() for n in names)
            and len(names) == len(set(names)))


def registries(overrides):
    """Create isolated defaults, respecting explicit slot replacements."""
    slots = dict(overrides)
    if "evidence" not in slots:
        slots["evidence"] = evidence_registry()

    def register(slot, name, factory, *, children=None, **metadata):
        if slot in overrides:
            return
        registry = slots.setdefault(slot, Registry(slot))
        # A replacement inherits metadata by default. An export adapter for
        # one implementation cannot describe an arbitrary replacement.
        registry.register(name, factory, components=children or {},
                          metadata={**metadata, "housing_factory": factory})

    path = Field(str, nullable=True, validator=lambda value: bool(value.strip()))
    register("dataset", "housing", Housing, options={"path": path})
    fraction = Field(Real, minimum=0, maximum=1, validator=lambda v: not isinstance(v, bool))
    register("split", "random", RandomSplit, fractions=True,
             options=dict.fromkeys(("train", "validation", "test"), fraction))
    register("split", "catalogue", CatalogueSplit, options={
        "partition": Field(str, validator=lambda v: bool(v.strip())),
    })
    register("sampler", "shuffle", shuffle)
    register("evidence", "paired", Paired, options={
        "inputs": Field(list, validator=lambda v: bool(v) and _fields(v)),
        "reference": Field(str, validator=lambda v: bool(v.strip())),
    })
    register("measure", "uniform_items", uniform_items)
    register("inputs", "vector", Vector, options={
        "standardize": Field(list, validator=_fields), "one_hot": Field(list, validator=_fields),
        "unknown_category": Field(str, nullable=True, choices=("error",)),
    })
    register("target", "standardize", Standardize)
    register("target", "identity", identity)
    register("model", "linear", Linear, linear=True, options={"intercept": Field(bool)})
    register("activation", "gelu", gelu)
    register("activation", "tanh", tanh)
    widths = Field(list, validator=lambda dims: bool(dims) and all(
        type(d) is int and d > 0 for d in dims))
    register("model", "mlp", MLP, linear=False, children={"activation": slots["activation"]},
             options={"hidden_dims": widths, "activation": Field(dict)})
    register("loss", "mse", mse)
    register("penalty", "ridge", Ridge, options={
        "strength": Field(Real, minimum=0, validator=lambda v: not isinstance(v, bool)),
    })
    register("cost", "empirical_risk", EmpiricalRisk, children={"loss": slots["loss"]},
             options={"penalties": Field(list, nullable=True, validator=bool)})
    register("procedure", "least_squares", least_squares, housing=True,
             options={"solver": Field(str, choices=("qr",))})
    for name, factory in (("sgd", sgd), ("adam", adam)):
        rate = Field(Real, greater_than=0, validator=lambda v: not isinstance(v, bool))
        register("optimiser", name, factory, options={"learning_rate": rate})
    register("estimator", "empirical_mean", EmpiricalMean, costs=("empirical_risk",))
    for name, factory in (("supervised", Supervised), ("gradient", Gradient)):
        register("module", name, factory, options={
            "on_empty": Field(str, choices=("error", "skip")),
        })
    register("procedure", "trainer", TrainerSpec, housing=True,
             children={key: slots[key] for key in ("module", "optimiser", "estimator")})
    for name, factory in (("rmse", rmse), ("mae", mae)):
        register("metric", name, factory, estimands=("mean",), units=("CAD",))
    return slots
