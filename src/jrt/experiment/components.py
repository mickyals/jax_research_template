"""Assemble the trusted registries for the direct housing study."""

from numbers import Real

from jrt.data import Housing, RandomSplit
from jrt.evaluation import mae, rmse
from jrt.ml import EmpiricalRisk, Linear, least_squares, mse
from jrt.problem import Paired, evidence_registry, uniform_items
from jrt.representation import Vector, identity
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
                          metadata={**metadata, "direct_factory": factory})

    path = Field(str, nullable=True, validator=lambda value: bool(value.strip()))
    register("dataset", "housing", Housing, options={"path": path})
    fraction = Field(Real, minimum=0, maximum=1, validator=lambda v: not isinstance(v, bool))
    register("split", "random", RandomSplit, fractions=True,
             options=dict.fromkeys(("train", "validation", "test"), fraction))
    register("evidence", "paired", Paired, options={
        "inputs": Field(list, validator=lambda v: bool(v) and _fields(v)),
        "reference": Field(str, validator=lambda v: bool(v.strip())),
    })
    register("measure", "uniform_items", uniform_items)
    register("inputs", "vector", Vector, options={"standardize": Field(list, validator=_fields)})
    register("target", "identity", identity)
    register("model", "linear", Linear, linear=True, options={"intercept": Field(bool)})
    register("loss", "mse", mse)
    register("cost", "empirical_risk", EmpiricalRisk,
             children={"loss": slots["loss"]})
    register("procedure", "least_squares", least_squares, housing=True,
             options={"solver": Field(str, choices=("qr",))})
    for name, factory in (("rmse", rmse), ("mae", mae)):
        register("metric", name, factory, estimands=("mean",), units=("CAD",))
    return slots
