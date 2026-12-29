"""Describe the requested answers and eligible evidence without reading observations."""

from collections.abc import Mapping
from dataclasses import dataclass

from jrt.utils.registry import Registry
from jrt.utils.schema import Field


@dataclass(frozen=True)
class Request:
    """Identify an answer by its quantity, ordered key and estimand.

    Notes
    -----
    The name routes the request in the enclosing mapping. The key identifies
    one result within it. The experiment supplies a read-only measure selector
    when the declaration specifies population weights.
    """

    quantity: str
    key: tuple[str, ...]
    estimand: str
    measure: Mapping | None = None
    unit: str | None = None


def _names(inputs):
    return (bool(inputs) and all(isinstance(name, str) and name.strip() for name in inputs)
            and len(inputs) == len(set(inputs)))


@dataclass(frozen=True)
class ObservedSamples:
    """Declare ordered fields from observed samples for a distributional study.

    Parameters
    ----------
    inputs : list or tuple of str
        Distinct observed fields. Their source keys remain separate from
        generated draw IDs.
    """

    inputs: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.inputs, (list, tuple)) or not _names(self.inputs):
            raise ValueError("Expected distinct, nonblank observed input names.")
        object.__setattr__(self, "inputs", tuple(self.inputs))


def evidence_registry() -> Registry:
    """Return a fresh registry of implemented evidence declarations."""
    registry = Registry("evidence")
    registry.register("observed_samples", ObservedSamples, metadata={
        "options": {"inputs": Field(list, validator=_names)},
    })
    return registry


@dataclass(frozen=True)
class Paired:
    """Identify ordered input attributes and a separate reference field."""

    inputs: tuple[str, ...]
    reference: str

    def __post_init__(self):
        if (not isinstance(self.inputs, (list, tuple)) or not _names(self.inputs)
                or not isinstance(self.reference, str) or not self.reference.strip()
                or self.reference in self.inputs):
            raise ValueError("Supply distinct inputs and a separate reference.")
        object.__setattr__(self, "inputs", tuple(self.inputs))


def uniform_items():
    """Return the normalised weight of each of n eligible items."""
    return lambda count: 1 / count
