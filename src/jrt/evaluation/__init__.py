"""Align scalar price answers by house ID and accumulate uniform error metrics."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from types import MappingProxyType


@dataclass(frozen=True)
class Answer:
    """Return one valid price per house with ordered keys, layout and units."""

    keys: Mapping
    values: tuple[float, ...]
    valid: tuple[bool, ...]
    unit: str
    layout: tuple[str, ...] = ("house_id",)


@dataclass(frozen=True)
class Score:
    """Summarise absolute or squared errors on one fully covered population."""

    metric: str
    value: float
    numerator: float
    count: int
    split: str
    unit: str
    population: str = "uniform_items"
    excluded: int = 0


def rmse():
    """Accumulate squared errors, then take the root of their global mean."""
    return Metric("rmse", lambda error: error**2, sqrt)


def mae():
    """Accumulate absolute errors before dividing by the eligible count."""
    return Metric("mae", abs, float)


@dataclass(frozen=True)
class Metric:
    """Define a per-item contribution and a final transformation of its mean."""

    name: str
    contribution: Callable[[float], float]
    finalize: Callable[[float], float]


def prices(keys, values):
    """Attach house identities to decoded scalar predictions."""
    return Answer(MappingProxyType({"house_id": tuple(keys)}), tuple(values),
                  (True,) * len(values), "CAD")


def evaluate(answers, references, expected, metrics, split, retain):
    """Score answer batches against an independently specified set of keys.

    Duplicate and missing answers fail even if references have the same
    omissions. The retained result follows the requested key order.
    """
    required = set(expected)
    if not required or len(required) != len(expected) or required != references.keys():
        raise ValueError("Reference coverage differs from the required population.")
    seen = set()
    kept = {}
    totals = dict.fromkeys(metrics, 0.0)
    for answer in answers:
        if (answer.unit != "CAD" or answer.layout != ("house_id",)
                or answer.keys.keys() != {"house_id"}):
            raise ValueError("Expected house_id keys and scalar CAD prices.")
        errors = []
        for key, value, valid in zip(answer.keys["house_id"], answer.values,
                                     answer.valid, strict=True):
            if key not in required or key in seen or valid is not True:
                raise ValueError("Unexpected, duplicate or invalid answer key.")
            seen.add(key)
            error = value - references[key]
            if not isfinite(error):
                raise ValueError("Nonfinite error.")
            errors.append(error)
            if retain:
                kept[key] = value
        for name, metric in metrics.items():
            totals[name] += fsum(map(metric.contribution, errors))
    if seen != required:
        raise ValueError("Incomplete answer coverage.")
    results = {
        f"{split}/{name}": Score(metric.name, metric.finalize(totals[name] / len(seen)),
                                totals[name], len(seen), split, "CAD")
        for name, metric in metrics.items()
    }
    prediction = prices(expected, [kept[k] for k in expected]) if retain else None
    return MappingProxyType(results), prediction
