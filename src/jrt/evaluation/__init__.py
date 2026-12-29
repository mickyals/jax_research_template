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


def _scores(totals, metrics, count, excluded, split, unit):
    if count == 0:
        raise ValueError("No eligible observations.")
    return {name: Score(metric.name, metric.finalize(totals[name] / count),
                        totals[name], count, split, unit, excluded=excluded)
            for name, metric in metrics.items()}


def masked_scores(predictions, references, valid, metrics, *, split="test", unit="CAD"):
    """Reduce aligned scalar values, excluding padding before subtraction.

    The Boolean mask belongs to the reading. Invalid model answers for
    eligible keys remain errors during keyed evaluation.
    """
    import numpy as np

    errors = []
    excluded = 0
    for value, ref, keep in zip(predictions, references, valid, strict=True):
        if not isinstance(keep, (bool, np.bool_)):
            raise TypeError("Expected a Boolean validity mask.")
        if not keep:
            excluded += 1
            continue
        error = float(value) - float(ref)
        if not isfinite(error):
            raise ValueError("Nonfinite error.")
        errors.append(error)
    totals = {name: fsum(map(metric.contribution, errors)) for name, metric in metrics.items()}
    return _scores(totals, metrics, len(errors), excluded, split, unit)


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
    scores = _scores(totals, metrics, len(seen), 0, split, "CAD")
    results = {f"{split}/{name}": score for name, score in scores.items()}
    prediction = prices(expected, [kept[k] for k in expected]) if retain else None
    return MappingProxyType(results), prediction
