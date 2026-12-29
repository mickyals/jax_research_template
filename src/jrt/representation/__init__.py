"""Describe mappings independently of the data reader and numerical backend."""

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Representation:
    """Associate one input mapping and optional target transforms with a study.

    Notes
    -----
    The experiment supplies read-only selectors. Each target name refers to
    one request. Omission preserves the reference in its declared space.
    No transform is fitted or applied here.
    """

    inputs: Mapping
    targets: Mapping[str, Mapping]

    def target_for(self, request: str) -> Mapping | None:
        """Return the declared transform or None for an unchanged reference."""
        return self.targets.get(request)


@dataclass(frozen=True)
class Vector:
    """Select coordinates to standardise in the order declared by the evidence."""

    standardize: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "standardize", tuple(self.standardize))

    def fit(self, features, training):
        """Fit population means and scales using the supplied training keys only."""
        means, scales = [], []
        for name in features:
            if name in self.standardize:
                mean = math.fsum(row[name] for row in training) / len(training)
                scale = math.sqrt(math.fsum((row[name] - mean)**2 for row in training)
                                  / len(training))
                if not scale or not math.isfinite(scale):
                    raise ValueError(f"Cannot standardize {name!r} with this training scale.")
            else:
                mean, scale = 0.0, 1.0
            means.append(mean)
            scales.append(scale)
        return tuple(means), tuple(scales)


def identity():
    """Preserve the reference quantity in its original coordinates and units."""
    return lambda value: value
