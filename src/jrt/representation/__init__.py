"""Describe mappings independently of the data reader and numerical backend."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .application import Application
from .classification import ClassDistribution, ClassIndex
from .grid import GridView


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
    """Transform raw features in evidence order.

    Parameters
    ----------
    standardize : sequence of str
        Numeric fields to centre and scale using training observations.
    one_hot : sequence of str
        Categorical fields to expand in place in sorted training label order.
    unknown_category : str, optional
        Supply "error" with one_hot. Unseen labels cannot extend a fitted layout.
    """

    standardize: tuple[str, ...] = ()
    one_hot: tuple[str, ...] = ()
    unknown_category: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "standardize", tuple(self.standardize))
        object.__setattr__(self, "one_hot", tuple(self.one_hot))
        if set(self.one_hot) & set(self.standardize):
            raise ValueError("Categorical coordinates cannot be standardised.")
        if self.one_hot and self.unknown_category != "error":
            raise ValueError("Specify unknown_category: error for one-hot inputs.")

    def fit(self, features, training):
        """Fit population means and scales using the supplied training keys only."""
        means, scales = [], []
        for name in features:
            if name in self.standardize:
                fitted = Standardize().fit(name, training)
                mean, scale = fitted.mean, fitted.scale
            else:
                mean, scale = 0.0, 1.0
            means.append(mean)
            scales.append(scale)
        return tuple(means), tuple(scales)


def identity():
    """Preserve the reference quantity in its original coordinates and units."""
    return lambda value: value


@dataclass(frozen=True)
class Standardize:
    """Fit an affine mapping with the population standard deviation (ddof=0)."""

    def fit(self, name, training):
        """Use every supplied training row, with equal weight per observation."""
        mean = math.fsum(row[name] for row in training) / len(training)
        scale = math.sqrt(math.fsum((row[name] - mean)**2 for row in training)
                          / len(training))
        if not scale or not math.isfinite(scale):
            raise ValueError(f"Cannot standardize {name!r} with this training scale.")
        return Scale(mean, scale)


@dataclass(frozen=True)
class Scale:
    """Map a scalar between physical units and dimensionless model coordinates."""

    mean: float
    scale: float

    def __post_init__(self):
        if (any(type(v) is not float or not math.isfinite(v) for v in (self.mean, self.scale))
                or self.scale <= 0):
            raise ValueError("Expected a finite mean and positive finite scale.")

    def encode(self, value):
        """Remove the training mean and divide by the population scale."""
        return (value - self.mean) / self.scale

    def decode(self, value):
        """Return one prediction in the original unit."""
        return self.mean + self.scale * value


@dataclass(frozen=True)
class FittedVector:
    """Preserve raw feature order, fitted numeric coordinates and category labels.

    Notes
    -----
    Each raw coordinate owns one mean and scale. Identity and categorical
    slots use (0, 1). Each category expands in place to one indicator per
    training label. All input collections are copied and read-only.
    """

    features: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    vocabulary: Mapping[str, tuple[str, ...]]

    def __post_init__(self):
        for field in ("features", "means", "scales"):
            value = getattr(self, field)
            if not isinstance(value, (tuple, list)):
                raise ValueError(f"Expected a sequence for {field}.")
            object.__setattr__(self, field, tuple(value))
        if (not self.features or not _labels(self.features)
                or not isinstance(self.vocabulary, Mapping)
                or set(self.vocabulary) - set(self.features)):
            raise ValueError("Invalid feature layout.")
        vocab = {}
        for name, mean, scale in zip(self.features, self.means, self.scales, strict=True):
            Scale(mean, scale)
            if name in self.vocabulary:
                labels = self.vocabulary[name]
                if (not isinstance(labels, (list, tuple)) or not labels
                        or not _labels(labels) or (mean, scale) != (0., 1.)):
                    raise ValueError("Invalid categorical layout.")
                vocab[name] = tuple(labels)
        object.__setattr__(self, "vocabulary", MappingProxyType(vocab))

    @property
    def columns(self):
        """Return (name,) or (name, category) for each numerical output column."""
        columns = []
        for name in self.features:
            if name in self.vocabulary:
                columns.extend((name, label) for label in self.vocabulary[name])
            else:
                columns.append((name,))
        return tuple(columns)

    def encode(self, rows):
        """Encode a concrete block into a float32 matrix of shape (items, columns)."""
        import numpy as np

        if hasattr(rows, "__dask_graph__"):
            raise TypeError("Supply a materialised block.")
        values = []
        for row in rows:
            item = []
            for name, mean, scale in zip(self.features, self.means, self.scales, strict=True):
                value = row[name]
                if name in self.vocabulary:
                    labels = self.vocabulary[name]
                    if value not in labels:
                        raise ValueError(f"Unknown category for {name!r}.")
                    item.extend(value == label for label in labels)
                else:
                    item.append((value - mean) / scale)
            values.append(item)
        return np.array(values, dtype=np.float32)


def _labels(items):
    return (all(isinstance(item, str) and item.strip() for item in items)
            and len(items) == len(set(items)))
