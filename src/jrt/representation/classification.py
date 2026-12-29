"""Map a declared categorical vocabulary to logit positions and back."""

from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from math import exp, fsum, inf, isfinite, log
from numbers import Integral, Real
from types import MappingProxyType

from jrt.datamodel import Attribute


def class_index():
    """Defer binding the target selector until the catalogue attribute is available."""
    return ClassIndex


def class_count(attribute):
    """Check the target declaration and return the required number of logits."""
    if (not isinstance(attribute, Attribute) or attribute.axes
            or attribute.value_type != "categorical" or not attribute.levels):
        raise ValueError("Supply a scalar categorical attribute with explicit levels.")
    return len(attribute.levels)


@dataclass(frozen=True)
class ClassIndex:
    """Bind the class axis of a model to a categorical attribute.

    Parameters
    ----------
    attribute : Attribute
        The scalar target supplies all admissible levels in declaration order.
    labels : sequence, optional
        Labels in logit order. Defaults to declaration order.

    Notes
    -----
    The immutable attribute retains the original tie order. The owned
    tuple of labels is a type-preserving permutation of its levels.
    Training observations cannot change either order.
    """

    attribute: Attribute
    labels: tuple | None = None

    def __post_init__(self):
        class_count(self.attribute)
        labels = self.attribute.levels if self.labels is None else self.labels
        if not isinstance(labels, (list, tuple)):
            raise TypeError("Supply a list or tuple in logit order.")
        for label in labels:
            self.attribute.check(label)
        self.check_width(len(labels))
        if len(set(labels)) != len(labels):
            raise ValueError("Duplicate labels in logit order.")
        object.__setattr__(self, "labels", tuple(labels))

    def check_width(self, width):
        """Require one model output for every declared class before inference."""
        count = len(self.attribute.levels)
        if isinstance(width, bool) or not isinstance(width, Integral) or width != count:
            raise ValueError(f"Expected {count} class outputs, got {width!r}.")

    def encode(self, label):
        """Return the zero-based logit position for one typed catalogue label."""
        self.attribute.check(label)
        return self.labels.index(label)

    def decode(self, index):
        """Recover the original label at a valid zero-based logit position."""
        if (isinstance(index, bool) or not isinstance(index, Integral)
                or not 0 <= index < len(self.labels)):
            raise ValueError(f"Invalid class index {index!r}.")
        return self.labels[index]

    def coverage(self, training):
        """Count supplied training labels in catalogue order, including zeros."""
        if hasattr(training, "__dask_graph__"):
            raise TypeError("Supply materialised training labels.")
        counts = dict.fromkeys(self.attribute.levels, 0)
        for label in training:
            self.attribute.check(label)
            counts[label] += 1
        return MappingProxyType(counts)

    def distribution(self, logits):
        """Decode one concrete vector of dimensionless logits in model order."""
        return ClassDistribution(self, logits)


@dataclass(frozen=True)
class ClassDistribution:
    """Inspect one answer by class label and choose how to report winners.

    Notes
    -----
    Both read-only mappings cover the complete vocabulary in catalogue
    order. They share a single normalisation of the supplied finite logits.
    Host arithmetic uses Python floats. Log probabilities remain available
    even when a probability underflows to zero. No input storage is retained.
    """

    index: ClassIndex
    logits: InitVar[object]
    probabilities: Mapping = field(init=False)
    log_probabilities: Mapping = field(init=False, repr=False)

    def __post_init__(self, logits):
        if (hasattr(logits, "__dask_graph__")
                or not (isinstance(logits, Sequence) or getattr(logits, "ndim", None) == 1)):
            raise TypeError("Supply an ordered materialised logit vector.")
        self.index.check_width(len(logits))
        logits = tuple(logits)
        if any(isinstance(z, bool) or not isinstance(z, Real) or not isfinite(z)
               for z in logits):
            raise ValueError("Expected one vector of finite real logits.")
        by_label = dict(zip(self.index.labels, map(float, logits), strict=True))
        peak = max(by_label.values())
        shifted = {k: by_label[k] - peak for k in self.index.attribute.levels}
        if not all(map(isfinite, shifted.values())):
            raise ValueError("Logit differences exceed the supported range.")
        weights = {k: exp(z) for k, z in shifted.items()}
        total = fsum(weights.values())
        log_total = log(total)
        probabilities = {k: w / total for k, w in weights.items()}
        log_probabilities = {k: z - log_total for k, z in shifted.items()}
        object.__setattr__(self, "probabilities", MappingProxyType(probabilities))
        object.__setattr__(self, "log_probabilities", MappingProxyType(log_probabilities))

    def winners(self, *, policy="all", tol=0.0):
        """Return a tuple of labels within absolute probability tolerance of the maximum.

        Use `first_declared` for only the first in the original catalogue.
        The default `all` preserves all ties. Zero requires exact equality.
        """
        if policy not in ("all", "first_declared"):
            raise ValueError("Expected 'all' or 'first_declared' for prediction.")
        if isinstance(tol, bool) or not isinstance(tol, Real) or not 0 <= tol < inf:
            raise ValueError("Expected a finite nonnegative probability tolerance.")
        peak = max(self.probabilities.values())
        tied = tuple(k for k, p in self.probabilities.items() if peak - p <= tol)
        return tied if policy == "all" else tied[:1]
