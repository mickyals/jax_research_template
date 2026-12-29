"""Persist the coordinates and coefficients needed for labelled price inference."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType

from jrt.data import project
from jrt.evaluation import prices
from jrt.ml import Linear
from jrt.utils.issues import Issue


class StudyError(ValueError):
    """Expose a validation, preparation or inference diagnostic as an issue."""

    def __init__(self, issue):
        self.issue = issue
        super().__init__(f"{issue.code} {issue.path} {issue.message}")


@dataclass(frozen=True)
class Fitted:
    """Apply the selected linear price fit to raw logical records after cleanup.

    Notes
    -----
    Features, means and positive scales share the training coordinate order.
    Coefficients start with the intercept when enabled. The versioned format
    fixes the key, price unit, precision and identity target transformation.
    """

    features: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: bool

    def __post_init__(self):
        for name in ("features", "means", "scales", "coefficients"):
            value = getattr(self, name)
            if not isinstance(value, (tuple, list)):
                raise ValueError(f"Expected a sequence for {name}.")
            object.__setattr__(self, name, tuple(value))
        size = len(self.features)
        if (type(self.intercept) is not bool or not size
                or any(not isinstance(f, str) or not f.strip() or f in ("price", "house_id")
                       for f in self.features)
                or len(set(self.features)) != size
                or len(self.means) != size or len(self.scales) != size
                or len(self.coefficients) != size + self.intercept
                or any(type(v) is not float or not math.isfinite(v)
                       for v in self.means + self.scales + self.coefficients)
                or min(self.scales) <= 0):
            raise ValueError("Invalid coordinates or fitted state.")

    def predict(self, evidence):
        """Return keyed CAD predictions from rows containing house_id and raw inputs."""
        index = project(evidence, self.features, {})
        if not index:
            raise ValueError("Supply at least one house.")
        design = Linear(self.intercept).design(index.values(), self.features,
                                               self.means, self.scales)
        # Use the same per-row reduction irrespective of prediction batch size.
        values = (design * self.coefficients).sum(axis=1).tolist()
        if not all(map(math.isfinite, values)):
            raise ValueError("Nonfinite prediction.")
        return MappingProxyType({"prediction": prices(index, values)})

    def save(self, path):
        """Write a data-only inference artifact and return its path."""
        path = Path(path)
        path.write_text(json.dumps({"format": "jrt.linear-price-cad.float64.v1", **asdict(self)},
                                   allow_nan=False, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        """Read a versioned linear artifact without constructing a training job."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.pop("format", None) != "jrt.linear-price-cad.float64.v1":
            raise ValueError("Unsupported fitted artifact.")
        return cls(**data)

    def _unsupported(self, operation):
        raise StudyError(Issue("inference", "CAPABILITY", "/" + operation,
                               "Only predict is supported.", ("predict",), operation,
                               "Use predict with raw housing inputs."))

    def sample(self, n, *, seed, context=None):
        """Report the absence of a sampling capability."""
        self._unsupported("sample")

    def energy(self, points):
        """Report the absence of an energy capability."""
        self._unsupported("energy")
