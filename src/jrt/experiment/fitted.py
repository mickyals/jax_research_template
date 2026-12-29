"""Persist selected inference state and return labelled prices after cleanup."""

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType

from jrt.data import project
from jrt.evaluation import prices
from jrt.ml import MLP, Linear
from jrt.representation import FittedVector, Scale
from jrt.utils.hashing import fingerprint
from jrt.utils.issues import Issue

from .config import freeze, thaw


class StudyError(ValueError):
    """Expose a validation, preparation or inference diagnostic as an issue."""

    def __init__(self, issue):
        self.issue = issue
        super().__init__(f"{issue.code} {issue.path} {issue.message}")


class _PricePredictor:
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


@dataclass(frozen=True)
class Fitted(_PricePredictor):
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
        """Read a versioned price artifact without constructing a training job."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Unsupported fitted artifact.")
        kind = data.pop("format", None)
        if kind == "jrt.linear-price-cad.float64.v1":
            return cls(**data)
        if kind == "jrt.mlp-price-cad.float32.v1":
            try:
                fitted = FittedMLP(FittedVector(**data["inputs"]), Scale(**data["target"]),
                                   MLP(**data["model"]), data["parameters"])
            except (KeyError, TypeError, AttributeError) as exc:
                raise ValueError("Invalid fitted MLP.") from exc
            if (data.keys() != {"inputs", "target", "model", "parameters", "layout_id"}
                    or data["layout_id"] != fitted.layout_id):
                raise ValueError("Incompatible fitted layout.")
            return fitted
        raise ValueError("Unsupported fitted artifact.")


def transforms(inputs, target):
    """Identify the fitted mapping independently of storage and parameter values."""
    result = {"features": list(inputs.features), "means": list(inputs.means),
              "scales": list(inputs.scales), "vocabulary": thaw(inputs.vocabulary)}
    mapping = {"inputs": result, "target": asdict(target)}
    return {**mapping, "layout_id": fingerprint(["vector.float32.price-cad.v1", mapping])}


@dataclass(frozen=True)
class Encoded:
    """Pair ordered house IDs with one already transformed float32 matrix.

    The matrix is caller-owned. Prediction checks its keys, shape, precision,
    finiteness and fitted layout identity before applying the model.
    """

    keys: tuple[str, ...]
    values: object
    layout_id: str


@dataclass(frozen=True)
class FittedMLP(_PricePredictor):
    """Predict CAD prices using an immutable copy of the selected dense layers.

    Notes
    -----
    The input vocabulary and affine mappings belong to the training split.
    Parameters exclude optimisation, progress and training data. The input
    and target mappings jointly identify compatible encoded batches.
    """

    inputs: FittedVector
    target: Scale
    model: MLP
    parameters: Mapping = field(repr=False)

    def __post_init__(self):
        if set(self.inputs.features) & {"price", "house_id"}:
            raise ValueError("Invalid price inputs.")
        parameters = freeze(self.parameters)
        weights = self.model.weights(len(self.inputs.columns), parameters)
        for array in weights.values():
            array.flags.writeable = False
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "_weights", MappingProxyType(weights))

    @property
    def features(self):
        """Return the logical input names before one-hot expansion."""
        return self.inputs.features

    @property
    def layout_id(self):
        """Return the fitted transform identity required for encoded input."""
        return transforms(self.inputs, self.target)["layout_id"]

    def encode(self, evidence):
        """Project raw keyed rows once, without requiring or reading prices."""
        index = project(evidence, self.features, {}, categorical=self.inputs.vocabulary)
        if not index:
            raise ValueError("Supply at least one house.")
        return Encoded(tuple(index), self.inputs.encode(index.values()), self.layout_id)

    def _standardized(self, batch):
        import numpy as np

        if batch.layout_id != self.layout_id:
            raise ValueError("Incompatible fitted layout.")
        keys, x = batch.keys, batch.values
        if (not isinstance(keys, tuple) or not keys
                or any(not isinstance(k, str) or not k.strip() for k in keys)
                or len(keys) != len(set(keys))):
            raise ValueError("Invalid or duplicate encoded keys.")
        if (not isinstance(x, np.ndarray) or x.dtype != np.float32
                or x.shape != (len(keys), len(self.inputs.columns)) or not np.isfinite(x).all()):
            raise ValueError("Invalid encoded values.")
        return self._forward(x)

    def _forward(self, design):
        return self.model.predict(design, self._weights).tolist()

    def predict(self, evidence):
        """Return one price per raw row or matching encoded item, in input order."""
        batch = evidence if isinstance(evidence, Encoded) else self.encode(evidence)
        values = tuple(self.target.decode(v) for v in self._standardized(batch))
        if not all(map(math.isfinite, values)):
            raise ValueError("Nonfinite prediction.")
        return MappingProxyType({"prediction": prices(batch.keys, values)})

    def save(self, path):
        """Write only the data required for raw and encoded price inference."""
        path = Path(path)
        data = {"format": "jrt.mlp-price-cad.float32.v1", **transforms(self.inputs, self.target),
                "model": asdict(self.model), "parameters": thaw(self.parameters)}
        path.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
        return path
