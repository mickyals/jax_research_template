"""Declare dense networks without importing the training runtime."""

from dataclasses import dataclass
from itertools import pairwise


def gelu():
    """Select JAX GELU with its default tanh approximation."""
    return "gelu"


def tanh():
    """Select the hyperbolic tangent for hidden units."""
    return "tanh"


@dataclass(frozen=True)
class MLP:
    """Describe hidden widths and activation for a float32 dense network.

    Notes
    -----
    Each affine layer maps the final axis with a kernel of shape (in, out)
    and a bias of shape (out,). Only hidden layers use the activation.
    A scalar regression head has one output.
    """

    hidden_dims: tuple[int, ...]
    activation: str

    def __post_init__(self):
        if (not isinstance(self.hidden_dims, (tuple, list)) or not self.hidden_dims
                or any(type(n) is not int or n <= 0 for n in self.hidden_dims)
                or self.activation not in ("gelu", "tanh")):
            raise ValueError("Invalid hidden dimensions or activation.")
        object.__setattr__(self, "hidden_dims", tuple(self.hidden_dims))

    def dimensions(self, width, outputs=1):
        """Iterate over the input and output sizes of each layer in order."""
        return pairwise((width, *self.hidden_dims, outputs))

    def weights(self, width, parameters):
        """Check a detached scalar predictor and return its float32 arrays."""
        import numpy as np

        shapes = {}
        for i, (n, m) in enumerate(self.dimensions(width)):
            shapes[f"layers/{i}/kernel"] = (n, m)
            shapes[f"layers/{i}/bias"] = (m,)
        if parameters.keys() != shapes.keys():
            raise ValueError("Invalid MLP parameter names.")
        result = {}
        for name, shape in shapes.items():
            value = parameters[name]
            if not isinstance(value, (list, tuple)):
                raise ValueError("Expected a concrete parameter sequence.")
            array = np.asarray(value)
            if (array.shape != shape or array.dtype.kind != "f"
                    or not np.isfinite(array).all() or (abs(array) > np.finfo(np.float32).max).any()):
                raise ValueError(f"Invalid parameter at {name}.")
            result[name] = array.astype(np.float32)
        return result

    def predict(self, x, weights):
        """Apply checked scalar weights to one concrete (items, features) block."""
        import numpy as np

        from ._nnx import predict_mlp

        if not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.ndim != 2:
            raise TypeError("Supply a materialised float32 matrix.")
        return predict_mlp(self, x, weights)
