"""Fit scalar means and evaluate numerical losses."""

from collections.abc import Callable
from dataclasses import dataclass
from math import fsum, sqrt

from jrt.maths.linalg import solve_qr

from .network import MLP, gelu, tanh
from .training import TrainerModule


@dataclass(frozen=True)
class Linear:
    """Map transformed rows to a design with an optional leading intercept."""

    intercept: bool = True

    def design(self, rows, features, means, scales):
        """Materialise one numerical block in the fitted coordinates."""
        import numpy as np

        x = np.array([[row[name] for name in features] for row in rows], dtype=np.float64)
        x = (x - means) / scales
        return np.column_stack((np.ones(len(x)), x)) if self.intercept else x


def mse():
    """Return the per-item squared error for a scalar response."""
    return lambda observed, predicted: (predicted - observed)**2


def cross_entropy_logits():
    """Return a differentiable per-item JAX loss in nats, with truth first.

    Supply integer class indices of shape (N,) and original floating logits
    of shape (N, C) in the same class order. N counts items and C classes.
    Reduce the returned vector only after applying the study's eligibility
    policy. Invalid indices yield NaN even under JIT, including negative
    indices that would otherwise wrap to the last classes.
    """
    def loss(indices, logits):
        import jax
        import jax.numpy as jnp

        if hasattr(indices, "__dask_graph__") or hasattr(logits, "__dask_graph__"):
            raise TypeError("Supply materialised batches.")
        if logits.ndim != 2 or not logits.shape[1] or indices.shape != logits.shape[:1]:
            raise ValueError("Expected shapes (items,) and (items, classes).")
        if (not jnp.issubdtype(indices.dtype, jnp.integer)
                or not jnp.issubdtype(logits.dtype, jnp.floating)):
            raise TypeError("Expected integer class indices and floating logits.")
        log_p = jax.nn.log_softmax(logits, axis=-1)
        # Gather can narrow wide indices. Check the original class positions first.
        positions = indices if indices.dtype.itemsize >= 4 else jnp.asarray(indices, dtype=jnp.int32)
        valid = (positions >= 0) & (positions < logits.shape[1])
        selected = jnp.take_along_axis(log_p, jnp.where(valid, positions, 0)[:, None], axis=-1)
        return jnp.where(valid, -selected[:, 0], jnp.nan)

    return loss


@dataclass(frozen=True)
class Ridge:
    """Weight the squared slopes in the unscaled design, excluding the intercept."""

    strength: float


@dataclass(frozen=True)
class EmpiricalRisk:
    """Average the declared loss over a uniformly weighted training population."""

    loss: Callable[[float, float], float]
    penalties: tuple[Ridge, ...] | None = None

    @property
    def strength(self):
        """Return the coefficient of the slope penalty in the mean objective."""
        return fsum(term.strength for term in self.penalties or ())

    def __call__(self, pairs, weight):
        return fsum(self.loss(y, p) for p, y in pairs) * weight

    def augment(self, blocks, count, width, intercept):
        """Append sqrt(n * strength) times each slope basis row once for QR."""
        yield from blocks
        if self.strength:
            import numpy as np

            basis = np.eye(width, dtype=np.float64)[int(intercept):]
            yield sqrt(count * self.strength) * basis, np.zeros(len(basis))

    def objective(self, data_mse, coefficients, intercept):
        """Evaluate data MSE plus the penalty on the selected coefficients."""
        return data_mse + self.strength * fsum(c * c for c in coefficients[int(intercept):])


def least_squares(solver="qr"):
    """Select the supported direct solver for an unpenalised squared-error fit."""
    if solver != "qr":
        raise ValueError("Only reduced QR is available.")
    return solve_qr
