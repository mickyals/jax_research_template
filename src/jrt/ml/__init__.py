"""Fit and apply a linear mean in declared feature order."""

from collections.abc import Callable
from dataclasses import dataclass
from math import fsum

from jrt.maths.linalg import solve_qr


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
    return lambda predicted, observed: (predicted - observed)**2


@dataclass(frozen=True)
class EmpiricalRisk:
    """Average the declared loss over a uniformly weighted training population."""

    loss: Callable[[float, float], float]

    def __call__(self, pairs, weight):
        return fsum(self.loss(p, y) for p, y in pairs) * weight


def least_squares(solver="qr"):
    """Select the supported direct solver for an unpenalised squared-error fit."""
    if solver != "qr":
        raise ValueError("Only reduced QR is available.")
    return solve_qr
