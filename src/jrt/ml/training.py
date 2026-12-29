"""Configure one supervised transition without loading a device runtime."""

from dataclasses import dataclass
from math import isfinite


def execution_settings(precision="float64"):
    """Identify the active JAX runtime and local training precision for replay."""
    import jax

    device = jax.devices()[0]
    return {"platform": device.platform, "kind": device.device_kind,
            "x64_during_update": precision == "float64", "disable_jit": jax.config.jax_disable_jit,
            "matmul_precision": jax.config.jax_default_matmul_precision}


@dataclass(frozen=True)
class Estimate:
    """Record the measured mean loss, penalised objective and eligible count."""

    mse: float
    objective: float
    count: int


@dataclass(frozen=True)
class Optimiser:
    """Choose a fresh Optax transformation for each preparation."""

    name: str
    learning_rate: float


def sgd(learning_rate):
    """Use plain stochastic gradient descent with no momentum."""
    return Optimiser("sgd", learning_rate)


def adam(learning_rate):
    """Use Adam with Optax defaults apart from its constant learning rate."""
    return Optimiser("adam", learning_rate)


@dataclass(frozen=True)
class EmpiricalMean:
    """Estimate a scalar mean squared error on paired, eligible observations."""

    def estimate(self, predicted, observed, valid):
        """Average squared residuals over a nonempty Boolean mask of aligned items."""
        import jax.numpy as jnp

        residual = jnp.where(valid, predicted, 0.) - jnp.where(valid, observed, 0.)
        return jnp.square(residual).sum() / valid.sum()


@dataclass(frozen=True)
class Gradient:
    """Differentiate the selected scalar estimator once per nonempty batch."""

    on_empty: str = "error"

    def estimator(self, explicit):
        """Require an explicit scalar estimator for the general gradient module."""
        if explicit is None:
            raise ValueError("The gradient module needs a scalar estimator.")
        return explicit


@dataclass(frozen=True)
class Supervised(Gradient):
    """Use the paired empirical mean by default for supervised regression."""

    def estimator(self, explicit):
        """Choose the supplied estimator or the paired empirical mean."""
        return explicit if explicit is not None else EmpiricalMean()


@dataclass(frozen=True)
class TrainerSpec:
    """Hold validated choices until the input width and penalty are known."""

    module: Gradient
    optimiser: Optimiser
    max_epochs: int | None = None
    max_steps: int | None = None
    estimator: EmpiricalMean | None = None
    checkpoint: dict | None = None
    validate_every_steps: int | None = None

    def __post_init__(self):
        # JSON Schema also accepts exactly integral JSON numbers such as 3.0.
        for name in ("max_steps", "max_epochs", "validate_every_steps"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or int(value) != value or value <= 0:
                    raise ValueError("A budget must be a positive integer.")
                object.__setattr__(self, name, int(value))

    def check_backend(self):
        """Check optional imports before consuming a potentially one-use source."""
        from . import _nnx

    def bind(self, width, intercept, strength, *, network=None, seed=None):
        """Initialise a fresh linear model at zero or an MLP with the study seed."""
        return TrainerModule(width=width, intercept=intercept, strength=strength,
                             network=network, seed=seed,
                             optimiser=self.optimiser.name, learning_rate=self.optimiser.learning_rate,
                             estimator=self.module.estimator(self.estimator), on_empty=self.module.on_empty)


class TrainerModule:
    """Own an NNX model and its Optax state, independent of the host loop.

    Parameters
    ----------
    width : int
        Number of design columns, including a leading one for the intercept.
    optimiser : {"sgd", "adam"}
        Update rule for the model parameters.
    learning_rate : float
        Positive constant rate.
    intercept : bool
        Exclude the leading intercept from the squared slope penalty.
    strength : float
        Penalty weight added to the mean squared error.
    on_empty : {"error", "skip"}
        Raise or return None before updating an entirely masked group.
    estimator : EmpiricalMean, optional
        Differentiable scalar estimate. The module differentiates it once.
    network : MLP, optional
        Use a float32 scalar MLP on the encoded columns. Omission uses
        the float64 linear design, including its optional intercept.
    seed : int, optional
        Required for the MLP. Used once to initialise its dense layers.
    """

    def __init__(self, *, width, optimiser, learning_rate, intercept=True,
                 strength=0., on_empty="error", estimator=None, network=None, seed=None):
        from ._nnx import Update

        if type(width) is not int or width < 1 or type(intercept) is not bool:
            raise ValueError("Expected a positive width and Boolean intercept flag.")
        if on_empty not in ("error", "skip") or optimiser not in ("sgd", "adam"):
            raise ValueError("Unknown empty-group policy or optimiser.")
        if not isfinite(learning_rate) or learning_rate <= 0 or not isfinite(strength) or strength < 0:
            raise ValueError("Invalid learning rate or ridge strength.")
        if network is not None and (strength or seed is None):
            raise ValueError("The MLP requires a seed and no slope penalty.")
        self.precision = "float64" if network is None else "float32"
        self.width = width
        self.on_empty = on_empty
        self._update = Update(width, optimiser, learning_rate, intercept, strength,
                              estimator if estimator is not None else EmpiricalMean(), network, seed)

    @property
    def coefficients(self):
        """Return a host copy in design order."""
        return self._update.coefficients()

    def providers(self):
        """Expose the two live owners without copying parameters or moments."""
        return {"model": self._update.parameters, "optimiser": self._update}

    def state_summary(self):
        """Copy parameters, optimiser leaves and update count without advancing them."""
        return self._update.summary()

    def _batch(self, x, y, valid):
        import numpy as np

        for a in (x, y, valid):
            if not isinstance(a, np.ndarray):
                raise TypeError("Supply materialised NumPy batches.")
        if x.dtype != self.precision or y.dtype != self.precision or valid.dtype != np.bool_:
            raise TypeError(f"Expected {self.precision} inputs and responses with a Boolean mask.")
        if x.ndim != 2 or x.shape[1] != self.width or y.shape != valid.shape or y.shape != (len(x),):
            raise ValueError("Expected an (items, width) design and aligned vectors.")
        # Remove invalid coordinates before the matrix product and its derivative.
        x = np.where(valid[:, None], x, 0.)
        y = np.where(valid, y, 0.)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("Nonfinite eligible observations.")
        return x, y, valid

    def train_step(self, x, y, valid):
        """Apply one checked transition and return pre-update statistics, or None on skip."""
        x, y, valid = self._batch(x, y, valid)
        count = int(valid.sum())
        if not count:
            if self.on_empty == "skip":
                return None
            raise ValueError("No eligible training observations.")
        mse, objective = self._update.step(x, y, valid)
        return Estimate(mse, objective, count)

    def eval_step(self, x, y, valid):
        """Return predictions and eligibility without differentiating or updating."""
        x, y, valid = self._batch(x, y, valid)
        if not valid.any():
            raise ValueError("No eligible evaluation observations.")
        return self._update.predict(x), valid.copy()

    def gradient(self, x, y, valid):
        """Inspect the parameter gradient on one numerical batch without applying it."""
        x, y, valid = self._batch(x, y, valid)
        if not valid.any():
            raise ValueError("No eligible training observations.")
        return self._update.gradient(x, y, valid)
